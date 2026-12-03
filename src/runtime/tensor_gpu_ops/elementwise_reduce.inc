std::optional<Value> TryGpuElemwise(const Value& lhs,
                                    const Value& rhs,
                                    parser::BinaryOp op,
                                    int line,
                                    int column,
                                    std::string* error) {
    auto& exec = GpuExecutor::Instance();
    if (!exec.Enabled())
        return std::nullopt;

    KernelDispatchKey key = exec.DispatchKey();
    KernelSpec spec{};

    if ((lhs.type == DType::kTensor &&
         lhs.tensor.kind == TensorKind::kRagged) ||
        (rhs.type == DType::kTensor &&
         rhs.tensor.kind == TensorKind::kRagged)) {
        if (lhs.type != DType::kTensor || rhs.type != DType::kTensor ||
            lhs.tensor.kind != TensorKind::kRagged ||
            rhs.tensor.kind != TensorKind::kRagged) {
            throw util::Error(
                "Ragged tensors only support ops with matching ragged tensors "
                "(use to_dense)",
                line, column);
        }
        if (lhs.tensor.row_splits != rhs.tensor.row_splits) {
            throw util::Error(
                "Ragged tensors must share identical row_splits for "
                "elementwise ops",
                line, column);
        }
        if (lhs.tensor.ragged_values.size() !=
            rhs.tensor.ragged_values.size()) {
            throw util::Error("Ragged value buffers must match in length", line,
                              column);
        }

        const size_t count = lhs.tensor.ragged_values.size();
        key.vectorize = false;
        spec = ElemwiseKernel(key, op);
        if (spec.name.empty())
            return std::nullopt;
        auto kernel_or = exec.GetKernel(spec);
        if (!kernel_or.ok()) {
            LogGpuError(exec.Type(), kernel_or.status(), "elemwise");
            if (error)
                *error = kernel_or.status().message;
            return std::nullopt;
        }

        BufferCleanup cleanup(exec);
        auto lhs_buf_or = exec.AllocateBuffer(
            count * (exec.UseFp64() ? sizeof(double) : sizeof(float)));
        if (!lhs_buf_or.ok()) {
            LogGpuError(exec.Type(), lhs_buf_or.status(), "elemwise");
            if (error)
                *error = lhs_buf_or.status().message;
            return std::nullopt;
        }
        auto rhs_buf_or = exec.AllocateBuffer(
            count * (exec.UseFp64() ? sizeof(double) : sizeof(float)));
        if (!rhs_buf_or.ok()) {
            LogGpuError(exec.Type(), rhs_buf_or.status(), "elemwise");
            if (error)
                *error = rhs_buf_or.status().message;
            return std::nullopt;
        }
        auto out_buf_or = exec.AllocateBuffer(
            count * (exec.UseFp64() ? sizeof(double) : sizeof(float)));
        if (!out_buf_or.ok()) {
            LogGpuError(exec.Type(), out_buf_or.status(), "elemwise");
            if (error)
                *error = out_buf_or.status().message;
            return std::nullopt;
        }

        GpuBuffer lhs_buf = lhs_buf_or.value();
        GpuBuffer rhs_buf = rhs_buf_or.value();
        GpuBuffer out_buf = out_buf_or.value();
        cleanup.Add(&lhs_buf);
        cleanup.Add(&rhs_buf);
        cleanup.Add(&out_buf);

        std::vector<double> lhs_vals(lhs.tensor.ragged_values.begin(),
                                     lhs.tensor.ragged_values.end());
        std::vector<double> rhs_vals(rhs.tensor.ragged_values.begin(),
                                     rhs.tensor.ragged_values.end());
        Status status = exec.WriteBufferFromDouble(lhs_buf, lhs_vals.data(),
                                                   lhs_vals.size());
        if (!status.ok()) {
            LogGpuError(exec.Type(), status, "elemwise");
            if (error)
                *error = status.message;
            return std::nullopt;
        }
        status = exec.WriteBufferFromDouble(rhs_buf, rhs_vals.data(),
                                            rhs_vals.size());
        if (!status.ok()) {
            LogGpuError(exec.Type(), status, "elemwise");
            if (error)
                *error = status.message;
            return std::nullopt;
        }

        DType ragged_elem = PromoteType(lhs.tensor.elem_type,
                                        rhs.tensor.elem_type, line, column);
        if (NeedsFp64(ragged_elem) && !exec.UseFp64()) {
            if (error)
                *error = "fp64 not supported on selected device";
            return std::nullopt;
        }
        ElemwiseParams params;
        params.count = static_cast<uint64_t>(count);
        params.op = 0;
        params.dtype = KernelDType(exec, ragged_elem);
        params.ndim = 1;
        params.flags = KernelFlags(exec.ExecConfig(), false, exec.UseFp64());
        params.shape[0] = static_cast<uint64_t>(count);
        params.out_strides[0] = 1;
        params.lhs_strides[0] = 1;
        params.rhs_strides[0] = 1;

        LaunchConfig cfg = Make1DLaunch(params.count, exec.DeviceCaps());
        std::vector<GpuArg> args;
        args.push_back(GpuArg::Buffer(lhs_buf));
        args.push_back(GpuArg::Buffer(rhs_buf));
        args.push_back(GpuArg::Buffer(out_buf));
        args.push_back(GpuArg::Value(&params, sizeof(params)));

        status = exec.LaunchKernel(kernel_or.value(), cfg, args);
        if (!status.ok()) {
            LogGpuError(exec.Type(), status, "elemwise");
            if (error)
                *error = status.message;
            return std::nullopt;
        }

        auto out_data_or = exec.ReadBufferToDouble(out_buf, count);
        if (!out_data_or.ok()) {
            LogGpuError(exec.Type(), out_data_or.status(), "elemwise");
            if (error)
                *error = out_data_or.status().message;
            return std::nullopt;
        }

        Value out = Value::TensorRagged(lhs.tensor.row_splits, {}, ragged_elem);
        out.tensor.ragged_values = std::move(out_data_or.value());
        return out;
    }

    Value lhs_d = lhs;
    Value rhs_d = rhs;
    bool lhs_sparse =
        lhs.type == DType::kTensor && lhs.tensor.kind != TensorKind::kDense;
    bool rhs_sparse =
        rhs.type == DType::kTensor && rhs.tensor.kind != TensorKind::kDense;
    bool sparse_out = false;
    TensorKind sparse_kind = TensorKind::kDense;

    if (lhs_sparse || rhs_sparse) {
        if (lhs.type == DType::kTensor && rhs.type == DType::kTensor &&
            lhs.tensor.kind == rhs.tensor.kind &&
            (lhs.tensor.kind == TensorKind::kSparseCSR ||
             lhs.tensor.kind == TensorKind::kSparseCOO)) {
            if (lhs.tensor.shape != rhs.tensor.shape) {
                throw util::Error(
                    "Sparse tensors must share shape for elementwise ops", line,
                    column);
            }
            sparse_out = true;
            sparse_kind = lhs.tensor.kind;
        } else if (lhs.type == DType::kTensor && rhs.type == DType::kTensor &&
                   lhs.tensor.kind != rhs.tensor.kind &&
                   lhs.tensor.kind != TensorKind::kDense &&
                   rhs.tensor.kind != TensorKind::kDense) {
            throw util::Error("Sparse tensor formats must match; convert first",
                              line, column);
        }

        if (lhs.type == DType::kTensor &&
            lhs.tensor.kind != TensorKind::kDense) {
            lhs_d = ToDenseTensor(lhs, line, column);
        }
        if (rhs.type == DType::kTensor &&
            rhs.tensor.kind != TensorKind::kDense) {
            rhs_d = ToDenseTensor(rhs, line, column);
        }
    }

    std::vector<int64_t> lhs_shape = lhs_d.type == DType::kTensor
                                         ? lhs_d.tensor.shape
                                         : std::vector<int64_t>{};
    std::vector<int64_t> rhs_shape = rhs_d.type == DType::kTensor
                                         ? rhs_d.tensor.shape
                                         : std::vector<int64_t>{};
    auto broadcast_shape = BroadcastShape(lhs_shape, rhs_shape);
    if (!broadcast_shape.has_value()) {
        throw util::Error("Tensor shapes are not broadcastable (lhs " +
                              ShapeToString(lhs_shape) + ", rhs " +
                              ShapeToString(rhs_shape) + ")",
                          0, 0);
    }

    const std::vector<int64_t>& out_shape = *broadcast_shape;
    if (out_shape.size() > kMaxTensorDims) {
        if (error)
            *error = "tensor rank exceeds GPU broadcast limit";
        return std::nullopt;
    }

    DType elem_target;
    if (lhs_d.type == DType::kTensor && rhs_d.type == DType::kTensor) {
        elem_target = PromoteType(lhs_d.tensor.elem_type,
                                  rhs_d.tensor.elem_type, line, column);
    } else if (lhs_d.type == DType::kTensor) {
        elem_target =
            PromoteType(lhs_d.tensor.elem_type, rhs_d.type, line, column);
    } else {
        elem_target =
            PromoteType(rhs_d.tensor.elem_type, lhs_d.type, line, column);
    }
    if (NeedsFp64(elem_target) && !exec.UseFp64()) {
        if (error)
            *error = "fp64 not supported on selected device";
        return std::nullopt;
    }

    auto out_value = Value::Tensor(out_shape, elem_target, 0.0);

    std::vector<int64_t> lhs_bstrides =
        lhs_d.type == DType::kTensor
            ? BroadcastStrides(lhs_d.tensor.shape, lhs_d.tensor.strides,
                               out_shape.size())
            : std::vector<int64_t>(out_shape.size(), 0);
    std::vector<int64_t> rhs_bstrides =
        rhs_d.type == DType::kTensor
            ? BroadcastStrides(rhs_d.tensor.shape, rhs_d.tensor.strides,
                               out_shape.size())
            : std::vector<int64_t>(out_shape.size(), 0);

    if (lhs_bstrides.size() > kMaxTensorDims ||
        rhs_bstrides.size() > kMaxTensorDims ||
        out_value.tensor.strides.size() > kMaxTensorDims) {
        if (error)
            *error = "tensor rank exceeds GPU broadcast limit";
        return std::nullopt;
    }

    BufferCleanup cleanup(exec);

    size_t lhs_count = lhs_d.type == DType::kTensor
                           ? static_cast<size_t>(lhs_d.tensor.size)
                           : 1;
    size_t rhs_count = rhs_d.type == DType::kTensor
                           ? static_cast<size_t>(rhs_d.tensor.size)
                           : 1;
    size_t out_count = static_cast<size_t>(out_value.tensor.size);
    size_t elem_bytes = exec.UseFp64() ? sizeof(double) : sizeof(float);
    auto lhs_buf_or = exec.AllocateBuffer(lhs_count * elem_bytes);
    if (!lhs_buf_or.ok()) {
        LogGpuError(exec.Type(), lhs_buf_or.status(), "elemwise");
        if (error)
            *error = lhs_buf_or.status().message;
        return std::nullopt;
    }
    auto rhs_buf_or = exec.AllocateBuffer(rhs_count * elem_bytes);
    if (!rhs_buf_or.ok()) {
        LogGpuError(exec.Type(), rhs_buf_or.status(), "elemwise");
        if (error)
            *error = rhs_buf_or.status().message;
        return std::nullopt;
    }
    auto out_buf_or = exec.AllocateBuffer(out_count * elem_bytes);
    if (!out_buf_or.ok()) {
        LogGpuError(exec.Type(), out_buf_or.status(), "elemwise");
        if (error)
            *error = out_buf_or.status().message;
        return std::nullopt;
    }

    GpuBuffer lhs_buf = lhs_buf_or.value();
    GpuBuffer rhs_buf = rhs_buf_or.value();
    GpuBuffer out_buf = out_buf_or.value();
    cleanup.Add(&lhs_buf);
    cleanup.Add(&rhs_buf);
    cleanup.Add(&out_buf);

    if (lhs_d.type == DType::kTensor) {
        Status status =
            exec.WriteBufferFromDouble(lhs_buf, lhs_d.tensor.Data(), lhs_count);
        if (!status.ok()) {
            LogGpuError(exec.Type(), status, "elemwise");
            if (error)
                *error = status.message;
            return std::nullopt;
        }
    } else {
        double scalar = lhs_d.f64;
        Status status = exec.WriteBufferFromDouble(lhs_buf, &scalar, 1);
        if (!status.ok()) {
            LogGpuError(exec.Type(), status, "elemwise");
            if (error)
                *error = status.message;
            return std::nullopt;
        }
    }

    if (rhs_d.type == DType::kTensor) {
        Status status =
            exec.WriteBufferFromDouble(rhs_buf, rhs_d.tensor.Data(), rhs_count);
        if (!status.ok()) {
            LogGpuError(exec.Type(), status, "elemwise");
            if (error)
                *error = status.message;
            return std::nullopt;
        }
    } else {
        double scalar = rhs_d.f64;
        Status status = exec.WriteBufferFromDouble(rhs_buf, &scalar, 1);
        if (!status.ok()) {
            LogGpuError(exec.Type(), status, "elemwise");
            if (error)
                *error = status.message;
            return std::nullopt;
        }
    }

    bool can_blas =
        (op == parser::BinaryOp::kAdd || op == parser::BinaryOp::kSub) &&
        lhs_d.type == DType::kTensor && rhs_d.type == DType::kTensor &&
        lhs_d.tensor.kind == TensorKind::kDense &&
        rhs_d.tensor.kind == TensorKind::kDense &&
        lhs_d.tensor.shape == rhs_d.tensor.shape &&
        out_count <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
        IsContiguousStrides(out_shape, out_value.tensor.strides) &&
        IsContiguousStrides(out_shape, lhs_bstrides) &&
        IsContiguousStrides(out_shape, rhs_bstrides);
    if (can_blas) {
        auto copy_or =
            exec.TryBlasCopy(lhs_buf, out_buf, static_cast<int64_t>(out_count));
        if (copy_or.ok() && copy_or.value()) {
            const double alpha = op == parser::BinaryOp::kAdd ? 1.0 : -1.0;
            auto axpy_or = exec.TryBlasAxpy(
                rhs_buf, out_buf, static_cast<int64_t>(out_count), alpha);
            if (axpy_or.ok() && axpy_or.value()) {
                auto out_data_or = exec.ReadBufferToDouble(out_buf, out_count);
                if (!out_data_or.ok()) {
                    LogGpuError(exec.Type(), out_data_or.status(), "elemwise");
                    if (error)
                        *error = out_data_or.status().message;
                    return std::nullopt;
                }
                auto out_dense = BuildDenseTensor(out_shape, elem_target,
                                                  out_data_or.value());
                if (!out_dense.has_value())
                    return std::nullopt;
                if (sparse_out) {
                    return sparse_kind == TensorKind::kSparseCSR
                               ? DenseToCSR(out_dense.value())
                               : DenseToCOO(out_dense.value());
                }
                return out_dense.value();
            }
            if (!axpy_or.ok() &&
                axpy_or.status().code != StatusCode::kUnavailable) {
                LogGpuError(exec.Type(), axpy_or.status(), "elemwise_blas");
                if (error)
                    *error = axpy_or.status().message;
                return std::nullopt;
            }
        } else if (!copy_or.ok() &&
                   copy_or.status().code != StatusCode::kUnavailable) {
            LogGpuError(exec.Type(), copy_or.status(), "elemwise_blas");
            if (error)
                *error = copy_or.status().message;
            return std::nullopt;
        }
    }

    bool can_vectorize =
        exec.VectorizeEnabled() && !exec.UseFp64() &&
        lhs_d.type == DType::kTensor && rhs_d.type == DType::kTensor &&
        IsContiguousStrides(out_shape, out_value.tensor.strides) &&
        IsContiguousStrides(out_shape, lhs_bstrides) &&
        IsContiguousStrides(out_shape, rhs_bstrides);
    key.vectorize = can_vectorize;
    spec = ElemwiseKernel(key, op);
    if (spec.name.empty())
        return std::nullopt;
    bool use_vector_kernel = can_vectorize && !exec.UseFp64();
    if (spec.name.find("_vec") == std::string_view::npos) {
        use_vector_kernel = false;
    }

    auto kernel_or = exec.GetKernel(spec);
    if (!kernel_or.ok()) {
        LogGpuError(exec.Type(), kernel_or.status(), "elemwise");
        if (error)
            *error = kernel_or.status().message;
        return std::nullopt;
    }

    ElemwiseParams params;
    params.count = static_cast<uint64_t>(out_count);
    params.op = 0;
    params.dtype = KernelDType(exec, elem_target);
    params.ndim = static_cast<uint32_t>(out_shape.size());
    params.flags =
        KernelFlags(exec.ExecConfig(), use_vector_kernel, exec.UseFp64());
    FillParamArray(params.shape, kMaxTensorDims, out_shape);
    FillParamArray(params.out_strides, kMaxTensorDims,
                   out_value.tensor.strides);
    FillParamArray(params.lhs_strides, kMaxTensorDims, lhs_bstrides);
    FillParamArray(params.rhs_strides, kMaxTensorDims, rhs_bstrides);

    LaunchConfig cfg =
        use_vector_kernel
            ? MakeVectorLaunch(params.count, exec.UseFp64() ? 2u : 4u,
                               exec.DeviceCaps())
            : Make1DLaunch(params.count, exec.DeviceCaps());
    std::vector<GpuArg> args;
    args.push_back(GpuArg::Buffer(lhs_buf));
    args.push_back(GpuArg::Buffer(rhs_buf));
    args.push_back(GpuArg::Buffer(out_buf));
    args.push_back(GpuArg::Value(&params, sizeof(params)));

    Status status = exec.LaunchKernel(kernel_or.value(), cfg, args);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "elemwise");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    auto out_data_or = exec.ReadBufferToDouble(out_buf, out_count);
    if (!out_data_or.ok()) {
        LogGpuError(exec.Type(), out_data_or.status(), "elemwise");
        if (error)
            *error = out_data_or.status().message;
        return std::nullopt;
    }

    auto out_dense =
        BuildDenseTensor(out_shape, elem_target, out_data_or.value());
    if (!out_dense.has_value())
        return std::nullopt;

    if (sparse_out) {
        return sparse_kind == TensorKind::kSparseCSR
                   ? DenseToCSR(out_dense.value())
                   : DenseToCOO(out_dense.value());
    }
    return out_dense.value();
}

std::optional<Value> TryGpuReduce(const Value& v,
                                  ReduceKind kind,
                                  int line,
                                  int column,
                                  std::string* error) {
    auto& exec = GpuExecutor::Instance();
    if (!exec.Enabled())
        return std::nullopt;
    if (v.type != DType::kTensor)
        return std::nullopt;
    if (v.tensor.kind == TensorKind::kRagged)
        return std::nullopt;

    Value dense = v;
    if (v.tensor.kind != TensorKind::kDense) {
        dense = ToDenseTensor(v, line, column);
    }
    if (NeedsFp64(dense.tensor.elem_type) && !exec.UseFp64()) {
        if (error)
            *error = "fp64 not supported on selected device";
        return std::nullopt;
    }

    KernelSpec spec = ReduceKernel(exec.DispatchKey(), kind);
    if (spec.name.empty())
        return std::nullopt;
    auto kernel_or = exec.GetKernel(spec);
    if (!kernel_or.ok()) {
        LogGpuError(exec.Type(), kernel_or.status(), "reduce");
        if (error)
            *error = kernel_or.status().message;
        return std::nullopt;
    }

    BufferCleanup cleanup(exec);
    size_t count = static_cast<size_t>(dense.tensor.size);
    size_t elem_bytes = exec.UseFp64() ? sizeof(double) : sizeof(float);

    auto in_buf_or = exec.AllocateBuffer(count * elem_bytes);
    if (!in_buf_or.ok()) {
        LogGpuError(exec.Type(), in_buf_or.status(), "reduce");
        if (error)
            *error = in_buf_or.status().message;
        return std::nullopt;
    }
    auto out_buf_or = exec.AllocateBuffer(elem_bytes);
    if (!out_buf_or.ok()) {
        LogGpuError(exec.Type(), out_buf_or.status(), "reduce");
        if (error)
            *error = out_buf_or.status().message;
        return std::nullopt;
    }

    GpuBuffer in_buf = in_buf_or.value();
    GpuBuffer out_buf = out_buf_or.value();
    cleanup.Add(&in_buf);
    cleanup.Add(&out_buf);

    Status status =
        exec.WriteBufferFromDouble(in_buf, dense.tensor.Data(), count);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "reduce");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    ReduceParams params;
    params.count = static_cast<uint64_t>(count);
    params.op = 0;
    params.dtype = KernelDType(exec, dense.tensor.elem_type);
    params.flags = KernelFlags(exec.ExecConfig(), false, exec.UseFp64());
    params.stride = 0;

    LaunchConfig cfg = MakeReduceLaunch(exec.DeviceCaps());
    std::vector<GpuArg> args;
    args.push_back(GpuArg::Buffer(in_buf));
    args.push_back(GpuArg::Buffer(out_buf));
    args.push_back(GpuArg::Value(&params, sizeof(params)));

    status = exec.LaunchKernel(kernel_or.value(), cfg, args);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "reduce");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    auto out_data_or = exec.ReadBufferToDouble(out_buf, 1);
    if (!out_data_or.ok()) {
        LogGpuError(exec.Type(), out_data_or.status(), "reduce");
        if (error)
            *error = out_data_or.status().message;
        return std::nullopt;
    }

    Value raw = Value::F64(out_data_or.value()[0]);
    return CastTo(dense.tensor.elem_type, raw, line, column);
}

