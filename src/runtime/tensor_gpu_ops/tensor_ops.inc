std::optional<Value> TryGpuTranspose(const Value& v,
                                     int line,
                                     int column,
                                     std::string* error) {
    auto& exec = GpuExecutor::Instance();
    if (!exec.Enabled())
        return std::nullopt;
    if (v.type != DType::kTensor)
        return std::nullopt;

    Value dense = ToDenseTensor(v, line, column);
    if (dense.tensor.shape.size() != 2) {
        throw util::Error("transpose supports only 2D tensors", line, column);
    }
    if (NeedsFp64(dense.tensor.elem_type) && !exec.UseFp64()) {
        if (error)
            *error = "fp64 not supported on selected device";
        return std::nullopt;
    }

    auto kernel_or = exec.GetKernel(
        DispatchKernel(KernelOp::kTranspose, exec.DispatchKey()));
    if (!kernel_or.ok()) {
        LogGpuError(exec.Type(), kernel_or.status(), "transpose");
        if (error)
            *error = kernel_or.status().message;
        return std::nullopt;
    }

    const int64_t rows = dense.tensor.shape[0];
    const int64_t cols = dense.tensor.shape[1];
    const size_t count = static_cast<size_t>(dense.tensor.size);
    size_t elem_bytes = exec.UseFp64() ? sizeof(double) : sizeof(float);
    GpuKernel gpu_kernel = kernel_or.value();
    uint32_t preferred_tile = TileFromKernelName(gpu_kernel.name, 16);
    uint32_t tile = SelectTransposeTile(exec.DeviceCaps(), preferred_tile,
                                        elem_bytes, exec.PreferSmallTiles());
    if (tile == 0) {
        if (error)
            *error = "transpose tile exceeds device limits";
        return std::nullopt;
    }
    if (tile != preferred_tile) {
        KernelSpec alt{tile == 8 ? "lattice_transpose_t8"
                                 : "lattice_transpose"};
        auto alt_or = exec.GetKernel(alt);
        if (!alt_or.ok()) {
            if (error)
                *error = alt_or.status().message;
            return std::nullopt;
        }
        gpu_kernel = alt_or.value();
    }

    BufferCleanup cleanup(exec);
    auto in_buf_or = exec.AllocateBuffer(count * elem_bytes);
    if (!in_buf_or.ok()) {
        LogGpuError(exec.Type(), in_buf_or.status(), "transpose");
        if (error)
            *error = in_buf_or.status().message;
        return std::nullopt;
    }
    auto out_buf_or = exec.AllocateBuffer(count * elem_bytes);
    if (!out_buf_or.ok()) {
        LogGpuError(exec.Type(), out_buf_or.status(), "transpose");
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
        LogGpuError(exec.Type(), status, "transpose");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    TransposeParams params;
    params.rows = static_cast<uint64_t>(rows);
    params.cols = static_cast<uint64_t>(cols);
    params.dtype = KernelDType(exec, dense.tensor.elem_type);
    params.flags = KernelFlags(exec.ExecConfig(), false, exec.UseFp64());

    LaunchConfig cfg =
        MakeTiled2DLaunch(static_cast<uint64_t>(cols),
                          static_cast<uint64_t>(rows), tile, exec.DeviceCaps());
    std::vector<GpuArg> args;
    args.push_back(GpuArg::Buffer(in_buf));
    args.push_back(GpuArg::Buffer(out_buf));
    args.push_back(GpuArg::Value(&params, sizeof(params)));

    status = exec.LaunchKernel(gpu_kernel, cfg, args);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "transpose");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    auto out_data_or = exec.ReadBufferToDouble(out_buf, count);
    if (!out_data_or.ok()) {
        LogGpuError(exec.Type(), out_data_or.status(), "transpose");
        if (error)
            *error = out_data_or.status().message;
        return std::nullopt;
    }

    auto out_dense = BuildDenseTensor({cols, rows}, dense.tensor.elem_type,
                                      out_data_or.value());
    if (!out_dense.has_value())
        return std::nullopt;
    return out_dense.value();
}

std::optional<Value> TryGpuMatmul(const Value& lhs,
                                  const Value& rhs,
                                  int line,
                                  int column,
                                  std::string* error) {
    auto& exec = GpuExecutor::Instance();
    if (!exec.Enabled())
        return std::nullopt;
    if (lhs.type != DType::kTensor || rhs.type != DType::kTensor) {
        throw util::Error("matmul expects tensor arguments", line, column);
    }

    Value A = ToDenseTensor(lhs, line, column);
    Value B = ToDenseTensor(rhs, line, column);
    if (A.tensor.shape.size() != 2 || B.tensor.shape.size() != 2) {
        throw util::Error("matmul supports only 2D tensors", line, column);
    }
    int64_t m = A.tensor.shape[0];
    int64_t k = A.tensor.shape[1];
    int64_t k2 = B.tensor.shape[0];
    int64_t n = B.tensor.shape[1];
    if (k != k2) {
        throw util::Error("matmul shape mismatch", line, column);
    }

    DType elem =
        PromoteType(A.tensor.elem_type, B.tensor.elem_type, line, column);
    if (NeedsFp64(elem) && !exec.UseFp64()) {
        if (error)
            *error = "fp64 not supported on selected device";
        return std::nullopt;
    }

    size_t elem_bytes = exec.UseFp64() ? sizeof(double) : sizeof(float);
    size_t a_count = static_cast<size_t>(A.tensor.size);
    size_t b_count = static_cast<size_t>(B.tensor.size);
    size_t c_count = static_cast<size_t>(m * n);

    BufferCleanup cleanup(exec);
    auto a_buf_or = exec.AllocateBuffer(a_count * elem_bytes);
    if (!a_buf_or.ok()) {
        LogGpuError(exec.Type(), a_buf_or.status(), "matmul");
        if (error)
            *error = a_buf_or.status().message;
        return std::nullopt;
    }
    auto b_buf_or = exec.AllocateBuffer(b_count * elem_bytes);
    if (!b_buf_or.ok()) {
        LogGpuError(exec.Type(), b_buf_or.status(), "matmul");
        if (error)
            *error = b_buf_or.status().message;
        return std::nullopt;
    }
    auto c_buf_or = exec.AllocateBuffer(c_count * elem_bytes);
    if (!c_buf_or.ok()) {
        LogGpuError(exec.Type(), c_buf_or.status(), "matmul");
        if (error)
            *error = c_buf_or.status().message;
        return std::nullopt;
    }

    GpuBuffer a_buf = a_buf_or.value();
    GpuBuffer b_buf = b_buf_or.value();
    GpuBuffer c_buf = c_buf_or.value();
    cleanup.Add(&a_buf);
    cleanup.Add(&b_buf);
    cleanup.Add(&c_buf);

    Status status = exec.WriteBufferFromDouble(a_buf, A.tensor.Data(), a_count);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "matmul");
        if (error)
            *error = status.message;
        return std::nullopt;
    }
    status = exec.WriteBufferFromDouble(b_buf, B.tensor.Data(), b_count);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "matmul");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    auto blas_or = exec.TryBlasMatmul(a_buf, b_buf, c_buf, m, n, k);
    if (blas_or.ok() && blas_or.value()) {
        auto out_data_or = exec.ReadBufferToDouble(c_buf, c_count);
        if (!out_data_or.ok()) {
            LogGpuError(exec.Type(), out_data_or.status(), "matmul_blas");
            if (error)
                *error = out_data_or.status().message;
            return std::nullopt;
        }
        auto out_dense = BuildDenseTensor({m, n}, elem, out_data_or.value());
        if (!out_dense.has_value())
            return std::nullopt;
        return out_dense.value();
    }
    if (!blas_or.ok() && blas_or.status().code != StatusCode::kUnavailable) {
        LogGpuError(exec.Type(), blas_or.status(), "matmul_blas");
    }
    if (error) {
        if (!blas_or.ok()) {
            *error = blas_or.status().message;
        } else {
            *error = "BLAS is required for matmul on this backend";
        }
    }
    return std::nullopt;
}

std::optional<Value> TryGpuConv2d(const Value& input,
                                  const Value& kernel,
                                  int line,
                                  int column,
                                  std::string* error) {
    auto& exec = GpuExecutor::Instance();
    if (!exec.Enabled())
        return std::nullopt;
    Value in = ToDenseTensor(input, line, column);
    Value k = ToDenseTensor(kernel, line, column);
    if (in.type != DType::kTensor || k.type != DType::kTensor) {
        throw util::Error("conv2d expects tensor arguments", line, column);
    }
    if (in.tensor.shape.size() != 2 || k.tensor.shape.size() != 2) {
        throw util::Error("conv2d supports 2D tensors only", line, column);
    }
    int64_t h = in.tensor.shape[0];
    int64_t w = in.tensor.shape[1];
    int64_t kh = k.tensor.shape[0];
    int64_t kw = k.tensor.shape[1];
    if (kh > h || kw > w) {
        throw util::Error("conv2d kernel larger than input", line, column);
    }
    int64_t oh = h - kh + 1;
    int64_t ow = w - kw + 1;

    DType elem =
        PromoteType(in.tensor.elem_type, k.tensor.elem_type, line, column);
    if (NeedsFp64(elem) && !exec.UseFp64()) {
        if (error)
            *error = "fp64 not supported on selected device";
        return std::nullopt;
    }

    auto kernel_or =
        exec.GetKernel(DispatchKernel(KernelOp::kConv2d, exec.DispatchKey()));
    if (!kernel_or.ok()) {
        LogGpuError(exec.Type(), kernel_or.status(), "conv2d");
        if (error)
            *error = kernel_or.status().message;
        return std::nullopt;
    }

    size_t elem_bytes = exec.UseFp64() ? sizeof(double) : sizeof(float);
    GpuKernel gpu_kernel = kernel_or.value();
    uint32_t preferred_tile = TileFromKernelName(gpu_kernel.name, 16);
    uint32_t tile = SelectConv2dTile(exec.DeviceCaps(), preferred_tile,
                                     elem_bytes, exec.PreferSmallTiles());
    if (tile == 0) {
        if (error)
            *error = "conv2d tile exceeds device limits";
        return std::nullopt;
    }
    if (tile != preferred_tile) {
        KernelSpec alt{tile == 8 ? "lattice_conv2d_t8" : "lattice_conv2d_t16"};
        auto alt_or = exec.GetKernel(alt);
        if (!alt_or.ok()) {
            if (error)
                *error = alt_or.status().message;
            return std::nullopt;
        }
        gpu_kernel = alt_or.value();
    }
    size_t in_count = static_cast<size_t>(in.tensor.size);
    size_t k_count = static_cast<size_t>(k.tensor.size);
    size_t out_count = static_cast<size_t>(oh * ow);

    BufferCleanup cleanup(exec);
    auto in_buf_or = exec.AllocateBuffer(in_count * elem_bytes);
    if (!in_buf_or.ok()) {
        LogGpuError(exec.Type(), in_buf_or.status(), "conv2d");
        if (error)
            *error = in_buf_or.status().message;
        return std::nullopt;
    }
    auto k_buf_or = exec.AllocateBuffer(k_count * elem_bytes);
    if (!k_buf_or.ok()) {
        LogGpuError(exec.Type(), k_buf_or.status(), "conv2d");
        if (error)
            *error = k_buf_or.status().message;
        return std::nullopt;
    }
    auto out_buf_or = exec.AllocateBuffer(out_count * elem_bytes);
    if (!out_buf_or.ok()) {
        LogGpuError(exec.Type(), out_buf_or.status(), "conv2d");
        if (error)
            *error = out_buf_or.status().message;
        return std::nullopt;
    }

    GpuBuffer in_buf = in_buf_or.value();
    GpuBuffer k_buf = k_buf_or.value();
    GpuBuffer out_buf = out_buf_or.value();
    cleanup.Add(&in_buf);
    cleanup.Add(&k_buf);
    cleanup.Add(&out_buf);

    Status status =
        exec.WriteBufferFromDouble(in_buf, in.tensor.Data(), in_count);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "conv2d");
        if (error)
            *error = status.message;
        return std::nullopt;
    }
    status = exec.WriteBufferFromDouble(k_buf, k.tensor.Data(), k_count);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "conv2d");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    Conv2dParams params;
    params.in_h = static_cast<uint64_t>(h);
    params.in_w = static_cast<uint64_t>(w);
    params.k_h = static_cast<uint64_t>(kh);
    params.k_w = static_cast<uint64_t>(kw);
    params.out_h = static_cast<uint64_t>(oh);
    params.out_w = static_cast<uint64_t>(ow);
    params.dtype = KernelDType(exec, elem);
    params.flags = KernelFlags(exec.ExecConfig(), false, exec.UseFp64());

    LaunchConfig cfg =
        MakeTiled2DLaunch(static_cast<uint64_t>(ow), static_cast<uint64_t>(oh),
                          tile, exec.DeviceCaps());
    std::vector<GpuArg> args;
    args.push_back(GpuArg::Buffer(in_buf));
    args.push_back(GpuArg::Buffer(k_buf));
    args.push_back(GpuArg::Buffer(out_buf));
    args.push_back(GpuArg::Value(&params, sizeof(params)));

    status = exec.LaunchKernel(gpu_kernel, cfg, args);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "conv2d");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    auto out_data_or = exec.ReadBufferToDouble(out_buf, out_count);
    if (!out_data_or.ok()) {
        LogGpuError(exec.Type(), out_data_or.status(), "conv2d");
        if (error)
            *error = out_data_or.status().message;
        return std::nullopt;
    }

    auto out_dense = BuildDenseTensor({oh, ow}, elem, out_data_or.value());
    if (!out_dense.has_value())
        return std::nullopt;
    return out_dense.value();
}

std::optional<Value> TryGpuMaxPool2d(const Value& input,
                                     int64_t k_h,
                                     int64_t k_w,
                                     int line,
                                     int column,
                                     std::string* error) {
    auto& exec = GpuExecutor::Instance();
    if (!exec.Enabled())
        return std::nullopt;
    Value in = ToDenseTensor(input, line, column);
    if (in.type != DType::kTensor || in.tensor.shape.size() != 2) {
        throw util::Error("max_pool2d expects a 2D tensor", line, column);
    }
    if (k_h <= 0 || k_w <= 0) {
        throw util::Error("max_pool2d kernel sizes must be positive", line,
                          column);
    }
    int64_t h = in.tensor.shape[0];
    int64_t w = in.tensor.shape[1];
    int64_t oh = h / k_h;
    int64_t ow = w / k_w;

    auto kernel_or = exec.GetKernel({"lattice_max_pool2d"});
    if (!kernel_or.ok()) {
        LogGpuError(exec.Type(), kernel_or.status(), "max_pool2d");
        if (error)
            *error = kernel_or.status().message;
        return std::nullopt;
    }

    size_t elem_bytes = exec.UseFp64() ? sizeof(double) : sizeof(float);
    size_t in_count = static_cast<size_t>(in.tensor.size);
    size_t out_count = static_cast<size_t>(oh * ow);

    BufferCleanup cleanup(exec);
    auto in_buf_or = exec.AllocateBuffer(in_count * elem_bytes);
    if (!in_buf_or.ok()) {
        LogGpuError(exec.Type(), in_buf_or.status(), "max_pool2d");
        if (error)
            *error = in_buf_or.status().message;
        return std::nullopt;
    }
    auto out_buf_or = exec.AllocateBuffer(out_count * elem_bytes);
    if (!out_buf_or.ok()) {
        LogGpuError(exec.Type(), out_buf_or.status(), "max_pool2d");
        if (error)
            *error = out_buf_or.status().message;
        return std::nullopt;
    }

    GpuBuffer in_buf = in_buf_or.value();
    GpuBuffer out_buf = out_buf_or.value();
    cleanup.Add(&in_buf);
    cleanup.Add(&out_buf);

    Status status =
        exec.WriteBufferFromDouble(in_buf, in.tensor.Data(), in_count);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "max_pool2d");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    Pool2dParams params;
    params.in_h = static_cast<uint64_t>(h);
    params.in_w = static_cast<uint64_t>(w);
    params.k_h = static_cast<uint64_t>(k_h);
    params.k_w = static_cast<uint64_t>(k_w);
    params.out_h = static_cast<uint64_t>(oh);
    params.out_w = static_cast<uint64_t>(ow);

    LaunchConfig cfg =
        Make2DLaunch(static_cast<uint64_t>(ow), static_cast<uint64_t>(oh));
    std::vector<GpuArg> args;
    args.push_back(GpuArg::Buffer(in_buf));
    args.push_back(GpuArg::Buffer(out_buf));
    args.push_back(GpuArg::Value(&params, sizeof(params)));

    status = exec.LaunchKernel(kernel_or.value(), cfg, args);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "max_pool2d");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    auto out_data_or = exec.ReadBufferToDouble(out_buf, out_count);
    if (!out_data_or.ok()) {
        LogGpuError(exec.Type(), out_data_or.status(), "max_pool2d");
        if (error)
            *error = out_data_or.status().message;
        return std::nullopt;
    }

    auto out_dense =
        BuildDenseTensor({oh, ow}, in.tensor.elem_type, out_data_or.value());
    if (!out_dense.has_value())
        return std::nullopt;
    return out_dense.value();
}

std::optional<Value> TryGpuFft1d(const Value& input,
                                 int line,
                                 int column,
                                 std::string* error) {
    auto& exec = GpuExecutor::Instance();
    if (!exec.Enabled())
        return std::nullopt;
    Value in = ToDenseTensor(input, line, column);
    if (in.type != DType::kTensor || in.tensor.shape.size() != 1) {
        throw util::Error("fft1d expects a 1D tensor", line, column);
    }
    int64_t n = in.tensor.shape[0];

    auto kernel_or = exec.GetKernel({"lattice_fft1d"});
    if (!kernel_or.ok()) {
        LogGpuError(exec.Type(), kernel_or.status(), "fft1d");
        if (error)
            *error = kernel_or.status().message;
        return std::nullopt;
    }

    size_t elem_bytes = exec.UseFp64() ? sizeof(double) : sizeof(float);
    size_t count = static_cast<size_t>(n);

    BufferCleanup cleanup(exec);
    auto in_buf_or = exec.AllocateBuffer(count * elem_bytes);
    if (!in_buf_or.ok()) {
        LogGpuError(exec.Type(), in_buf_or.status(), "fft1d");
        if (error)
            *error = in_buf_or.status().message;
        return std::nullopt;
    }
    auto real_buf_or = exec.AllocateBuffer(count * elem_bytes);
    if (!real_buf_or.ok()) {
        LogGpuError(exec.Type(), real_buf_or.status(), "fft1d");
        if (error)
            *error = real_buf_or.status().message;
        return std::nullopt;
    }
    auto imag_buf_or = exec.AllocateBuffer(count * elem_bytes);
    if (!imag_buf_or.ok()) {
        LogGpuError(exec.Type(), imag_buf_or.status(), "fft1d");
        if (error)
            *error = imag_buf_or.status().message;
        return std::nullopt;
    }

    GpuBuffer in_buf = in_buf_or.value();
    GpuBuffer real_buf = real_buf_or.value();
    GpuBuffer imag_buf = imag_buf_or.value();
    cleanup.Add(&in_buf);
    cleanup.Add(&real_buf);
    cleanup.Add(&imag_buf);

    Status status = exec.WriteBufferFromDouble(in_buf, in.tensor.Data(), count);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "fft1d");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    FftParams params;
    params.n = static_cast<uint64_t>(n);

    LaunchConfig cfg =
        Make1DLaunch(static_cast<uint64_t>(n), exec.DeviceCaps());
    std::vector<GpuArg> args;
    args.push_back(GpuArg::Buffer(in_buf));
    args.push_back(GpuArg::Buffer(real_buf));
    args.push_back(GpuArg::Buffer(imag_buf));
    args.push_back(GpuArg::Value(&params, sizeof(params)));

    status = exec.LaunchKernel(kernel_or.value(), cfg, args);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "fft1d");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    auto real_or = exec.ReadBufferToDouble(real_buf, count);
    if (!real_or.ok()) {
        LogGpuError(exec.Type(), real_or.status(), "fft1d");
        if (error)
            *error = real_or.status().message;
        return std::nullopt;
    }
    auto imag_or = exec.ReadBufferToDouble(imag_buf, count);
    if (!imag_or.ok()) {
        LogGpuError(exec.Type(), imag_or.status(), "fft1d");
        if (error)
            *error = imag_or.status().message;
        return std::nullopt;
    }

    Value real_t = Value::Tensor({n}, DType::kF64, 0.0);
    Value imag_t = Value::Tensor({n}, DType::kF64, 0.0);
    for (int64_t i = 0; i < n; ++i) {
        real_t.tensor.Data()[i] = real_or.value()[static_cast<size_t>(i)];
        imag_t.tensor.Data()[i] = imag_or.value()[static_cast<size_t>(i)];
    }
    return Value::Tuple({real_t, imag_t});
}

