std::optional<Value> TryGpuSolve(const Value& a,
                                 const Value& b,
                                 int line,
                                 int column,
                                 std::string* error) {
    auto& exec = GpuExecutor::Instance();
    if (!exec.Enabled())
        return std::nullopt;
    Value A = ToDenseTensor(a, line, column);
    Value B = ToDenseTensor(b, line, column);
    if (A.type != DType::kTensor || B.type != DType::kTensor) {
        throw util::Error("solve expects tensor arguments", line, column);
    }
    if (A.tensor.shape.size() != 2) {
        throw util::Error("solve expects a 2D coefficient matrix", line,
                          column);
    }
    int64_t n = A.tensor.shape[0];
    if (A.tensor.shape[1] != n) {
        throw util::Error("solve requires a square matrix", line, column);
    }
    int64_t rhs_cols = 0;
    if (B.tensor.shape.size() == 1) {
        if (B.tensor.shape[0] != n) {
            throw util::Error("solve rhs length must match matrix rows", line,
                              column);
        }
        rhs_cols = 1;
    } else if (B.tensor.shape.size() == 2) {
        if (B.tensor.shape[0] != n) {
            throw util::Error("solve rhs rows must match matrix rows", line,
                              column);
        }
        rhs_cols = B.tensor.shape[1];
    } else {
        throw util::Error("solve rhs must be 1D or 2D tensor", line, column);
    }

    auto kernel_or = exec.GetKernel({"lattice_solve"});
    if (!kernel_or.ok()) {
        LogGpuError(exec.Type(), kernel_or.status(), "solve");
        if (error)
            *error = kernel_or.status().message;
        return std::nullopt;
    }

    size_t elem_bytes = exec.UseFp64() ? sizeof(double) : sizeof(float);
    size_t a_count = static_cast<size_t>(A.tensor.size);
    size_t b_count = static_cast<size_t>(B.tensor.size);
    size_t out_count = static_cast<size_t>(n * rhs_cols);

    BufferCleanup cleanup(exec);
    auto a_buf_or = exec.AllocateBuffer(a_count * elem_bytes);
    if (!a_buf_or.ok()) {
        LogGpuError(exec.Type(), a_buf_or.status(), "solve");
        if (error)
            *error = a_buf_or.status().message;
        return std::nullopt;
    }
    auto b_buf_or = exec.AllocateBuffer(b_count * elem_bytes);
    if (!b_buf_or.ok()) {
        LogGpuError(exec.Type(), b_buf_or.status(), "solve");
        if (error)
            *error = b_buf_or.status().message;
        return std::nullopt;
    }
    auto out_buf_or = exec.AllocateBuffer(out_count * elem_bytes);
    if (!out_buf_or.ok()) {
        LogGpuError(exec.Type(), out_buf_or.status(), "solve");
        if (error)
            *error = out_buf_or.status().message;
        return std::nullopt;
    }
    auto scratch_or = exec.AllocateBuffer(a_count * elem_bytes);
    if (!scratch_or.ok()) {
        LogGpuError(exec.Type(), scratch_or.status(), "solve");
        if (error)
            *error = scratch_or.status().message;
        return std::nullopt;
    }
    auto status_or = exec.AllocateBuffer(sizeof(int));
    if (!status_or.ok()) {
        LogGpuError(exec.Type(), status_or.status(), "solve");
        if (error)
            *error = status_or.status().message;
        return std::nullopt;
    }

    GpuBuffer a_buf = a_buf_or.value();
    GpuBuffer b_buf = b_buf_or.value();
    GpuBuffer out_buf = out_buf_or.value();
    GpuBuffer scratch_buf = scratch_or.value();
    GpuBuffer status_buf = status_or.value();
    cleanup.Add(&a_buf);
    cleanup.Add(&b_buf);
    cleanup.Add(&out_buf);
    cleanup.Add(&scratch_buf);
    cleanup.Add(&status_buf);

    Status status = exec.WriteBufferFromDouble(a_buf, A.tensor.Data(), a_count);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "solve");
        if (error)
            *error = status.message;
        return std::nullopt;
    }
    status = exec.WriteBufferFromDouble(b_buf, B.tensor.Data(), b_count);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "solve");
        if (error)
            *error = status.message;
        return std::nullopt;
    }
    int zero = 0;
    status = exec.WriteBuffer(status_buf, &zero, sizeof(zero));
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "solve");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    SolveParams params;
    params.n = static_cast<uint64_t>(n);
    params.rhs_cols = static_cast<uint64_t>(rhs_cols);

    LaunchConfig cfg = MakeSingleLaunch();
    std::vector<GpuArg> args;
    args.push_back(GpuArg::Buffer(a_buf));
    args.push_back(GpuArg::Buffer(b_buf));
    args.push_back(GpuArg::Buffer(out_buf));
    args.push_back(GpuArg::Buffer(scratch_buf));
    args.push_back(GpuArg::Buffer(status_buf));
    args.push_back(GpuArg::Value(&params, sizeof(params)));

    status = exec.LaunchKernel(kernel_or.value(), cfg, args);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "solve");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    int status_code = 0;
    status = exec.ReadBuffer(status_buf, &status_code, sizeof(status_code));
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "solve");
        if (error)
            *error = status.message;
        return std::nullopt;
    }
    if (status_code != 0) {
        throw util::Error("solve singular matrix", line, column);
    }

    auto out_data_or = exec.ReadBufferToDouble(out_buf, out_count);
    if (!out_data_or.ok()) {
        LogGpuError(exec.Type(), out_data_or.status(), "solve");
        if (error)
            *error = out_data_or.status().message;
        return std::nullopt;
    }

    DType elem =
        PromoteType(A.tensor.elem_type, B.tensor.elem_type, line, column);
    auto out_dense = BuildDenseTensor({n, rhs_cols}, elem, out_data_or.value());
    if (!out_dense.has_value())
        return std::nullopt;
    if (rhs_cols == 1) {
        out_dense->tensor.shape = {n};
        out_dense->tensor.strides = {1};
        out_dense->tensor.size = n;
    }
    return out_dense.value();
}

std::optional<Value> TryGpuLu(const Value& a,
                              int line,
                              int column,
                              std::string* error) {
    auto& exec = GpuExecutor::Instance();
    if (!exec.Enabled())
        return std::nullopt;
    Value A = ToDenseTensor(a, line, column);
    if (A.type != DType::kTensor || A.tensor.shape.size() != 2 ||
        A.tensor.shape[0] != A.tensor.shape[1]) {
        throw util::Error("lu expects a square 2D tensor", line, column);
    }
    int64_t n = A.tensor.shape[0];

    auto kernel_or = exec.GetKernel({"lattice_lu"});
    if (!kernel_or.ok()) {
        LogGpuError(exec.Type(), kernel_or.status(), "lu");
        if (error)
            *error = kernel_or.status().message;
        return std::nullopt;
    }

    size_t elem_bytes = exec.UseFp64() ? sizeof(double) : sizeof(float);
    size_t a_count = static_cast<size_t>(A.tensor.size);
    size_t out_count = static_cast<size_t>(n * n);

    BufferCleanup cleanup(exec);
    auto a_buf_or = exec.AllocateBuffer(a_count * elem_bytes);
    if (!a_buf_or.ok()) {
        LogGpuError(exec.Type(), a_buf_or.status(), "lu");
        if (error)
            *error = a_buf_or.status().message;
        return std::nullopt;
    }
    auto l_buf_or = exec.AllocateBuffer(out_count * elem_bytes);
    if (!l_buf_or.ok()) {
        LogGpuError(exec.Type(), l_buf_or.status(), "lu");
        if (error)
            *error = l_buf_or.status().message;
        return std::nullopt;
    }
    auto u_buf_or = exec.AllocateBuffer(out_count * elem_bytes);
    if (!u_buf_or.ok()) {
        LogGpuError(exec.Type(), u_buf_or.status(), "lu");
        if (error)
            *error = u_buf_or.status().message;
        return std::nullopt;
    }
    auto status_or = exec.AllocateBuffer(sizeof(int));
    if (!status_or.ok()) {
        LogGpuError(exec.Type(), status_or.status(), "lu");
        if (error)
            *error = status_or.status().message;
        return std::nullopt;
    }

    GpuBuffer a_buf = a_buf_or.value();
    GpuBuffer l_buf = l_buf_or.value();
    GpuBuffer u_buf = u_buf_or.value();
    GpuBuffer status_buf = status_or.value();
    cleanup.Add(&a_buf);
    cleanup.Add(&l_buf);
    cleanup.Add(&u_buf);
    cleanup.Add(&status_buf);

    Status status = exec.WriteBufferFromDouble(a_buf, A.tensor.Data(), a_count);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "lu");
        if (error)
            *error = status.message;
        return std::nullopt;
    }
    int zero = 0;
    status = exec.WriteBuffer(status_buf, &zero, sizeof(zero));
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "lu");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    LuParams params;
    params.n = static_cast<uint64_t>(n);

    LaunchConfig cfg = MakeSingleLaunch();
    std::vector<GpuArg> args;
    args.push_back(GpuArg::Buffer(a_buf));
    args.push_back(GpuArg::Buffer(l_buf));
    args.push_back(GpuArg::Buffer(u_buf));
    args.push_back(GpuArg::Buffer(status_buf));
    args.push_back(GpuArg::Value(&params, sizeof(params)));

    status = exec.LaunchKernel(kernel_or.value(), cfg, args);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "lu");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    int status_code = 0;
    status = exec.ReadBuffer(status_buf, &status_code, sizeof(status_code));
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "lu");
        if (error)
            *error = status.message;
        return std::nullopt;
    }
    if (status_code != 0) {
        throw util::Error("lu singular matrix", line, column);
    }

    auto l_or = exec.ReadBufferToDouble(l_buf, out_count);
    if (!l_or.ok()) {
        LogGpuError(exec.Type(), l_or.status(), "lu");
        if (error)
            *error = l_or.status().message;
        return std::nullopt;
    }
    auto u_or = exec.ReadBufferToDouble(u_buf, out_count);
    if (!u_or.ok()) {
        LogGpuError(exec.Type(), u_or.status(), "lu");
        if (error)
            *error = u_or.status().message;
        return std::nullopt;
    }

    auto l_val = BuildDenseTensor({n, n}, A.tensor.elem_type, l_or.value());
    auto u_val = BuildDenseTensor({n, n}, A.tensor.elem_type, u_or.value());
    if (!l_val.has_value() || !u_val.has_value())
        return std::nullopt;
    return Value::Tuple({l_val.value(), u_val.value()});
}

std::optional<Value> TryGpuQr(const Value& a,
                              int line,
                              int column,
                              std::string* error) {
    auto& exec = GpuExecutor::Instance();
    if (!exec.Enabled())
        return std::nullopt;
    Value A = ToDenseTensor(a, line, column);
    if (A.type != DType::kTensor || A.tensor.shape.size() != 2) {
        throw util::Error("qr expects a 2D tensor", line, column);
    }
    int64_t m = A.tensor.shape[0];
    int64_t n = A.tensor.shape[1];

    auto kernel_or = exec.GetKernel({"lattice_qr"});
    if (!kernel_or.ok()) {
        LogGpuError(exec.Type(), kernel_or.status(), "qr");
        if (error)
            *error = kernel_or.status().message;
        return std::nullopt;
    }

    size_t elem_bytes = exec.UseFp64() ? sizeof(double) : sizeof(float);
    size_t a_count = static_cast<size_t>(A.tensor.size);
    size_t q_count = static_cast<size_t>(m * n);
    size_t r_count = static_cast<size_t>(n * n);

    BufferCleanup cleanup(exec);
    auto a_buf_or = exec.AllocateBuffer(a_count * elem_bytes);
    if (!a_buf_or.ok()) {
        LogGpuError(exec.Type(), a_buf_or.status(), "qr");
        if (error)
            *error = a_buf_or.status().message;
        return std::nullopt;
    }
    auto q_buf_or = exec.AllocateBuffer(q_count * elem_bytes);
    if (!q_buf_or.ok()) {
        LogGpuError(exec.Type(), q_buf_or.status(), "qr");
        if (error)
            *error = q_buf_or.status().message;
        return std::nullopt;
    }
    auto r_buf_or = exec.AllocateBuffer(r_count * elem_bytes);
    if (!r_buf_or.ok()) {
        LogGpuError(exec.Type(), r_buf_or.status(), "qr");
        if (error)
            *error = r_buf_or.status().message;
        return std::nullopt;
    }
    auto status_or = exec.AllocateBuffer(sizeof(int));
    if (!status_or.ok()) {
        LogGpuError(exec.Type(), status_or.status(), "qr");
        if (error)
            *error = status_or.status().message;
        return std::nullopt;
    }

    GpuBuffer a_buf = a_buf_or.value();
    GpuBuffer q_buf = q_buf_or.value();
    GpuBuffer r_buf = r_buf_or.value();
    GpuBuffer status_buf = status_or.value();
    cleanup.Add(&a_buf);
    cleanup.Add(&q_buf);
    cleanup.Add(&r_buf);
    cleanup.Add(&status_buf);

    Status status = exec.WriteBufferFromDouble(a_buf, A.tensor.Data(), a_count);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "qr");
        if (error)
            *error = status.message;
        return std::nullopt;
    }
    int zero = 0;
    status = exec.WriteBuffer(status_buf, &zero, sizeof(zero));
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "qr");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    QrParams params;
    params.m = static_cast<uint64_t>(m);
    params.n = static_cast<uint64_t>(n);

    LaunchConfig cfg = MakeSingleLaunch();
    std::vector<GpuArg> args;
    args.push_back(GpuArg::Buffer(a_buf));
    args.push_back(GpuArg::Buffer(q_buf));
    args.push_back(GpuArg::Buffer(r_buf));
    args.push_back(GpuArg::Buffer(status_buf));
    args.push_back(GpuArg::Value(&params, sizeof(params)));

    status = exec.LaunchKernel(kernel_or.value(), cfg, args);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "qr");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    int status_code = 0;
    status = exec.ReadBuffer(status_buf, &status_code, sizeof(status_code));
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "qr");
        if (error)
            *error = status.message;
        return std::nullopt;
    }
    if (status_code != 0) {
        throw util::Error("qr rank deficiency", line, column);
    }

    auto q_or = exec.ReadBufferToDouble(q_buf, q_count);
    if (!q_or.ok()) {
        LogGpuError(exec.Type(), q_or.status(), "qr");
        if (error)
            *error = q_or.status().message;
        return std::nullopt;
    }
    auto r_or = exec.ReadBufferToDouble(r_buf, r_count);
    if (!r_or.ok()) {
        LogGpuError(exec.Type(), r_or.status(), "qr");
        if (error)
            *error = r_or.status().message;
        return std::nullopt;
    }

    auto q_val = BuildDenseTensor({m, n}, A.tensor.elem_type, q_or.value());
    auto r_val = BuildDenseTensor({n, n}, A.tensor.elem_type, r_or.value());
    if (!q_val.has_value() || !r_val.has_value())
        return std::nullopt;
    return Value::Tuple({q_val.value(), r_val.value()});
}

std::optional<Value> TryGpuSvd(const Value& a,
                               int line,
                               int column,
                               std::string* error) {
    auto& exec = GpuExecutor::Instance();
    if (!exec.Enabled())
        return std::nullopt;
    Value A = ToDenseTensor(a, line, column);
    if (A.type != DType::kTensor || A.tensor.shape.size() != 2) {
        throw util::Error("svd expects a 2D tensor", line, column);
    }
    int64_t m = A.tensor.shape[0];
    int64_t n = A.tensor.shape[1];
    if (m != 2 || n != 2) {
        throw util::Error("svd currently supports 2x2 matrices only", line,
                          column);
    }

    auto kernel_or = exec.GetKernel({"lattice_svd"});
    if (!kernel_or.ok()) {
        LogGpuError(exec.Type(), kernel_or.status(), "svd");
        if (error)
            *error = kernel_or.status().message;
        return std::nullopt;
    }

    size_t elem_bytes = exec.UseFp64() ? sizeof(double) : sizeof(float);
    size_t a_count = static_cast<size_t>(A.tensor.size);
    size_t out_count = static_cast<size_t>(m * n);

    BufferCleanup cleanup(exec);
    auto a_buf_or = exec.AllocateBuffer(a_count * elem_bytes);
    if (!a_buf_or.ok()) {
        LogGpuError(exec.Type(), a_buf_or.status(), "svd");
        if (error)
            *error = a_buf_or.status().message;
        return std::nullopt;
    }
    auto u_buf_or = exec.AllocateBuffer(out_count * elem_bytes);
    if (!u_buf_or.ok()) {
        LogGpuError(exec.Type(), u_buf_or.status(), "svd");
        if (error)
            *error = u_buf_or.status().message;
        return std::nullopt;
    }
    auto s_buf_or = exec.AllocateBuffer(out_count * elem_bytes);
    if (!s_buf_or.ok()) {
        LogGpuError(exec.Type(), s_buf_or.status(), "svd");
        if (error)
            *error = s_buf_or.status().message;
        return std::nullopt;
    }
    auto v_buf_or = exec.AllocateBuffer(out_count * elem_bytes);
    if (!v_buf_or.ok()) {
        LogGpuError(exec.Type(), v_buf_or.status(), "svd");
        if (error)
            *error = v_buf_or.status().message;
        return std::nullopt;
    }

    GpuBuffer a_buf = a_buf_or.value();
    GpuBuffer u_buf = u_buf_or.value();
    GpuBuffer s_buf = s_buf_or.value();
    GpuBuffer v_buf = v_buf_or.value();
    cleanup.Add(&a_buf);
    cleanup.Add(&u_buf);
    cleanup.Add(&s_buf);
    cleanup.Add(&v_buf);

    Status status = exec.WriteBufferFromDouble(a_buf, A.tensor.Data(), a_count);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "svd");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    SvdParams params;
    params.m = static_cast<uint64_t>(m);
    params.n = static_cast<uint64_t>(n);

    LaunchConfig cfg = MakeSingleLaunch();
    std::vector<GpuArg> args;
    args.push_back(GpuArg::Buffer(a_buf));
    args.push_back(GpuArg::Buffer(u_buf));
    args.push_back(GpuArg::Buffer(s_buf));
    args.push_back(GpuArg::Buffer(v_buf));
    args.push_back(GpuArg::Value(&params, sizeof(params)));

    status = exec.LaunchKernel(kernel_or.value(), cfg, args);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "svd");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    auto u_or = exec.ReadBufferToDouble(u_buf, out_count);
    if (!u_or.ok()) {
        LogGpuError(exec.Type(), u_or.status(), "svd");
        if (error)
            *error = u_or.status().message;
        return std::nullopt;
    }
    auto s_or = exec.ReadBufferToDouble(s_buf, out_count);
    if (!s_or.ok()) {
        LogGpuError(exec.Type(), s_or.status(), "svd");
        if (error)
            *error = s_or.status().message;
        return std::nullopt;
    }
    auto v_or = exec.ReadBufferToDouble(v_buf, out_count);
    if (!v_or.ok()) {
        LogGpuError(exec.Type(), v_or.status(), "svd");
        if (error)
            *error = v_or.status().message;
        return std::nullopt;
    }

    auto u_val = BuildDenseTensor({m, n}, A.tensor.elem_type, u_or.value());
    auto s_val = BuildDenseTensor({m, n}, A.tensor.elem_type, s_or.value());
    auto v_val = BuildDenseTensor({m, n}, A.tensor.elem_type, v_or.value());
    if (!u_val.has_value() || !s_val.has_value() || !v_val.has_value())
        return std::nullopt;
    return Value::Tuple({u_val.value(), s_val.value(), v_val.value()});
}

