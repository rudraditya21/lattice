std::optional<Value> TryGpuQuantile(const Value& data,
                                    double q,
                                    int line,
                                    int column,
                                    std::string* error) {
    auto& exec = GpuExecutor::Instance();
    if (!exec.Enabled())
        return std::nullopt;
    if (q < 0.0 || q > 1.0) {
        throw util::Error("quantile q must be in [0,1]", line, column);
    }
    if (data.type != DType::kTensor)
        return std::nullopt;
    Value dense = ToDenseTensor(data, line, column);
    if (dense.tensor.shape.size() != 1) {
        throw util::Error("Expected a 1D tensor", line, column);
    }
    int64_t count = dense.tensor.shape[0];
    if (count <= 0) {
        throw util::Error("quantile of empty data", line, column);
    }

    auto kernel_or = exec.GetKernel({"lattice_quantile"});
    if (!kernel_or.ok()) {
        LogGpuError(exec.Type(), kernel_or.status(), "quantile");
        if (error)
            *error = kernel_or.status().message;
        return std::nullopt;
    }

    size_t elem_bytes = exec.UseFp64() ? sizeof(double) : sizeof(float);
    size_t in_count = static_cast<size_t>(count);

    BufferCleanup cleanup(exec);
    auto in_buf_or = exec.AllocateBuffer(in_count * elem_bytes);
    if (!in_buf_or.ok()) {
        LogGpuError(exec.Type(), in_buf_or.status(), "quantile");
        if (error)
            *error = in_buf_or.status().message;
        return std::nullopt;
    }
    auto scratch_or = exec.AllocateBuffer(in_count * elem_bytes);
    if (!scratch_or.ok()) {
        LogGpuError(exec.Type(), scratch_or.status(), "quantile");
        if (error)
            *error = scratch_or.status().message;
        return std::nullopt;
    }
    auto out_buf_or = exec.AllocateBuffer(elem_bytes);
    if (!out_buf_or.ok()) {
        LogGpuError(exec.Type(), out_buf_or.status(), "quantile");
        if (error)
            *error = out_buf_or.status().message;
        return std::nullopt;
    }

    GpuBuffer in_buf = in_buf_or.value();
    GpuBuffer scratch_buf = scratch_or.value();
    GpuBuffer out_buf = out_buf_or.value();
    cleanup.Add(&in_buf);
    cleanup.Add(&scratch_buf);
    cleanup.Add(&out_buf);

    Status status =
        exec.WriteBufferFromDouble(in_buf, dense.tensor.Data(), in_count);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "quantile");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    QuantileParams params;
    params.count = static_cast<uint64_t>(in_count);
    params.q = static_cast<float>(q);
    params.pad = 0;

    LaunchConfig cfg = MakeSingleLaunch();
    std::vector<GpuArg> args;
    args.push_back(GpuArg::Buffer(in_buf));
    args.push_back(GpuArg::Buffer(scratch_buf));
    args.push_back(GpuArg::Buffer(out_buf));
    args.push_back(GpuArg::Value(&params, sizeof(params)));

    status = exec.LaunchKernel(kernel_or.value(), cfg, args);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "quantile");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    auto out_data_or = exec.ReadBufferToDouble(out_buf, 1);
    if (!out_data_or.ok()) {
        LogGpuError(exec.Type(), out_data_or.status(), "quantile");
        if (error)
            *error = out_data_or.status().message;
        return std::nullopt;
    }

    return Value::F64(out_data_or.value()[0]);
}

std::optional<Value> TryGpuCorrelation(const Value& x,
                                       const Value& y,
                                       int line,
                                       int column,
                                       std::string* error) {
    auto& exec = GpuExecutor::Instance();
    if (!exec.Enabled())
        return std::nullopt;
    if (x.type != DType::kTensor || y.type != DType::kTensor) {
        throw util::Error("correlation requires equal non-empty vectors", line,
                          column);
    }
    Value dx = ToDenseTensor(x, line, column);
    Value dy = ToDenseTensor(y, line, column);
    if (dx.tensor.shape.size() != 1 || dy.tensor.shape.size() != 1 ||
        dx.tensor.shape[0] != dy.tensor.shape[0] || dx.tensor.shape[0] == 0) {
        throw util::Error("correlation requires equal non-empty vectors", line,
                          column);
    }
    size_t count = static_cast<size_t>(dx.tensor.shape[0]);

    auto kernel_or = exec.GetKernel({"lattice_correlation"});
    if (!kernel_or.ok()) {
        LogGpuError(exec.Type(), kernel_or.status(), "correlation");
        if (error)
            *error = kernel_or.status().message;
        return std::nullopt;
    }

    size_t elem_bytes = exec.UseFp64() ? sizeof(double) : sizeof(float);

    BufferCleanup cleanup(exec);
    auto x_buf_or = exec.AllocateBuffer(count * elem_bytes);
    if (!x_buf_or.ok()) {
        LogGpuError(exec.Type(), x_buf_or.status(), "correlation");
        if (error)
            *error = x_buf_or.status().message;
        return std::nullopt;
    }
    auto y_buf_or = exec.AllocateBuffer(count * elem_bytes);
    if (!y_buf_or.ok()) {
        LogGpuError(exec.Type(), y_buf_or.status(), "correlation");
        if (error)
            *error = y_buf_or.status().message;
        return std::nullopt;
    }
    auto out_buf_or = exec.AllocateBuffer(elem_bytes);
    if (!out_buf_or.ok()) {
        LogGpuError(exec.Type(), out_buf_or.status(), "correlation");
        if (error)
            *error = out_buf_or.status().message;
        return std::nullopt;
    }
    auto status_or = exec.AllocateBuffer(sizeof(int));
    if (!status_or.ok()) {
        LogGpuError(exec.Type(), status_or.status(), "correlation");
        if (error)
            *error = status_or.status().message;
        return std::nullopt;
    }

    GpuBuffer x_buf = x_buf_or.value();
    GpuBuffer y_buf = y_buf_or.value();
    GpuBuffer out_buf = out_buf_or.value();
    GpuBuffer status_buf = status_or.value();
    cleanup.Add(&x_buf);
    cleanup.Add(&y_buf);
    cleanup.Add(&out_buf);
    cleanup.Add(&status_buf);

    Status status = exec.WriteBufferFromDouble(x_buf, dx.tensor.Data(), count);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "correlation");
        if (error)
            *error = status.message;
        return std::nullopt;
    }
    status = exec.WriteBufferFromDouble(y_buf, dy.tensor.Data(), count);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "correlation");
        if (error)
            *error = status.message;
        return std::nullopt;
    }
    int zero = 0;
    status = exec.WriteBuffer(status_buf, &zero, sizeof(zero));
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "correlation");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    CorrelationParams params;
    params.count = static_cast<uint64_t>(count);

    LaunchConfig cfg = MakeSingleLaunch();
    std::vector<GpuArg> args;
    args.push_back(GpuArg::Buffer(x_buf));
    args.push_back(GpuArg::Buffer(y_buf));
    args.push_back(GpuArg::Buffer(out_buf));
    args.push_back(GpuArg::Buffer(status_buf));
    args.push_back(GpuArg::Value(&params, sizeof(params)));

    status = exec.LaunchKernel(kernel_or.value(), cfg, args);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "correlation");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    int status_code = 0;
    status = exec.ReadBuffer(status_buf, &status_code, sizeof(status_code));
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "correlation");
        if (error)
            *error = status.message;
        return std::nullopt;
    }
    if (status_code != 0) {
        throw util::Error("correlation undefined (zero variance)", line,
                          column);
    }

    auto out_data_or = exec.ReadBufferToDouble(out_buf, 1);
    if (!out_data_or.ok()) {
        LogGpuError(exec.Type(), out_data_or.status(), "correlation");
        if (error)
            *error = out_data_or.status().message;
        return std::nullopt;
    }
    return Value::F64(out_data_or.value()[0]);
}

std::optional<Value> TryGpuRegression(const Value& x,
                                      const Value& y,
                                      int line,
                                      int column,
                                      std::string* error) {
    auto& exec = GpuExecutor::Instance();
    if (!exec.Enabled())
        return std::nullopt;
    if (x.type != DType::kTensor || y.type != DType::kTensor) {
        throw util::Error("regression requires equal non-empty vectors", line,
                          column);
    }
    Value dx = ToDenseTensor(x, line, column);
    Value dy = ToDenseTensor(y, line, column);
    if (dx.tensor.shape.size() != 1 || dy.tensor.shape.size() != 1 ||
        dx.tensor.shape[0] != dy.tensor.shape[0] || dx.tensor.shape[0] == 0) {
        throw util::Error("regression requires equal non-empty vectors", line,
                          column);
    }
    size_t count = static_cast<size_t>(dx.tensor.shape[0]);

    auto kernel_or = exec.GetKernel({"lattice_regression"});
    if (!kernel_or.ok()) {
        LogGpuError(exec.Type(), kernel_or.status(), "regression");
        if (error)
            *error = kernel_or.status().message;
        return std::nullopt;
    }

    size_t elem_bytes = exec.UseFp64() ? sizeof(double) : sizeof(float);

    BufferCleanup cleanup(exec);
    auto x_buf_or = exec.AllocateBuffer(count * elem_bytes);
    if (!x_buf_or.ok()) {
        LogGpuError(exec.Type(), x_buf_or.status(), "regression");
        if (error)
            *error = x_buf_or.status().message;
        return std::nullopt;
    }
    auto y_buf_or = exec.AllocateBuffer(count * elem_bytes);
    if (!y_buf_or.ok()) {
        LogGpuError(exec.Type(), y_buf_or.status(), "regression");
        if (error)
            *error = y_buf_or.status().message;
        return std::nullopt;
    }
    auto out_buf_or = exec.AllocateBuffer(2 * elem_bytes);
    if (!out_buf_or.ok()) {
        LogGpuError(exec.Type(), out_buf_or.status(), "regression");
        if (error)
            *error = out_buf_or.status().message;
        return std::nullopt;
    }
    auto status_or = exec.AllocateBuffer(sizeof(int));
    if (!status_or.ok()) {
        LogGpuError(exec.Type(), status_or.status(), "regression");
        if (error)
            *error = status_or.status().message;
        return std::nullopt;
    }

    GpuBuffer x_buf = x_buf_or.value();
    GpuBuffer y_buf = y_buf_or.value();
    GpuBuffer out_buf = out_buf_or.value();
    GpuBuffer status_buf = status_or.value();
    cleanup.Add(&x_buf);
    cleanup.Add(&y_buf);
    cleanup.Add(&out_buf);
    cleanup.Add(&status_buf);

    Status status = exec.WriteBufferFromDouble(x_buf, dx.tensor.Data(), count);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "regression");
        if (error)
            *error = status.message;
        return std::nullopt;
    }
    status = exec.WriteBufferFromDouble(y_buf, dy.tensor.Data(), count);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "regression");
        if (error)
            *error = status.message;
        return std::nullopt;
    }
    int zero = 0;
    status = exec.WriteBuffer(status_buf, &zero, sizeof(zero));
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "regression");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    RegressionParams params;
    params.count = static_cast<uint64_t>(count);

    LaunchConfig cfg = MakeSingleLaunch();
    std::vector<GpuArg> args;
    args.push_back(GpuArg::Buffer(x_buf));
    args.push_back(GpuArg::Buffer(y_buf));
    args.push_back(GpuArg::Buffer(out_buf));
    args.push_back(GpuArg::Buffer(status_buf));
    args.push_back(GpuArg::Value(&params, sizeof(params)));

    status = exec.LaunchKernel(kernel_or.value(), cfg, args);
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "regression");
        if (error)
            *error = status.message;
        return std::nullopt;
    }

    int status_code = 0;
    status = exec.ReadBuffer(status_buf, &status_code, sizeof(status_code));
    if (!status.ok()) {
        LogGpuError(exec.Type(), status, "regression");
        if (error)
            *error = status.message;
        return std::nullopt;
    }
    if (status_code != 0) {
        throw util::Error("regression undefined (zero variance)", line, column);
    }

    auto out_data_or = exec.ReadBufferToDouble(out_buf, 2);
    if (!out_data_or.ok()) {
        LogGpuError(exec.Type(), out_data_or.status(), "regression");
        if (error)
            *error = out_data_or.status().message;
        return std::nullopt;
    }

    Value slope = Value::F64(out_data_or.value()[0]);
    Value intercept = Value::F64(out_data_or.value()[1]);
    return Value::Tuple({slope, intercept});
}

