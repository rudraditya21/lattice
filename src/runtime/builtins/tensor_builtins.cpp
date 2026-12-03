#include "../builtin_call.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace lattice::runtime::builtin_detail {

std::optional<Value> EvaluateTensorBuiltin(
    const BuiltinCallContext& context) {
    const std::string& name = context.name;
    const std::vector<Value>& args = context.args;
    const int call_line = context.line;
    const int call_col = context.column;
    auto expect_args = [&context](const std::string& func) {
        context.ExpectArgs(func);
    };
    if (name == "sum") {
        expect_args(name);
        const Value& v = args[0];
        if (v.type != DType::kTensor) {
            return Value::F64(v.f64);
        }
        if (v.tensor.kind != TensorKind::kRagged) {
            std::string gpu_error;
            auto gpu_value = TryGpuReduce(v, ReduceKind::kSum, call_line,
                                          call_col, &gpu_error);
            if (gpu_value.has_value())
                return gpu_value.value();
        }
        auto finish_as_elem = [&](double total) {
            return CastTo(v.tensor.elem_type, Value::F64(total), call_line,
                          call_col);
        };
        if (v.tensor.kind == TensorKind::kDense) {
            double total = 0.0;
            for (int64_t i = 0; i < v.tensor.size; ++i) {
                total += v.tensor.Data()[i];
            }
            return finish_as_elem(total);
        }
        if (v.tensor.kind == TensorKind::kSparseCSR ||
            v.tensor.kind == TensorKind::kSparseCOO) {
            double total = 0.0;
            for (double val : v.tensor.sparse_values)
                total += val;
            return finish_as_elem(total);
        }
        if (v.tensor.kind == TensorKind::kRagged) {
            double total = 0.0;
            for (double val : v.tensor.ragged_values)
                total += val;
            return finish_as_elem(total);
        }
        throw util::Error("Unsupported tensor kind for sum", call_line,
                          call_col);
    }
    if (name == "mean") {
        expect_args(name);
        const Value& v = args[0];
        if (v.type != DType::kTensor) {
            return Value::F64(v.f64);
        }
        if (v.tensor.kind != TensorKind::kRagged) {
            std::string gpu_error;
            auto gpu_value = TryGpuReduce(v, ReduceKind::kMean, call_line,
                                          call_col, &gpu_error);
            if (gpu_value.has_value())
                return gpu_value.value();
        }
        auto finish_as_elem = [&](double mean) {
            return CastTo(v.tensor.elem_type, Value::F64(mean), call_line,
                          call_col);
        };
        if (v.tensor.kind == TensorKind::kDense) {
            double total = 0.0;
            for (int64_t i = 0; i < v.tensor.size; ++i) {
                total += v.tensor.Data()[i];
            }
            double mean = total / static_cast<double>(v.tensor.size);
            return finish_as_elem(mean);
        }
        if (v.tensor.kind == TensorKind::kSparseCSR ||
            v.tensor.kind == TensorKind::kSparseCOO) {
            double total = 0.0;
            for (double val : v.tensor.sparse_values)
                total += val;
            double denom =
                static_cast<double>(v.tensor.shape[0] * v.tensor.shape[1]);
            return finish_as_elem(total / denom);
        }
        if (v.tensor.kind == TensorKind::kRagged) {
            double total = 0.0;
            for (double val : v.tensor.ragged_values)
                total += val;
            double denom = static_cast<double>(v.tensor.row_splits.back());
            return finish_as_elem(total / denom);
        }
        throw util::Error("Unsupported tensor kind for mean", call_line,
                          call_col);
    }
    if (name == "var" || name == "std") {
        expect_args(name);
        const Value& v = args[0];
        if (v.type != DType::kTensor) {
            return Value::F64(0.0);
        }
        if (v.tensor.kind != TensorKind::kRagged) {
            std::string gpu_error;
            auto gpu_value = TryGpuReduce(
                v, name == "var" ? ReduceKind::kVar : ReduceKind::kStd,
                call_line, call_col, &gpu_error);
            if (gpu_value.has_value())
                return gpu_value.value();
        }
        auto finish_as_elem = [&](double x) {
            return CastTo(v.tensor.elem_type, Value::F64(x), call_line,
                          call_col);
        };
        auto compute = [&](auto accessor, double count) -> Value {
            double total = 0.0;
            for (double val : accessor())
                total += val;
            double mean = total / count;
            double sum_sq = 0.0;
            for (double val : accessor()) {
                double diff = val - mean;
                sum_sq += diff * diff;
            }
            double variance = sum_sq / count;
            if (name == "var")
                return finish_as_elem(variance);
            return finish_as_elem(std::sqrt(variance));
        };
        if (v.tensor.kind == TensorKind::kDense) {
            return compute(
                [&]() {
                    return std::vector<double>(v.tensor.Data(),
                                               v.tensor.Data() + v.tensor.size);
                },
                static_cast<double>(v.tensor.size));
        }
        if (v.tensor.kind == TensorKind::kSparseCSR ||
            v.tensor.kind == TensorKind::kSparseCOO) {
            // Treat missing entries as zero.
            std::vector<double> dense_vals(
                static_cast<size_t>(v.tensor.shape[0] * v.tensor.shape[1]),
                0.0);
            if (v.tensor.kind == TensorKind::kSparseCSR) {
                for (size_t row = 0; row + 1 < v.tensor.indptr.size(); ++row) {
                    int64_t start = v.tensor.indptr[row];
                    int64_t end = v.tensor.indptr[row + 1];
                    const int64_t row_i = static_cast<int64_t>(row);
                    for (int64_t idx = start; idx < end; ++idx) {
                        int64_t col = v.tensor.indices[idx];
                        dense_vals[static_cast<size_t>(
                            row_i * v.tensor.shape[1] + col)] =
                            v.tensor.sparse_values[idx];
                    }
                }
            } else {
                for (size_t i = 0; i < v.tensor.rows.size(); ++i) {
                    int64_t row = v.tensor.rows[i];
                    int64_t col = v.tensor.cols[i];
                    dense_vals[static_cast<size_t>(row * v.tensor.shape[1] +
                                                   col)] =
                        v.tensor.sparse_values[i];
                }
            }
            double count =
                static_cast<double>(v.tensor.shape[0] * v.tensor.shape[1]);
            return compute([&]() { return dense_vals; }, count);
        }
        if (v.tensor.kind == TensorKind::kRagged) {
            double count = static_cast<double>(v.tensor.row_splits.back());
            return compute([&]() { return v.tensor.ragged_values; }, count);
        }
        throw util::Error("Unsupported tensor kind for variance/std", call_line,
                          call_col);
    }
    if (name == "len") {
        expect_args(name);
        const Value& v = args[0];
        if (v.type == DType::kTensor) {
            return Value::I64(v.tensor.size);
        }
        if (v.type == DType::kTuple) {
            return Value::I64(static_cast<int64_t>(v.tuple.elements.size()));
        }
        if (v.type == DType::kRecord) {
            return Value::I64(static_cast<int64_t>(v.record.fields.size()));
        }
        throw util::Error("len expects tuple, record, or tensor", call_line,
                          call_col);
    }
    if (name == "transpose") {
        expect_args(name);
        const Value& v = args[0];
        if (v.type != DType::kTensor) {
            throw util::Error("transpose expects a tensor", call_line,
                              call_col);
        }
        Value dense = ToDenseTensor(v, call_line, call_col);
        if (dense.tensor.shape.size() != 2) {
            throw util::Error("transpose supports only 2D tensors", call_line,
                              call_col);
        }
        {
            std::string gpu_error;
            auto gpu_value =
                TryGpuTranspose(dense, call_line, call_col, &gpu_error);
            if (gpu_value.has_value())
                return gpu_value.value();
        }
        int64_t rows = dense.tensor.shape[0];
        int64_t cols = dense.tensor.shape[1];
        Value out = Value::Tensor(std::vector<int64_t>{cols, rows},
                                  dense.tensor.elem_type, 0.0);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                out.tensor.Data()[c * rows + r] =
                    dense.tensor.Data()[r * cols + c];
            }
        }
        return out;
    }
    if (name == "matmul") {
        expect_args(name);
        Value lhs = args[0];
        Value rhs = args[1];
        if (lhs.type != DType::kTensor || rhs.type != DType::kTensor) {
            throw util::Error("matmul expects tensor arguments", call_line,
                              call_col);
        }
        lhs = ToDenseTensor(lhs, call_line, call_col);
        rhs = ToDenseTensor(rhs, call_line, call_col);
        if (lhs.tensor.shape.size() != 2 || rhs.tensor.shape.size() != 2) {
            throw util::Error("matmul supports only 2D tensors", call_line,
                              call_col);
        }
        int64_t m = lhs.tensor.shape[0];
        int64_t k = lhs.tensor.shape[1];
        int64_t k2 = rhs.tensor.shape[0];
        int64_t n = rhs.tensor.shape[1];
        if (k != k2) {
            throw util::Error("matmul shape mismatch", call_line, call_col);
        }
        {
            std::string gpu_error;
            auto gpu_value =
                TryGpuMatmul(lhs, rhs, call_line, call_col, &gpu_error);
            if (gpu_value.has_value())
                return gpu_value.value();
            if (!gpu_error.empty()) {
                throw util::Error(
                    "matmul requires BLAS on selected backend: " + gpu_error,
                    call_line, call_col);
            }
        }
        DType elem = PromoteTensorElem(
            lhs.tensor.elem_type, rhs.tensor.elem_type, call_line, call_col);
        {
            Value blas_out;
            std::string blas_error;
            if (TryBuiltinBlasMatmul(lhs, rhs, elem, m, n, k, &blas_out,
                              &blas_error)) {
                return blas_out;
            }
            std::string message = "matmul requires BLAS";
            if (!blas_error.empty()) {
                message += ": " + blas_error;
            }
            throw util::Error(message, call_line, call_col);
        }
    }
    if (name == "conv2d") {
        expect_args(name);
        Value input = ToDenseTensor(args[0], call_line, call_col);
        Value kernel = ToDenseTensor(args[1], call_line, call_col);
        if (input.type != DType::kTensor || kernel.type != DType::kTensor) {
            throw util::Error("conv2d expects tensor arguments", call_line,
                              call_col);
        }
        if (input.tensor.shape.size() != 2 || kernel.tensor.shape.size() != 2) {
            throw util::Error("conv2d supports 2D tensors only", call_line,
                              call_col);
        }
        int64_t h = input.tensor.shape[0];
        int64_t w = input.tensor.shape[1];
        int64_t kh = kernel.tensor.shape[0];
        int64_t kw = kernel.tensor.shape[1];
        if (kh > h || kw > w) {
            throw util::Error("conv2d kernel larger than input", call_line,
                              call_col);
        }
        {
            std::string gpu_error;
            auto gpu_value =
                TryGpuConv2d(input, kernel, call_line, call_col, &gpu_error);
            if (gpu_value.has_value())
                return gpu_value.value();
        }
        int64_t oh = h - kh + 1;
        int64_t ow = w - kw + 1;
        DType elem =
            PromoteTensorElem(input.tensor.elem_type, kernel.tensor.elem_type,
                              call_line, call_col);
        Value out = Value::Tensor({oh, ow}, elem, 0.0);
        for (int64_t i = 0; i < oh; ++i) {
            for (int64_t j = 0; j < ow; ++j) {
                double acc = 0.0;
                for (int64_t ki = 0; ki < kh; ++ki) {
                    for (int64_t kj = 0; kj < kw; ++kj) {
                        acc += input.tensor.Data()[(i + ki) * w + (j + kj)] *
                               kernel.tensor.Data()[ki * kw + kj];
                    }
                }
                out.tensor.Data()[i * ow + j] = acc;
            }
        }
        return out;
    }
    if (name == "max_pool2d") {
        expect_args(name);
        Value input = ToDenseTensor(args[0], call_line, call_col);
        if (input.type != DType::kTensor || input.tensor.shape.size() != 2) {
            throw util::Error("max_pool2d expects a 2D tensor", call_line,
                              call_col);
        }
        int64_t kh = CastTo(DType::kI64, args[1], call_line, call_col).i64;
        int64_t kw = CastTo(DType::kI64, args[2], call_line, call_col).i64;
        if (kh <= 0 || kw <= 0) {
            throw util::Error("max_pool2d kernel sizes must be positive",
                              call_line, call_col);
        }
        int64_t h = input.tensor.shape[0];
        int64_t w = input.tensor.shape[1];
        int64_t oh = h / kh;
        int64_t ow = w / kw;
        {
            std::string gpu_error;
            auto gpu_value =
                TryGpuMaxPool2d(input, kh, kw, call_line, call_col, &gpu_error);
            if (gpu_value.has_value())
                return gpu_value.value();
        }
        Value out = Value::Tensor({oh, ow}, input.tensor.elem_type, 0.0);
        for (int64_t i = 0; i < oh; ++i) {
            for (int64_t j = 0; j < ow; ++j) {
                double m = -std::numeric_limits<double>::infinity();
                for (int64_t ki = 0; ki < kh; ++ki) {
                    for (int64_t kj = 0; kj < kw; ++kj) {
                        m = std::max(
                            m, input.tensor
                                   .Data()[(i * kh + ki) * w + (j * kw + kj)]);
                    }
                }
                out.tensor.Data()[i * ow + j] = m;
            }
        }
        return out;
    }
    if (name == "fft1d") {
        expect_args(name);
        Value input = ToDenseTensor(args[0], call_line, call_col);
        if (input.type != DType::kTensor || input.tensor.shape.size() != 1) {
            throw util::Error("fft1d expects a 1D tensor", call_line, call_col);
        }
        {
            std::string gpu_error;
            auto gpu_value =
                TryGpuFft1d(input, call_line, call_col, &gpu_error);
            if (gpu_value.has_value())
                return gpu_value.value();
        }
        int64_t n = input.tensor.shape[0];
        std::vector<double> real(static_cast<size_t>(n), 0.0);
        std::vector<double> imag(static_cast<size_t>(n), 0.0);
        const double two_pi = 2.0 * M_PI;
        for (int64_t k = 0; k < n; ++k) {
            double sum_r = 0.0;
            double sum_i = 0.0;
            for (int64_t t = 0; t < n; ++t) {
                double angle = -two_pi * static_cast<double>(k * t) /
                               static_cast<double>(n);
                double val = input.tensor.Data()[t];
                sum_r += val * std::cos(angle);
                sum_i += val * std::sin(angle);
            }
            real[static_cast<size_t>(k)] = sum_r;
            imag[static_cast<size_t>(k)] = sum_i;
        }
        Value real_t = Value::Tensor({n}, DType::kF64, 0.0);
        Value imag_t = Value::Tensor({n}, DType::kF64, 0.0);
        for (int64_t i = 0; i < n; ++i) {
            real_t.tensor.Data()[i] = real[static_cast<size_t>(i)];
            imag_t.tensor.Data()[i] = imag[static_cast<size_t>(i)];
        }
        return Value::Tuple({real_t, imag_t});
    }
    if (name == "solve") {
        expect_args(name);
        Value A = ToDenseTensor(args[0], call_line, call_col);
        Value B = ToDenseTensor(args[1], call_line, call_col);
        if (A.type != DType::kTensor || B.type != DType::kTensor) {
            throw util::Error("solve expects tensor arguments", call_line,
                              call_col);
        }
        if (A.tensor.shape.size() != 2) {
            throw util::Error("solve expects a 2D coefficient matrix",
                              call_line, call_col);
        }
        int64_t n = A.tensor.shape[0];
        if (A.tensor.shape[1] != n) {
            throw util::Error("solve requires a square matrix", call_line,
                              call_col);
        }
        if (B.tensor.shape.size() == 1) {
            if (B.tensor.shape[0] != n) {
                throw util::Error("solve rhs length must match matrix rows",
                                  call_line, call_col);
            }
        } else if (B.tensor.shape.size() == 2) {
            if (B.tensor.shape[0] != n) {
                throw util::Error("solve rhs rows must match matrix rows",
                                  call_line, call_col);
            }
        } else {
            throw util::Error("solve rhs must be 1D or 2D tensor", call_line,
                              call_col);
        }
        {
            std::string gpu_error;
            auto gpu_value = TryGpuSolve(A, B, call_line, call_col, &gpu_error);
            if (gpu_value.has_value())
                return gpu_value.value();
        }
        DType elem = PromoteTensorElem(A.tensor.elem_type, B.tensor.elem_type,
                                       call_line, call_col);
        std::vector<std::vector<double>> a(n, std::vector<double>(n));
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < n; ++j) {
                a[static_cast<size_t>(i)][static_cast<size_t>(j)] =
                    CastTo(
                        DType::kF64,
                        Value::F64(A.tensor.Data()[i * A.tensor.shape[1] + j]),
                        call_line, call_col)
                        .f64;
            }
        }
        int64_t rhs_cols = B.tensor.shape.size() == 1 ? 1 : B.tensor.shape[1];
        std::vector<std::vector<double>> b(n,
                                           std::vector<double>(rhs_cols, 0.0));
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < rhs_cols; ++j) {
                int64_t idx =
                    B.tensor.shape.size() == 1 ? i : (i * rhs_cols + j);
                b[static_cast<size_t>(i)][static_cast<size_t>(j)] =
                    CastTo(DType::kF64, Value::F64(B.tensor.Data()[idx]),
                           call_line, call_col)
                        .f64;
            }
        }
        for (int64_t k = 0; k < n; ++k) {
            int64_t pivot = k;
            double maxv =
                std::abs(a[static_cast<size_t>(k)][static_cast<size_t>(k)]);
            for (int64_t i = k + 1; i < n; ++i) {
                double v =
                    std::abs(a[static_cast<size_t>(i)][static_cast<size_t>(k)]);
                if (v > maxv) {
                    maxv = v;
                    pivot = i;
                }
            }
            if (maxv == 0.0) {
                throw util::Error("solve singular matrix", call_line, call_col);
            }
            if (pivot != k) {
                std::swap(a[static_cast<size_t>(pivot)],
                          a[static_cast<size_t>(k)]);
                std::swap(b[static_cast<size_t>(pivot)],
                          b[static_cast<size_t>(k)]);
            }
            double diag = a[static_cast<size_t>(k)][static_cast<size_t>(k)];
            for (int64_t j = k; j < n; ++j) {
                a[static_cast<size_t>(k)][static_cast<size_t>(j)] /= diag;
            }
            for (int64_t j = 0; j < rhs_cols; ++j)
                b[static_cast<size_t>(k)][static_cast<size_t>(j)] /= diag;
            for (int64_t i = 0; i < n; ++i) {
                if (i == k)
                    continue;
                double factor =
                    a[static_cast<size_t>(i)][static_cast<size_t>(k)];
                for (int64_t j = k; j < n; ++j) {
                    a[static_cast<size_t>(i)][static_cast<size_t>(j)] -=
                        factor *
                        a[static_cast<size_t>(k)][static_cast<size_t>(j)];
                }
                for (int64_t j = 0; j < rhs_cols; ++j) {
                    b[static_cast<size_t>(i)][static_cast<size_t>(j)] -=
                        factor *
                        b[static_cast<size_t>(k)][static_cast<size_t>(j)];
                }
            }
        }
        std::vector<double> flat(static_cast<size_t>(n * rhs_cols), 0.0);
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < rhs_cols; ++j) {
                flat[static_cast<size_t>(i * rhs_cols + j)] =
                    b[static_cast<size_t>(i)][static_cast<size_t>(j)];
            }
        }
        Value out = Value::Tensor({n, rhs_cols}, elem, 0.0);
        for (int64_t i = 0; i < n * rhs_cols; ++i)
            out.tensor.Data()[i] = flat[static_cast<size_t>(i)];
        if (rhs_cols == 1) {
            out.tensor.shape = {n};
            out.tensor.strides = {1};
            out.tensor.size = n;
        }
        return out;
    }
    auto make_dense_tensor = [&](const std::vector<double>& data,
                                 const std::vector<int64_t>& shape,
                                 DType elem) {
        Value t = Value::Tensor(shape, elem, 0.0);
        for (size_t i = 0; i < data.size(); ++i)
            t.tensor.Data()[static_cast<int64_t>(i)] = data[i];
        return t;
    };
    if (name == "lu") {
        expect_args(name);
        Value A = ToDenseTensor(args[0], call_line, call_col);
        if (A.type != DType::kTensor || A.tensor.shape.size() != 2 ||
            A.tensor.shape[0] != A.tensor.shape[1]) {
            throw util::Error("lu expects a square 2D tensor", call_line,
                              call_col);
        }
        {
            std::string gpu_error;
            auto gpu_value = TryGpuLu(A, call_line, call_col, &gpu_error);
            if (gpu_value.has_value())
                return gpu_value.value();
        }
        int64_t n = A.tensor.shape[0];
        std::vector<double> L(static_cast<size_t>(n * n), 0.0);
        std::vector<double> U(static_cast<size_t>(n * n), 0.0);
        for (int64_t i = 0; i < n; ++i)
            L[static_cast<size_t>(i * n + i)] = 1.0;
        for (int64_t k = 0; k < n; ++k) {
            for (int64_t j = k; j < n; ++j) {
                double sum = 0.0;
                for (int64_t s = 0; s < k; ++s)
                    sum += L[static_cast<size_t>(k * n + s)] *
                           U[static_cast<size_t>(s * n + j)];
                U[static_cast<size_t>(k * n + j)] =
                    A.tensor.Data()[k * A.tensor.shape[1] + j] - sum;
            }
            if (U[static_cast<size_t>(k * n + k)] == 0.0) {
                throw util::Error("lu singular matrix", call_line, call_col);
            }
            for (int64_t i = k + 1; i < n; ++i) {
                double sum = 0.0;
                for (int64_t s = 0; s < k; ++s)
                    sum += L[static_cast<size_t>(i * n + s)] *
                           U[static_cast<size_t>(s * n + k)];
                L[static_cast<size_t>(i * n + k)] =
                    (A.tensor.Data()[i * A.tensor.shape[1] + k] - sum) /
                    U[static_cast<size_t>(k * n + k)];
            }
        }
        Value l_t = make_dense_tensor(L, {n, n}, A.tensor.elem_type);
        Value u_t = make_dense_tensor(U, {n, n}, A.tensor.elem_type);
        return Value::Tuple({l_t, u_t});
    }
    if (name == "qr") {
        expect_args(name);
        Value A = ToDenseTensor(args[0], call_line, call_col);
        if (A.type != DType::kTensor || A.tensor.shape.size() != 2) {
            throw util::Error("qr expects a 2D tensor", call_line, call_col);
        }
        {
            std::string gpu_error;
            auto gpu_value = TryGpuQr(A, call_line, call_col, &gpu_error);
            if (gpu_value.has_value())
                return gpu_value.value();
        }
        int64_t m = A.tensor.shape[0];
        int64_t n = A.tensor.shape[1];
        std::vector<std::vector<double>> q(m, std::vector<double>(n, 0.0));
        std::vector<std::vector<double>> r(n, std::vector<double>(n, 0.0));
        auto a_val = [&](int64_t i, int64_t j) {
            return A.tensor.Data()[i * n + j];
        };
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t i = 0; i < m; ++i)
                q[static_cast<size_t>(i)][static_cast<size_t>(j)] = a_val(i, j);
            for (int64_t k = 0; k < j; ++k) {
                double dot = 0.0;
                for (int64_t i = 0; i < m; ++i)
                    dot += q[static_cast<size_t>(i)][static_cast<size_t>(j)] *
                           q[static_cast<size_t>(i)][static_cast<size_t>(k)];
                r[static_cast<size_t>(k)][static_cast<size_t>(j)] = dot;
                for (int64_t i = 0; i < m; ++i)
                    q[static_cast<size_t>(i)][static_cast<size_t>(j)] -=
                        dot * q[static_cast<size_t>(i)][static_cast<size_t>(k)];
            }
            double norm = 0.0;
            for (int64_t i = 0; i < m; ++i)
                norm += q[static_cast<size_t>(i)][static_cast<size_t>(j)] *
                        q[static_cast<size_t>(i)][static_cast<size_t>(j)];
            norm = std::sqrt(norm);
            if (norm == 0.0)
                throw util::Error("qr rank deficiency", call_line, call_col);
            r[static_cast<size_t>(j)][static_cast<size_t>(j)] = norm;
            for (int64_t i = 0; i < m; ++i)
                q[static_cast<size_t>(i)][static_cast<size_t>(j)] /= norm;
        }
        std::vector<double> q_flat(static_cast<size_t>(m * n), 0.0);
        std::vector<double> r_flat(static_cast<size_t>(n * n), 0.0);
        for (int64_t i = 0; i < m; ++i)
            for (int64_t j = 0; j < n; ++j)
                q_flat[static_cast<size_t>(i * n + j)] =
                    q[static_cast<size_t>(i)][static_cast<size_t>(j)];
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j < n; ++j)
                r_flat[static_cast<size_t>(i * n + j)] =
                    r[static_cast<size_t>(i)][static_cast<size_t>(j)];
        Value q_t = make_dense_tensor(q_flat, {m, n}, A.tensor.elem_type);
        Value r_t = make_dense_tensor(r_flat, {n, n}, A.tensor.elem_type);
        return Value::Tuple({q_t, r_t});
    }
    if (name == "svd") {
        expect_args(name);
        Value A = ToDenseTensor(args[0], call_line, call_col);
        if (A.type != DType::kTensor || A.tensor.shape.size() != 2) {
            throw util::Error("svd expects a 2D tensor", call_line, call_col);
        }
        int64_t m = A.tensor.shape[0];
        int64_t n = A.tensor.shape[1];
        if (m != 2 || n != 2) {
            throw util::Error("svd currently supports 2x2 matrices only",
                              call_line, call_col);
        }
        {
            std::string gpu_error;
            auto gpu_value = TryGpuSvd(A, call_line, call_col, &gpu_error);
            if (gpu_value.has_value())
                return gpu_value.value();
        }
        double a = A.tensor.Data()[0], b = A.tensor.Data()[1],
               c = A.tensor.Data()[2], d = A.tensor.Data()[3];
        double s1s1 = a * a + c * c;
        double s2s2 = b * b + d * d;
        double off = a * b + c * d;
        double tr = s1s1 + s2s2;
        double det = s1s1 * s2s2 - off * off;
        double tmp = std::sqrt(std::max(0.0, tr * tr * 0.25 - det));
        double s1 = std::sqrt(std::max(0.0, tr * 0.5 + tmp));
        double s2 = std::sqrt(std::max(0.0, tr * 0.5 - tmp));
        std::vector<double> S = {s1, 0.0, 0.0, s2};
        // Compute V from eigenvectors of A^T A
        double ata00 = s1s1, ata01 = off, ata11 = s2s2;
        std::vector<double> v_flat(4, 0.0);
        if (std::abs(ata01) < 1e-12) {
            v_flat = {1, 0, 0, 1};
        } else {
            double t = (ata00 - ata11) / (2 * ata01);
            double sign = t >= 0 ? 1.0 : -1.0;
            double tau = sign / (std::abs(t) + std::sqrt(1 + t * t));
            double cs = 1 / std::sqrt(1 + tau * tau);
            double sn = cs * tau;
            v_flat = {cs, -sn, sn, cs};
        }
        std::vector<double> u_flat(4, 0.0);
        auto mul_AV =
            [&](const std::vector<double>& vec) -> std::vector<double> {
            return {a * vec[0] + b * vec[1], c * vec[0] + d * vec[1]};
        };
        auto norm2 = [](const std::vector<double>& v2) {
            return std::sqrt(v2[0] * v2[0] + v2[1] * v2[1]);
        };
        std::vector<double> v1 = {v_flat[0], v_flat[2]};
        std::vector<double> v2 = {v_flat[1], v_flat[3]};
        std::vector<double> u1 = mul_AV(v1);
        std::vector<double> u2 = mul_AV(v2);
        double n1 = norm2(u1);
        double n2 = norm2(u2);
        if (n1 > 0) {
            u_flat[0] = u1[0] / n1;
            u_flat[2] = u1[1] / n1;
        }
        if (n2 > 0) {
            u_flat[1] = u2[0] / n2;
            u_flat[3] = u2[1] / n2;
        }
        Value u_t = make_dense_tensor(u_flat, {2, 2}, A.tensor.elem_type);
        Value s_t = make_dense_tensor(S, {2, 2}, A.tensor.elem_type);
        Value v_t = make_dense_tensor(v_flat, {2, 2}, A.tensor.elem_type);
        return Value::Tuple({u_t, s_t, v_t});
    }
    return std::nullopt;
}

}  // namespace lattice::runtime::builtin_detail
