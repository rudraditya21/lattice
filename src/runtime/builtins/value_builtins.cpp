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

std::optional<Value> EvaluateValueBuiltin(
    const BuiltinCallContext& context) {
    const std::string& name = context.name;
    const std::vector<Value>& args = context.args;
    const int call_line = context.line;
    const int call_col = context.column;
    auto expect_args = [&context](const std::string& func) {
        context.ExpectArgs(func);
    };
    if (name == "set_decimal_precision") {
        expect_args(name);
        int p = static_cast<int>(args[0].f64);
        SetDecimalPrecision(p);
        return Value::Number(0.0);
    }
    if (name == "get_decimal_precision") {
        expect_args(name);
        return Value::I32(GetDecimalPrecision());
    }
    if (name == "int") {
        expect_args(name);
        return CastTo(DType::kI64, args[0], call_line, call_col);
    }
    if (name == "float") {
        expect_args(name);
        return CastTo(DType::kF64, args[0], call_line, call_col);
    }
    if (name == "decimal") {
        expect_args(name);
        long double v = static_cast<long double>(args[0].f64);
        return Value::Decimal(RoundDecimal(v));
    }
    if (name == "rational") {
        expect_args(name);
        int64_t num = static_cast<int64_t>(args[0].f64);
        int64_t den = static_cast<int64_t>(args[1].f64);
        if (den == 0) {
            throw util::Error("rational denominator cannot be zero", call_line,
                              call_col);
        }
        return Value::RationalValueNormalized(num, den);
    }
    if (name == "complex") {
        expect_args(name);
        double re = args[0].f64;
        double im = args[1].f64;
        return Value::Complex128(std::complex<double>(re, im));
    }
    if (name == "tensor") {
        if (args.size() < 2) {
            throw util::Error("tensor expects at least shape and fill value",
                              call_line, call_col);
        }
        std::vector<int64_t> shape;
        shape.reserve(args.size() - 1);
        for (size_t i = 0; i + 1 < args.size(); ++i) {
            shape.push_back(static_cast<int64_t>(args[i].f64));
        }
        double fill = args.back().f64;
        if (shape.empty()) {
            throw util::Error("tensor shape cannot be empty", call_line,
                              call_col);
        }
        for (int64_t dim : shape) {
            if (dim <= 0) {
                throw util::Error("tensor dimensions must be positive (got " +
                                      std::to_string(dim) + ")",
                                  call_line, call_col);
            }
        }
        DType elem_type = DType::kF64;
        return Value::Tensor(shape, elem_type, fill);
    }
    if (name == "tensor_values") {
        if (args.empty()) {
            throw util::Error("tensor_values expects at least one value",
                              call_line, call_col);
        }
        for (const auto& v : args) {
            if (v.type == DType::kTensor) {
                throw util::Error(
                    "tensor_values does not accept tensor arguments", call_line,
                    call_col);
            }
        }
        // Support nested tuple/list literals to build multi-dimensional
        // tensors.
        struct FlattenState {
            std::vector<int64_t> shape;
            std::vector<Value> leaves;
            DType elem_type;
            bool has_elem = false;
        } st;
        std::function<void(const Value&, size_t)> flatten = [&](const Value& v,
                                                                size_t depth) {
            if (v.type == DType::kTuple) {
                int64_t len = static_cast<int64_t>(v.tuple.elements.size());
                if (depth == st.shape.size()) {
                    st.shape.push_back(len);
                } else if (st.shape[depth] != len) {
                    throw util::Error(
                        "tensor_values nested lists must have consistent "
                        "lengths",
                        call_line, call_col);
                }
                for (const auto& e : v.tuple.elements) {
                    flatten(e, depth + 1);
                }
                return;
            }
            st.leaves.push_back(v);
            if (!st.has_elem) {
                st.elem_type = v.type;
                st.has_elem = true;
            } else {
                st.elem_type =
                    PromoteType(st.elem_type, v.type, call_line, call_col);
            }
        };

        if (args.size() == 1 && args[0].type == DType::kTuple) {
            flatten(args[0], 0);
        } else {
            // Original flat 1-D behavior.
            st.shape.push_back(static_cast<int64_t>(args.size()));
            for (const auto& v : args)
                flatten(v, 1);  // depth offset to keep shape size=1
        }

        if (!st.has_elem || st.leaves.empty()) {
            throw util::Error("tensor_values needs at least one scalar",
                              call_line, call_col);
        }
        int64_t total = 1;
        for (int64_t d : st.shape) {
            if (d <= 0) {
                throw util::Error("tensor dimensions must be positive",
                                  call_line, call_col);
            }
            total *= d;
        }
        if (static_cast<int64_t>(st.leaves.size()) != total) {
            throw util::Error(
                "tensor_values data does not match inferred shape", call_line,
                call_col);
        }
        Value out = Value::Tensor(st.shape, st.elem_type, 0.0);
        for (size_t i = 0; i < st.leaves.size(); ++i) {
            out.tensor.Data()[static_cast<int64_t>(i)] =
                CastTo(st.elem_type, st.leaves[i], call_line, call_col).f64;
        }
        out.tensor.elem_type = st.elem_type;
        return out;
    }
    if (name == "tensor_sparse_csr") {
        if (args.size() != 4) {
            throw util::Error(
                "tensor_sparse_csr expects (shape_tuple, indptr_tuple, "
                "indices_tuple, values_tuple)",
                call_line, call_col);
        }
        auto extract_tuple_i64 = [&](const Value& v, const std::string& what) {
            if (v.type != DType::kTuple) {
                throw util::Error(what + " must be a tuple", call_line,
                                  call_col);
            }
            std::vector<int64_t> out;
            out.reserve(v.tuple.elements.size());
            for (const auto& e : v.tuple.elements) {
                out.push_back(static_cast<int64_t>(e.f64));
            }
            return out;
        };
        auto shape = extract_tuple_i64(args[0], "shape");
        if (shape.size() != 2) {
            throw util::Error("tensor_sparse_csr shape must be length 2",
                              call_line, call_col);
        }
        auto indptr = extract_tuple_i64(args[1], "indptr");
        auto indices = extract_tuple_i64(args[2], "indices");
        if (indptr.size() != static_cast<size_t>(shape[0] + 1)) {
            throw util::Error("indptr length must be rows+1", call_line,
                              call_col);
        }
        auto vals_tuple = args[3];
        if (vals_tuple.type != DType::kTuple) {
            throw util::Error("values must be a tuple", call_line, call_col);
        }
        if (indices.size() != vals_tuple.tuple.elements.size()) {
            throw util::Error("indices and values must have same length",
                              call_line, call_col);
        }
        std::vector<double> vals;
        vals.reserve(vals_tuple.tuple.elements.size());
        DType elem_type = DType::kF64;
        for (const auto& e : vals_tuple.tuple.elements) {
            vals.push_back(e.f64);
            elem_type = PromoteType(elem_type, e.type, call_line, call_col);
        }
        return Value::TensorSparseCSR(std::move(shape), std::move(indptr),
                                      std::move(indices), std::move(vals),
                                      elem_type);
    }
    if (name == "tensor_sparse_coo") {
        if (args.size() != 4) {
            throw util::Error(
                "tensor_sparse_coo expects (shape_tuple, rows_tuple, "
                "cols_tuple, values_tuple)",
                call_line, call_col);
        }
        auto extract_tuple_i64 = [&](const Value& v, const std::string& what) {
            if (v.type != DType::kTuple) {
                throw util::Error(what + " must be a tuple", call_line,
                                  call_col);
            }
            std::vector<int64_t> out;
            out.reserve(v.tuple.elements.size());
            for (const auto& e : v.tuple.elements) {
                out.push_back(static_cast<int64_t>(e.f64));
            }
            return out;
        };
        auto shape = extract_tuple_i64(args[0], "shape");
        if (shape.size() != 2) {
            throw util::Error("tensor_sparse_coo shape must be length 2",
                              call_line, call_col);
        }
        auto rows_v = extract_tuple_i64(args[1], "rows");
        auto cols_v = extract_tuple_i64(args[2], "cols");
        auto vals_tuple = args[3];
        if (vals_tuple.type != DType::kTuple) {
            throw util::Error("values must be a tuple", call_line, call_col);
        }
        if (rows_v.size() != cols_v.size() ||
            rows_v.size() != vals_tuple.tuple.elements.size()) {
            throw util::Error("rows, cols, and values must have same length",
                              call_line, call_col);
        }
        std::vector<double> vals;
        vals.reserve(vals_tuple.tuple.elements.size());
        DType elem_type = DType::kF64;
        for (const auto& e : vals_tuple.tuple.elements) {
            vals.push_back(e.f64);
            elem_type = PromoteType(elem_type, e.type, call_line, call_col);
        }
        return Value::TensorSparseCOO(std::move(shape), std::move(rows_v),
                                      std::move(cols_v), std::move(vals),
                                      elem_type);
    }
    if (name == "tensor_ragged") {
        if (args.size() != 2) {
            throw util::Error(
                "tensor_ragged expects (row_splits_tuple, values_tuple)",
                call_line, call_col);
        }
        auto extract_tuple_i64 = [&](const Value& v, const std::string& what) {
            if (v.type != DType::kTuple) {
                throw util::Error(what + " must be a tuple", call_line,
                                  call_col);
            }
            std::vector<int64_t> out;
            out.reserve(v.tuple.elements.size());
            for (const auto& e : v.tuple.elements) {
                out.push_back(static_cast<int64_t>(e.f64));
            }
            return out;
        };
        auto splits = extract_tuple_i64(args[0], "row_splits");
        if (splits.size() < 2) {
            throw util::Error("row_splits must have at least 2 entries",
                              call_line, call_col);
        }
        for (size_t i = 1; i < splits.size(); ++i) {
            if (splits[i] < splits[i - 1]) {
                throw util::Error("row_splits must be non-decreasing",
                                  call_line, call_col);
            }
        }
        auto vals_tuple = args[1];
        if (vals_tuple.type != DType::kTuple) {
            throw util::Error("values must be a tuple", call_line, call_col);
        }
        std::vector<double> vals;
        vals.reserve(vals_tuple.tuple.elements.size());
        DType elem_type = DType::kF64;
        for (const auto& e : vals_tuple.tuple.elements) {
            vals.push_back(e.f64);
            elem_type = PromoteType(elem_type, e.type, call_line, call_col);
        }
        return Value::TensorRagged(std::move(splits), std::move(vals),
                                   elem_type);
    }
    if (name == "to_dense") {
        expect_args(name);
        const Value& v = args[0];
        if (v.type != DType::kTensor) {
            throw util::Error("to_dense expects a tensor", call_line, call_col);
        }
        if (v.tensor.kind == TensorKind::kDense)
            return v;
        // Only support 2D sparse -> dense; ragged not supported.
        if (v.tensor.kind == TensorKind::kSparseCSR) {
            Value out = Value::Tensor(v.tensor.shape, v.tensor.elem_type, 0.0);
            for (size_t row = 0; row + 1 < v.tensor.indptr.size(); ++row) {
                int64_t start = v.tensor.indptr[row];
                int64_t end = v.tensor.indptr[row + 1];
                const int64_t row_i = static_cast<int64_t>(row);
                for (int64_t idx = start; idx < end; ++idx) {
                    int64_t col = v.tensor.indices[idx];
                    int64_t offset = row_i * v.tensor.shape[1] + col;
                    out.tensor.Data()[offset] = v.tensor.sparse_values[idx];
                }
            }
            return out;
        }
        if (v.tensor.kind == TensorKind::kSparseCOO) {
            Value out = Value::Tensor(v.tensor.shape, v.tensor.elem_type, 0.0);
            for (size_t i = 0; i < v.tensor.rows.size(); ++i) {
                int64_t row = v.tensor.rows[i];
                int64_t col = v.tensor.cols[i];
                int64_t offset = row * v.tensor.shape[1] + col;
                out.tensor.Data()[offset] = v.tensor.sparse_values[i];
            }
            return out;
        }
        throw util::Error("to_dense for ragged tensors is not supported yet",
                          call_line, call_col);
    }
    if (name == "to_sparse_csr") {
        expect_args(name);
        const Value& v = args[0];
        if (!IsDenseTensor(v)) {
            throw util::Error("to_sparse_csr expects a dense tensor", call_line,
                              call_col);
        }
        if (v.tensor.shape.size() != 2) {
            throw util::Error("to_sparse_csr supports only 2D tensors",
                              call_line, call_col);
        }
        int64_t rows = v.tensor.shape[0];
        int64_t cols = v.tensor.shape[1];
        std::vector<int64_t> indptr(rows + 1, 0);
        std::vector<int64_t> indices;
        std::vector<double> vals;
        const double* data = v.tensor.Data();
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                double val = data[r * cols + c];
                if (val != 0.0) {
                    indices.push_back(c);
                    vals.push_back(val);
                }
            }
            indptr[static_cast<size_t>(r + 1)] =
                static_cast<int64_t>(indices.size());
        }
        return Value::TensorSparseCSR({rows, cols}, std::move(indptr),
                                      std::move(indices), std::move(vals),
                                      v.tensor.elem_type);
    }
    if (name == "to_sparse_coo") {
        expect_args(name);
        const Value& v = args[0];
        if (!IsDenseTensor(v)) {
            throw util::Error("to_sparse_coo expects a dense tensor", call_line,
                              call_col);
        }
        if (v.tensor.shape.size() != 2) {
            throw util::Error("to_sparse_coo supports only 2D tensors",
                              call_line, call_col);
        }
        int64_t rows = v.tensor.shape[0];
        int64_t cols = v.tensor.shape[1];
        std::vector<int64_t> r;
        std::vector<int64_t> c;
        std::vector<double> vals;
        const double* data = v.tensor.Data();
        for (int64_t i = 0; i < rows; ++i) {
            for (int64_t j = 0; j < cols; ++j) {
                double val = data[i * cols + j];
                if (val != 0.0) {
                    r.push_back(i);
                    c.push_back(j);
                    vals.push_back(val);
                }
            }
        }
        return Value::TensorSparseCOO({rows, cols}, std::move(r), std::move(c),
                                      std::move(vals), v.tensor.elem_type);
    }
    return std::nullopt;
}

}  // namespace lattice::runtime::builtin_detail
