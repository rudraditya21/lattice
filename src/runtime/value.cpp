#include "runtime/value.h"

#include <functional>
#include <iomanip>
#include <sstream>
#include <utility>

#include "runtime/decimal.h"
#include "runtime/tensor_utils.h"

namespace lattice::runtime {

std::string DTypeToString(DType type) {
    switch (type) {
        case DType::kBool:
            return "bool";
        case DType::kI8:
            return "i8";
        case DType::kI16:
            return "i16";
        case DType::kI32:
            return "i32";
        case DType::kI64:
            return "i64";
        case DType::kU8:
            return "u8";
        case DType::kU16:
            return "u16";
        case DType::kU32:
            return "u32";
        case DType::kU64:
            return "u64";
        case DType::kF16:
            return "f16";
        case DType::kBF16:
            return "bfloat16";
        case DType::kF32:
            return "f32";
        case DType::kF64:
            return "f64";
        case DType::kC64:
            return "complex64";
        case DType::kC128:
            return "complex128";
        case DType::kString:
            return "string";
        case DType::kDecimal:
            return "decimal";
        case DType::kRational:
            return "rational";
        case DType::kFunction:
            return "function";
        case DType::kTensor:
            return "tensor";
        case DType::kTuple:
            return "tuple";
        case DType::kRecord:
            return "record";
    }
    return "";
}

std::optional<DType> ParseScalarDTypeName(const std::string& name) {
    static constexpr std::pair<const char*, DType> kScalarTypes[] = {
        {"bool", DType::kBool},
        {"i8", DType::kI8},
        {"i16", DType::kI16},
        {"i32", DType::kI32},
        {"i64", DType::kI64},
        {"u8", DType::kU8},
        {"u16", DType::kU16},
        {"u32", DType::kU32},
        {"u64", DType::kU64},
        {"f16", DType::kF16},
        {"bfloat16", DType::kBF16},
        {"f32", DType::kF32},
        {"f64", DType::kF64},
        {"complex64", DType::kC64},
        {"complex128", DType::kC128},
        {"string", DType::kString},
        {"decimal", DType::kDecimal},
        {"rational", DType::kRational},
    };
    for (const auto& [type_name, type] : kScalarTypes) {
        if (name == type_name)
            return type;
    }
    return std::nullopt;
}

std::string Value::ToString() const {
    switch (type) {
        case DType::kBool:
            return boolean ? "true" : "false";
        case DType::kI8:
        case DType::kI16:
        case DType::kI32:
        case DType::kI64:
            return std::to_string(i64);
        case DType::kU8:
        case DType::kU16:
        case DType::kU32:
        case DType::kU64:
            return std::to_string(u64);
        case DType::kF16:
        case DType::kBF16:
        case DType::kF32:
        case DType::kF64: {
            std::ostringstream oss;
            int precision = 6;
            if (type == DType::kF32)
                precision = 7;
            if (type == DType::kF64)
                precision = 15;
            oss << std::setprecision(precision) << f64;
            return oss.str();
        }
        case DType::kString:
            return "\"" + str + "\"";
        case DType::kC64:
        case DType::kC128: {
            std::ostringstream oss;
            oss << std::setprecision(10) << complex.real() << "+"
                << complex.imag() << "i";
            return oss.str();
        }
        case DType::kDecimal: {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(GetDecimalPrecision())
                << static_cast<double>(RoundDecimal(decimal));
            return oss.str();
        }
        case DType::kRational: {
            std::ostringstream oss;
            oss << rational.num << "/" << rational.den;
            return oss.str();
        }
        case DType::kTensor: {
            std::ostringstream oss;
            std::string kind = "dense";
            switch (tensor.kind) {
                case TensorKind::kDense:
                    kind = "dense";
                    break;
                case TensorKind::kSparseCSR:
                    kind = "sparse_csr";
                    break;
                case TensorKind::kSparseCOO:
                    kind = "sparse_coo";
                    break;
                case TensorKind::kRagged:
                    kind = "ragged";
                    break;
            }
            oss << "tensor[" << kind << "]" << ShapeToString(tensor.shape)
                << "<" << DTypeToString(tensor.elem_type) << ">";
            auto render_dense = [&](const Value& dense) -> std::string {
                std::ostringstream out;
                std::function<void(size_t, int64_t)> rec = [&](size_t dim,
                                                               int64_t offset) {
                    if (dim + 1 == dense.tensor.shape.size()) {
                        out << "[";
                        for (int64_t i = 0; i < dense.tensor.shape[dim]; ++i) {
                            if (i > 0)
                                out << ", ";
                            out << dense.tensor
                                       .Data()[offset +
                                               i * dense.tensor.strides[dim]];
                        }
                        out << "]";
                        return;
                    }
                    out << "[";
                    for (int64_t i = 0; i < dense.tensor.shape[dim]; ++i) {
                        if (i > 0)
                            out << ", ";
                        rec(dim + 1, offset + i * dense.tensor.strides[dim]);
                    }
                    out << "]";
                };
                if (!dense.tensor.shape.empty())
                    rec(0, 0);
                return out.str();
            };
            constexpr int64_t kMaxElemsToPrint = 64;
            if (tensor.kind == TensorKind::kDense &&
                tensor.size <= kMaxElemsToPrint) {
                oss << " " << render_dense(*this);
                return oss.str();
            }
            if (tensor.kind == TensorKind::kSparseCSR ||
                tensor.kind == TensorKind::kSparseCOO) {
                oss << " nnz=" << tensor.sparse_values.size();
                if (tensor.sparse_values.size() <=
                    static_cast<size_t>(kMaxElemsToPrint)) {
                    oss << " values=[";
                    if (tensor.kind == TensorKind::kSparseCSR) {
                        for (size_t i = 0; i < tensor.sparse_values.size();
                             ++i) {
                            if (i > 0)
                                oss << ", ";
                            oss << "(" << tensor.indices[i] << ":"
                                << tensor.sparse_values[i] << ")";
                        }
                    } else {
                        for (size_t i = 0; i < tensor.sparse_values.size();
                             ++i) {
                            if (i > 0)
                                oss << ", ";
                            oss << "(" << tensor.rows[i] << ","
                                << tensor.cols[i] << ":"
                                << tensor.sparse_values[i] << ")";
                        }
                    }
                    oss << "]";
                }
                return oss.str();
            }
            if (tensor.kind == TensorKind::kRagged) {
                oss << " rows="
                    << (tensor.row_splits.empty()
                            ? 0
                            : tensor.row_splits.size() - 1);
                if (tensor.ragged_values.size() <=
                    static_cast<size_t>(kMaxElemsToPrint)) {
                    oss << " values=[";
                    for (size_t i = 0; i < tensor.ragged_values.size(); ++i) {
                        if (i > 0)
                            oss << ", ";
                        oss << tensor.ragged_values[i];
                    }
                    oss << "] splits=[";
                    for (size_t i = 0; i < tensor.row_splits.size(); ++i) {
                        if (i > 0)
                            oss << ", ";
                        oss << tensor.row_splits[i];
                    }
                    oss << "]";
                }
                return oss.str();
            }
            return oss.str();
        }
        case DType::kTuple: {
            std::ostringstream oss;
            oss << "(";
            for (size_t i = 0; i < tuple.elements.size(); ++i) {
                if (i > 0)
                    oss << ", ";
                oss << tuple.elements[i].ToString();
            }
            if (tuple.elements.size() == 1)
                oss << ",";  // singleton tuple syntax
            oss << ")";
            return oss.str();
        }
        case DType::kRecord: {
            std::ostringstream oss;
            oss << "{";
            for (size_t i = 0; i < record.fields.size(); ++i) {
                if (i > 0)
                    oss << ", ";
                oss << record.fields[i].first << ": "
                    << record.fields[i].second.ToString();
            }
            oss << "}";
            return oss.str();
        }
        case DType::kFunction:
            return "<function>";
    }
    return "<unknown>";
}

}  // namespace lattice::runtime
