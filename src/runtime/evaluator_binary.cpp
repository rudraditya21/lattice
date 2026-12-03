#include "runtime/ops.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(LATTICE_USE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#elif defined(LATTICE_USE_CBLAS)
#include <cblas.h>
#endif

#include "ops_internal.h"
#include "runtime/decimal.h"
#include "runtime/tensor_gpu.h"
#include "runtime/tensor_utils.h"
#include "util/error.h"

namespace lattice::runtime {
namespace {

bool TryBlasAxpy(const Value& x,
                 const Value& base,
                 DType elem,
                 double alpha,
                 Value* out,
                 std::string* error) {
#if defined(LATTICE_USE_ACCELERATE) || defined(LATTICE_USE_CBLAS)
    if (!out) {
        if (error)
            *error = "blas output pointer is null";
        return false;
    }
    if (x.type != DType::kTensor || base.type != DType::kTensor) {
        if (error)
            *error = "blas axpy expects tensor operands";
        return false;
    }
    if (x.tensor.size != base.tensor.size) {
        if (error)
            *error = "blas axpy size mismatch";
        return false;
    }
    const int64_t count = x.tensor.size;
    if (count <= 0) {
        *out = Value::Tensor(base.tensor.shape, elem, 0.0);
        return true;
    }
    if (count > std::numeric_limits<int>::max()) {
        if (error)
            *error = "blas axpy dims exceed int limits";
        return false;
    }
    *out = Value::Tensor(base.tensor.shape, elem, 0.0);
    std::memcpy(out->tensor.Data(), base.tensor.Data(),
                static_cast<size_t>(count) * sizeof(double));
    const int n = static_cast<int>(count);
    cblas_daxpy(n, alpha, x.tensor.Data(), 1, out->tensor.Data(), 1);
    return true;
#else
    (void)x;
    (void)base;
    (void)elem;
    (void)alpha;
    (void)out;
    if (error)
        *error = "BLAS not available";
    return false;
#endif
}

bool IsUnsignedInt(DType t) {
    return t == DType::kU8 || t == DType::kU16 || t == DType::kU32 ||
           t == DType::kU64;
}

int64_t CheckedAdd(int64_t lhs, int64_t rhs, int line, int column) {
    if ((rhs > 0 && lhs > std::numeric_limits<int64_t>::max() - rhs) ||
        (rhs < 0 && lhs < std::numeric_limits<int64_t>::min() - rhs)) {
        throw util::Error("Integer overflow", line, column);
    }
    return lhs + rhs;
}

int64_t CheckedSubtract(int64_t lhs, int64_t rhs, int line, int column) {
    if ((rhs < 0 && lhs > std::numeric_limits<int64_t>::max() + rhs) ||
        (rhs > 0 && lhs < std::numeric_limits<int64_t>::min() + rhs)) {
        throw util::Error("Integer overflow", line, column);
    }
    return lhs - rhs;
}

int64_t CheckedMultiply(int64_t lhs, int64_t rhs, int line, int column) {
    if (lhs == 0 || rhs == 0) {
        return 0;
    }
    if ((lhs == -1 && rhs == std::numeric_limits<int64_t>::min()) ||
        (rhs == -1 && lhs == std::numeric_limits<int64_t>::min())) {
        throw util::Error("Integer overflow", line, column);
    }
    if (lhs > 0) {
        if ((rhs > 0 && lhs > std::numeric_limits<int64_t>::max() / rhs) ||
            (rhs < 0 && rhs < std::numeric_limits<int64_t>::min() / lhs)) {
            throw util::Error("Integer overflow", line, column);
        }
    } else if ((rhs > 0 && lhs < std::numeric_limits<int64_t>::min() / rhs) ||
               (rhs < 0 && lhs < std::numeric_limits<int64_t>::max() / rhs)) {
        throw util::Error("Integer overflow", line, column);
    }
    return lhs * rhs;
}

Value CheckedSignedResult(DType type,
                          int64_t lhs,
                          int64_t rhs,
                          parser::BinaryOp op,
                          int line,
                          int column) {
    int64_t result;
    switch (op) {
        case parser::BinaryOp::kAdd:
            result = CheckedAdd(lhs, rhs, line, column);
            break;
        case parser::BinaryOp::kSub:
            result = CheckedSubtract(lhs, rhs, line, column);
            break;
        case parser::BinaryOp::kMul:
            result = CheckedMultiply(lhs, rhs, line, column);
            break;
        default:
            throw std::runtime_error("Expected integer arithmetic operator");
    }

    switch (type) {
        case DType::kI8:
            if (result < std::numeric_limits<int8_t>::min() ||
                result > std::numeric_limits<int8_t>::max())
                throw util::Error("Integer overflow", line, column);
            return Value::I8(static_cast<int8_t>(result));
        case DType::kI16:
            if (result < std::numeric_limits<int16_t>::min() ||
                result > std::numeric_limits<int16_t>::max())
                throw util::Error("Integer overflow", line, column);
            return Value::I16(static_cast<int16_t>(result));
        case DType::kI32:
            if (result < std::numeric_limits<int32_t>::min() ||
                result > std::numeric_limits<int32_t>::max())
                throw util::Error("Integer overflow", line, column);
            return Value::I32(static_cast<int32_t>(result));
        default:
            return Value::I64(result);
    }
}

Value EvaluateScalarBinary(const Value& lhs,
                           const Value& rhs,
                           parser::BinaryOp op,
                           int line,
                           int column) {
    auto ensure = [&](Value value) {
        EnsureFiniteOrThrow(value, line, column);
        return value;
    };
    auto is_int = [](DType t) {
        return t == DType::kI8 || t == DType::kI16 || t == DType::kI32 ||
               t == DType::kI64 || t == DType::kU8 || t == DType::kU16 ||
               t == DType::kU32 || t == DType::kU64;
    };
    auto is_float = [](DType t) {
        return t == DType::kF16 || t == DType::kBF16 || t == DType::kF32 ||
               t == DType::kF64;
    };
    auto is_complex = [](DType t) {
        return t == DType::kC64 || t == DType::kC128;
    };

    DType target = PromoteType(lhs.type, rhs.type, line, column);
    Value lcast = CastTo(target, lhs, line, column);
    Value rcast = CastTo(target, rhs, line, column);

    if (target == DType::kDecimal) {
        long double lv = lcast.decimal;
        long double rv = rcast.decimal;
        lv = RoundDecimal(lv);
        rv = RoundDecimal(rv);
        switch (op) {
            case parser::BinaryOp::kAdd:
                return Value::Decimal(RoundDecimal(lv + rv));
            case parser::BinaryOp::kSub:
                return Value::Decimal(RoundDecimal(lv - rv));
            case parser::BinaryOp::kMul:
                return Value::Decimal(RoundDecimal(lv * rv));
            case parser::BinaryOp::kDiv:
                if (rv == 0.0L)
                    throw util::Error("Division by zero", 0, 0);
                return Value::Decimal(RoundDecimal(lv / rv));
            case parser::BinaryOp::kEq:
                return Value::Bool(lv == rv);
            case parser::BinaryOp::kNe:
                return Value::Bool(lv != rv);
            case parser::BinaryOp::kGt:
                return Value::Bool(lv > rv);
            case parser::BinaryOp::kGe:
                return Value::Bool(lv >= rv);
            case parser::BinaryOp::kLt:
                return Value::Bool(lv < rv);
            case parser::BinaryOp::kLe:
                return Value::Bool(lv <= rv);
        }
    }

    if (target == DType::kRational) {
        auto simplify = [](int64_t num, int64_t den) -> Value {
            if (den == 0)
                throw util::Error("Division by zero", 0, 0);
            return Value::RationalValueNormalized(num, den);
        };
        int64_t ln = lcast.rational.num;
        int64_t ld = lcast.rational.den;
        int64_t rn = rcast.rational.num;
        int64_t rd = rcast.rational.den;
        switch (op) {
            case parser::BinaryOp::kAdd:
                return simplify(
                    CheckedAdd(CheckedMultiply(ln, rd, line, column),
                               CheckedMultiply(rn, ld, line, column),
                               line, column),
                    CheckedMultiply(ld, rd, line, column));
            case parser::BinaryOp::kSub:
                return simplify(
                    CheckedSubtract(
                        CheckedMultiply(ln, rd, line, column),
                        CheckedMultiply(rn, ld, line, column),
                        line, column),
                    CheckedMultiply(ld, rd, line, column));
            case parser::BinaryOp::kMul:
                return simplify(CheckedMultiply(ln, rn, line, column),
                                CheckedMultiply(ld, rd, line, column));
            case parser::BinaryOp::kDiv:
                return simplify(CheckedMultiply(ln, rd, line, column),
                                CheckedMultiply(ld, rn, line, column));
            case parser::BinaryOp::kEq:
            case parser::BinaryOp::kNe:
            case parser::BinaryOp::kGt:
            case parser::BinaryOp::kGe:
            case parser::BinaryOp::kLt:
            case parser::BinaryOp::kLe: {
                int64_t left =
                    CheckedMultiply(ln, rd, line, column);
                int64_t right =
                    CheckedMultiply(rn, ld, line, column);
                switch (op) {
                    case parser::BinaryOp::kEq:
                        return Value::Bool(left == right);
                    case parser::BinaryOp::kNe:
                        return Value::Bool(left != right);
                    case parser::BinaryOp::kGt:
                        return Value::Bool(left > right);
                    case parser::BinaryOp::kGe:
                        return Value::Bool(left >= right);
                    case parser::BinaryOp::kLt:
                        return Value::Bool(left < right);
                    case parser::BinaryOp::kLe:
                        return Value::Bool(left <= right);
                    default:
                        break;
                }
                break;
            }
        }
    }

    if (is_complex(target)) {
        std::complex<double> lcv =
            target == DType::kC128
                ? lcast.complex
                : std::complex<double>(
                      static_cast<double>(lcast.complex.real()),
                      static_cast<double>(lcast.complex.imag()));
        std::complex<double> rcv =
            target == DType::kC128
                ? rcast.complex
                : std::complex<double>(
                      static_cast<double>(rcast.complex.real()),
                      static_cast<double>(rcast.complex.imag()));
        switch (op) {
            case parser::BinaryOp::kAdd: {
                auto res = lcv + rcv;
                return ensure(target == DType::kC64
                                  ? Value::Complex64(std::complex<float>(
                                        static_cast<float>(res.real()),
                                        static_cast<float>(res.imag())))
                                  : Value::Complex128(res));
            }
            case parser::BinaryOp::kSub: {
                auto res = lcv - rcv;
                return ensure(target == DType::kC64
                                  ? Value::Complex64(std::complex<float>(
                                        static_cast<float>(res.real()),
                                        static_cast<float>(res.imag())))
                                  : Value::Complex128(res));
            }
            case parser::BinaryOp::kMul: {
                auto res = lcv * rcv;
                return ensure(target == DType::kC64
                                  ? Value::Complex64(std::complex<float>(
                                        static_cast<float>(res.real()),
                                        static_cast<float>(res.imag())))
                                  : Value::Complex128(res));
            }
            case parser::BinaryOp::kDiv: {
                if (rcv.real() == 0.0 && rcv.imag() == 0.0) {
                    throw util::Error("Division by zero", line,
                                      column);
                }
                auto res = lcv / rcv;
                return ensure(target == DType::kC64
                                  ? Value::Complex64(std::complex<float>(
                                        static_cast<float>(res.real()),
                                        static_cast<float>(res.imag())))
                                  : Value::Complex128(res));
            }
            case parser::BinaryOp::kEq:
                return ensure(Value::Bool(lcv == rcv));
            case parser::BinaryOp::kNe:
                return ensure(Value::Bool(lcv != rcv));
            case parser::BinaryOp::kGt:
            case parser::BinaryOp::kGe:
            case parser::BinaryOp::kLt:
            case parser::BinaryOp::kLe:
                throw util::Error("Complex comparison not supported", line,
                                  column);
        }
    }

    if (is_float(target)) {
        double lv = lcast.f64;
        double rv = rcast.f64;
        switch (op) {
            case parser::BinaryOp::kAdd:
                return ensure(Value::F64(lv + rv));
            case parser::BinaryOp::kSub:
                return ensure(Value::F64(lv - rv));
            case parser::BinaryOp::kMul:
                return ensure(Value::F64(lv * rv));
            case parser::BinaryOp::kDiv:
                if (rv == 0.0) {
                    throw util::Error("Division by zero", line,
                                      column);
                }
                return ensure(Value::F64(lv / rv));
            case parser::BinaryOp::kEq:
                return ensure(Value::Bool(lv == rv));
            case parser::BinaryOp::kNe:
                return ensure(Value::Bool(lv != rv));
            case parser::BinaryOp::kGt:
                return ensure(Value::Bool(lv > rv));
            case parser::BinaryOp::kGe:
                return ensure(Value::Bool(lv >= rv));
            case parser::BinaryOp::kLt:
                return ensure(Value::Bool(lv < rv));
            case parser::BinaryOp::kLe:
                return ensure(Value::Bool(lv <= rv));
        }
    }

    if (is_int(target)) {
        const bool is_unsigned = IsUnsignedInt(target);
        if (is_unsigned) {
            uint64_t lv = lcast.u64;
            uint64_t rv = rcast.u64;
            switch (op) {
                case parser::BinaryOp::kAdd:
                    return ensure(
                        target == DType::kU32
                            ? Value::U32(static_cast<uint32_t>(lv + rv))
                            : Value::U64(lv + rv));
                case parser::BinaryOp::kSub:
                    return ensure(
                        target == DType::kU32
                            ? Value::U32(static_cast<uint32_t>(lv - rv))
                            : Value::U64(lv - rv));
                case parser::BinaryOp::kMul:
                    return ensure(
                        target == DType::kU32
                            ? Value::U32(static_cast<uint32_t>(lv * rv))
                            : Value::U64(lv * rv));
                case parser::BinaryOp::kDiv:
                    if (rv == 0) {
                        throw util::Error("Division by zero", line,
                                          column);
                    }
                    return ensure(Value::F64(static_cast<double>(lv) /
                                             static_cast<double>(rv)));
                case parser::BinaryOp::kEq:
                    return ensure(Value::Bool(lv == rv));
                case parser::BinaryOp::kNe:
                    return ensure(Value::Bool(lv != rv));
                case parser::BinaryOp::kGt:
                    return ensure(Value::Bool(lv > rv));
                case parser::BinaryOp::kGe:
                    return ensure(Value::Bool(lv >= rv));
                case parser::BinaryOp::kLt:
                    return ensure(Value::Bool(lv < rv));
                case parser::BinaryOp::kLe:
                    return ensure(Value::Bool(lv <= rv));
            }
        } else {
            int64_t lv = lcast.i64;
            int64_t rv = rcast.i64;
            switch (op) {
                case parser::BinaryOp::kAdd:
                case parser::BinaryOp::kSub:
                case parser::BinaryOp::kMul:
                    return ensure(CheckedSignedResult(target, lv, rv, op,
                                                      line, column));
                case parser::BinaryOp::kDiv:
                    if (rv == 0) {
                        throw util::Error("Division by zero", line,
                                          column);
                    }
                    return ensure(Value::F64(static_cast<double>(lv) /
                                             static_cast<double>(rv)));
                case parser::BinaryOp::kEq:
                    return ensure(Value::Bool(lv == rv));
                case parser::BinaryOp::kNe:
                    return ensure(Value::Bool(lv != rv));
                case parser::BinaryOp::kGt:
                    return ensure(Value::Bool(lv > rv));
                case parser::BinaryOp::kGe:
                    return ensure(Value::Bool(lv >= rv));
                case parser::BinaryOp::kLt:
                    return ensure(Value::Bool(lv < rv));
                case parser::BinaryOp::kLe:
                    return ensure(Value::Bool(lv <= rv));
            }
        }
    }

    // Fallback to double.
    double lv = lhs.f64;
    double rv = rhs.f64;
    switch (op) {
        case parser::BinaryOp::kAdd:
            return ensure(Value::F64(lv + rv));
        case parser::BinaryOp::kSub:
            return ensure(Value::F64(lv - rv));
        case parser::BinaryOp::kMul:
            return ensure(Value::F64(lv * rv));
        case parser::BinaryOp::kDiv:
            if (rv == 0.0) {
                throw util::Error("Division by zero", line, column);
            }
            return ensure(Value::F64(lv / rv));
        case parser::BinaryOp::kEq:
            return ensure(Value::Bool(lv == rv));
        case parser::BinaryOp::kNe:
            return ensure(Value::Bool(lv != rv));
        case parser::BinaryOp::kGt:
            return ensure(Value::Bool(lv > rv));
        case parser::BinaryOp::kGe:
            return ensure(Value::Bool(lv >= rv));
        case parser::BinaryOp::kLt:
            return ensure(Value::Bool(lv < rv));
        case parser::BinaryOp::kLe:
            return ensure(Value::Bool(lv <= rv));
    }
    throw std::runtime_error("Unhandled binary operator");
}

}  // namespace

Value Evaluator::EvaluateBinary(const parser::BinaryExpression& expr) {
    Value lhs = Evaluate(*expr.lhs);
    Value rhs = Evaluate(*expr.rhs);
    auto ensure = [&](Value v) {
        EnsureFiniteOrThrow(v, expr.line, expr.column);
        return v;
    };
    // Hot path for identical common types.
    if (lhs.type == rhs.type) {
        switch (lhs.type) {
            case DType::kI32: {
                int32_t lv = static_cast<int32_t>(lhs.i64);
                int32_t rv = static_cast<int32_t>(rhs.i64);
                switch (expr.op) {
                    case parser::BinaryOp::kAdd:
                    case parser::BinaryOp::kSub:
                    case parser::BinaryOp::kMul:
                        return ensure(CheckedSignedResult(
                            DType::kI32, lv, rv, expr.op, expr.line,
                            expr.column));
                    case parser::BinaryOp::kDiv:
                        if (rv == 0) {
                            throw util::Error("Division by zero", expr.line,
                                              expr.column);
                        }
                        return ensure(Value::F64(static_cast<double>(lv) /
                                                 static_cast<double>(rv)));
                    case parser::BinaryOp::kEq:
                        return ensure(Value::Bool(lv == rv));
                    case parser::BinaryOp::kNe:
                        return ensure(Value::Bool(lv != rv));
                    case parser::BinaryOp::kGt:
                        return ensure(Value::Bool(lv > rv));
                    case parser::BinaryOp::kGe:
                        return ensure(Value::Bool(lv >= rv));
                    case parser::BinaryOp::kLt:
                        return ensure(Value::Bool(lv < rv));
                    case parser::BinaryOp::kLe:
                        return ensure(Value::Bool(lv <= rv));
                }
            } break;
            case DType::kI64: {
                int64_t lv = lhs.i64;
                int64_t rv = rhs.i64;
                switch (expr.op) {
                    case parser::BinaryOp::kAdd:
                    case parser::BinaryOp::kSub:
                    case parser::BinaryOp::kMul:
                        return ensure(CheckedSignedResult(
                            DType::kI64, lv, rv, expr.op, expr.line,
                            expr.column));
                    case parser::BinaryOp::kDiv:
                        if (rv == 0) {
                            throw util::Error("Division by zero", expr.line,
                                              expr.column);
                        }
                        return ensure(Value::F64(static_cast<double>(lv) /
                                                 static_cast<double>(rv)));
                    case parser::BinaryOp::kEq:
                        return ensure(Value::Bool(lv == rv));
                    case parser::BinaryOp::kNe:
                        return ensure(Value::Bool(lv != rv));
                    case parser::BinaryOp::kGt:
                        return ensure(Value::Bool(lv > rv));
                    case parser::BinaryOp::kGe:
                        return ensure(Value::Bool(lv >= rv));
                    case parser::BinaryOp::kLt:
                        return ensure(Value::Bool(lv < rv));
                    case parser::BinaryOp::kLe:
                        return ensure(Value::Bool(lv <= rv));
                }
            } break;
            case DType::kF64: {
                double lv = lhs.f64;
                double rv = rhs.f64;
                switch (expr.op) {
                    case parser::BinaryOp::kAdd:
                        return ensure(Value::F64(lv + rv));
                    case parser::BinaryOp::kSub:
                        return ensure(Value::F64(lv - rv));
                    case parser::BinaryOp::kMul:
                        return ensure(Value::F64(lv * rv));
                    case parser::BinaryOp::kDiv:
                        if (rv == 0.0) {
                            throw util::Error("Division by zero", expr.line,
                                              expr.column);
                        }
                        return ensure(Value::F64(lv / rv));
                    case parser::BinaryOp::kEq:
                        return ensure(Value::Bool(lv == rv));
                    case parser::BinaryOp::kNe:
                        return ensure(Value::Bool(lv != rv));
                    case parser::BinaryOp::kGt:
                        return ensure(Value::Bool(lv > rv));
                    case parser::BinaryOp::kGe:
                        return ensure(Value::Bool(lv >= rv));
                    case parser::BinaryOp::kLt:
                        return ensure(Value::Bool(lv < rv));
                    case parser::BinaryOp::kLe:
                        return ensure(Value::Bool(lv <= rv));
                }
            } break;
            case DType::kC128: {
                const auto& lv = lhs.complex;
                const auto& rv = rhs.complex;
                switch (expr.op) {
                    case parser::BinaryOp::kAdd:
                        return ensure(Value::Complex128(lv + rv));
                    case parser::BinaryOp::kSub:
                        return ensure(Value::Complex128(lv - rv));
                    case parser::BinaryOp::kMul:
                        return ensure(Value::Complex128(lv * rv));
                    case parser::BinaryOp::kDiv:
                        if (rv.real() == 0.0 && rv.imag() == 0.0) {
                            throw util::Error("Division by zero", expr.line,
                                              expr.column);
                        }
                        return ensure(Value::Complex128(lv / rv));
                    case parser::BinaryOp::kEq:
                        return ensure(Value::Bool(lv == rv));
                    case parser::BinaryOp::kNe:
                        return ensure(Value::Bool(lv != rv));
                    case parser::BinaryOp::kGt:
                    case parser::BinaryOp::kGe:
                    case parser::BinaryOp::kLt:
                    case parser::BinaryOp::kLe:
                        throw util::Error("Complex comparison not supported",
                                          expr.line, expr.column);
                }
            } break;
            case DType::kString: {
                switch (expr.op) {
                    case parser::BinaryOp::kEq:
                        return ensure(Value::Bool(lhs.str == rhs.str));
                    case parser::BinaryOp::kNe:
                        return ensure(Value::Bool(lhs.str != rhs.str));
                    default:
                        throw util::Error(
                            "Only equality/inequality supported for strings",
                            expr.line, expr.column);
                }
            } break;
            default:
                break;
        }
    }
    if (lhs.type == DType::kTensor || rhs.type == DType::kTensor) {
        if (expr.op == parser::BinaryOp::kAdd ||
            expr.op == parser::BinaryOp::kSub ||
            expr.op == parser::BinaryOp::kMul ||
            expr.op == parser::BinaryOp::kDiv) {
            std::string gpu_error;
            auto gpu_value = TryGpuElemwise(lhs, rhs, expr.op, expr.line,
                                            expr.column, &gpu_error);
            if (gpu_value.has_value()) {
                Value out = std::move(*gpu_value);
                EnsureFiniteOrThrow(out, expr.line, expr.column);
                return out;
            }
        }
        // Handle ragged special-case.
        if ((lhs.type == DType::kTensor &&
             lhs.tensor.kind == TensorKind::kRagged) ||
            (rhs.type == DType::kTensor &&
             rhs.tensor.kind == TensorKind::kRagged)) {
            if (lhs.type != DType::kTensor || rhs.type != DType::kTensor ||
                lhs.tensor.kind != TensorKind::kRagged ||
                rhs.tensor.kind != TensorKind::kRagged) {
                throw util::Error(
                    "Ragged tensors only support ops with matching ragged "
                    "tensors (use to_dense)",
                    expr.line, expr.column);
            }
            if (lhs.tensor.row_splits != rhs.tensor.row_splits) {
                throw util::Error(
                    "Ragged tensors must share identical row_splits for "
                    "elementwise ops",
                    expr.line, expr.column);
            }
            if (lhs.tensor.ragged_values.size() !=
                rhs.tensor.ragged_values.size()) {
                throw util::Error("Ragged value buffers must match in length",
                                  expr.line, expr.column);
            }
            Value out = Value::TensorRagged(
                lhs.tensor.row_splits, {},
                PromoteType(lhs.tensor.elem_type, rhs.tensor.elem_type,
                            expr.line, expr.column));
            out.tensor.ragged_values.resize(lhs.tensor.ragged_values.size());
            for (size_t i = 0; i < out.tensor.ragged_values.size(); ++i) {
                double lv = lhs.tensor.ragged_values[i];
                double rv = rhs.tensor.ragged_values[i];
                switch (expr.op) {
                    case parser::BinaryOp::kAdd:
                        out.tensor.ragged_values[i] = lv + rv;
                        break;
                    case parser::BinaryOp::kSub:
                        out.tensor.ragged_values[i] = lv - rv;
                        break;
                    case parser::BinaryOp::kMul:
                        out.tensor.ragged_values[i] = lv * rv;
                        break;
                    case parser::BinaryOp::kDiv:
                        if (rv == 0.0)
                            throw util::Error("Division by zero", expr.line,
                                              expr.column);
                        out.tensor.ragged_values[i] = lv / rv;
                        break;
                    default:
                        throw util::Error("Ragged tensors only support +,-,*,/",
                                          expr.line, expr.column);
                }
            }
            return out;
        }
        // Handle sparse: same format only, no broadcasting. Otherwise densify.
        if ((lhs.type == DType::kTensor &&
             lhs.tensor.kind != TensorKind::kDense) ||
            (rhs.type == DType::kTensor &&
             rhs.tensor.kind != TensorKind::kDense)) {
            if (lhs.type == DType::kTensor && rhs.type == DType::kTensor &&
                lhs.tensor.kind == rhs.tensor.kind &&
                (lhs.tensor.kind == TensorKind::kSparseCSR ||
                 lhs.tensor.kind == TensorKind::kSparseCOO)) {
                if (lhs.tensor.shape != rhs.tensor.shape) {
                    throw util::Error(
                        "Sparse tensors must share shape for elementwise ops",
                        expr.line, expr.column);
                }
                Value dense_l = ToDenseTensor(lhs, expr.line, expr.column);
                Value dense_r = ToDenseTensor(rhs, expr.line, expr.column);
                const std::vector<int64_t>& out_shape = lhs.tensor.shape;
                DType elem_target = PromoteType(dense_l.tensor.elem_type,
                                                dense_r.tensor.elem_type,
                                                expr.line, expr.column);
                Value out = Value::Tensor(out_shape, elem_target, 0.0);
                for (int64_t i = 0; i < out.tensor.size; ++i) {
                    double lv = dense_l.tensor.Data()[i];
                    double rv = dense_r.tensor.Data()[i];
                    switch (expr.op) {
                        case parser::BinaryOp::kAdd:
                            out.tensor.Data()[i] = lv + rv;
                            break;
                        case parser::BinaryOp::kSub:
                            out.tensor.Data()[i] = lv - rv;
                            break;
                        case parser::BinaryOp::kMul:
                            out.tensor.Data()[i] = lv * rv;
                            break;
                        case parser::BinaryOp::kDiv:
                            if (rv == 0.0)
                                throw util::Error("Division by zero", expr.line,
                                                  expr.column);
                            out.tensor.Data()[i] = lv / rv;
                            break;
                        default:
                            throw util::Error(
                                "Sparse tensor comparison not supported",
                                expr.line, expr.column);
                    }
                }
                return lhs.tensor.kind == TensorKind::kSparseCSR
                           ? DenseToCSR(out)
                           : DenseToCOO(out);
            }
            // Different sparse formats or sparse with ragged already handled
            // above: error if both are sparse but formats differ; else densify
            // the sparse side when mixed with dense.
            if (lhs.type == DType::kTensor && rhs.type == DType::kTensor &&
                lhs.tensor.kind != rhs.tensor.kind &&
                lhs.tensor.kind != TensorKind::kDense &&
                rhs.tensor.kind != TensorKind::kDense) {
                throw util::Error(
                    "Sparse tensor formats must match; convert first",
                    expr.line, expr.column);
            }
            Value lhs_d = lhs.type == DType::kTensor &&
                                  lhs.tensor.kind != TensorKind::kDense
                              ? ToDenseTensor(lhs, expr.line, expr.column)
                              : lhs;
            Value rhs_d = rhs.type == DType::kTensor &&
                                  rhs.tensor.kind != TensorKind::kDense
                              ? ToDenseTensor(rhs, expr.line, expr.column)
                              : rhs;
            lhs = lhs_d;
            rhs = rhs_d;
        }
        const std::vector<int64_t> lhs_shape = lhs.type == DType::kTensor
                                                   ? lhs.tensor.shape
                                                   : std::vector<int64_t>{};
        const std::vector<int64_t> rhs_shape = rhs.type == DType::kTensor
                                                   ? rhs.tensor.shape
                                                   : std::vector<int64_t>{};
        auto broadcast_shape = BroadcastShape(lhs_shape, rhs_shape);
        if (!broadcast_shape.has_value()) {
            throw util::Error("Tensor shapes are not broadcastable (lhs " +
                                  ShapeToString(lhs_shape) + ", rhs " +
                                  ShapeToString(rhs_shape) + ")",
                              0, 0);
        }
        const std::vector<int64_t>& out_shape = *broadcast_shape;
        DType elem_target;
        if (lhs.type == DType::kTensor && rhs.type == DType::kTensor) {
            elem_target =
                PromoteType(lhs.tensor.elem_type, rhs.tensor.elem_type,
                            expr.line, expr.column);
        } else if (lhs.type == DType::kTensor) {
            elem_target = PromoteType(lhs.tensor.elem_type, rhs.type, expr.line,
                                      expr.column);
        } else {
            elem_target = PromoteType(rhs.tensor.elem_type, lhs.type, expr.line,
                                      expr.column);
        }
        Value out = Value::Tensor(out_shape, elem_target, 0.0);
        if ((expr.op == parser::BinaryOp::kAdd ||
             expr.op == parser::BinaryOp::kSub) &&
            lhs.type == DType::kTensor && rhs.type == DType::kTensor &&
            lhs.tensor.kind == TensorKind::kDense &&
            rhs.tensor.kind == TensorKind::kDense &&
            lhs.tensor.shape == rhs.tensor.shape &&
            IsContiguousStrides(lhs.tensor.shape, lhs.tensor.strides) &&
            IsContiguousStrides(rhs.tensor.shape, rhs.tensor.strides)) {
            std::string blas_error;
            const double alpha = expr.op == parser::BinaryOp::kAdd ? 1.0 : -1.0;
            Value blas_out;
            if (TryBlasAxpy(rhs, lhs, elem_target, alpha, &blas_out,
                            &blas_error)) {
                EnsureFiniteOrThrow(blas_out, expr.line, expr.column);
                return blas_out;
            }
            if (!blas_error.empty() && blas_error != "BLAS not available") {
                throw util::Error(
                    "BLAS elementwise add/sub failed: " + blas_error, expr.line,
                    expr.column);
            }
        }
        std::vector<int64_t> lhs_bstrides =
            lhs.type == DType::kTensor
                ? BroadcastStrides(lhs.tensor.shape, lhs.tensor.strides,
                                   out_shape.size())
                : std::vector<int64_t>(out_shape.size(), 0);
        std::vector<int64_t> rhs_bstrides =
            rhs.type == DType::kTensor
                ? BroadcastStrides(rhs.tensor.shape, rhs.tensor.strides,
                                   out_shape.size())
                : std::vector<int64_t>(out_shape.size(), 0);

        auto lhs_data = [&](int64_t idx) -> double {
            if (lhs.type != DType::kTensor)
                return lhs.f64;
            const int64_t offset =
                OffsetFromFlatIndex(idx, out.tensor.strides, lhs_bstrides);
            return lhs.tensor.Data()[offset];
        };
        auto rhs_data = [&](int64_t idx) -> double {
            if (rhs.type != DType::kTensor)
                return rhs.f64;
            const int64_t offset =
                OffsetFromFlatIndex(idx, out.tensor.strides, rhs_bstrides);
            return rhs.tensor.Data()[offset];
        };

        for (int64_t i = 0; i < out.tensor.size; ++i) {
            double lv = lhs_data(i);
            double rv = rhs_data(i);
            switch (expr.op) {
                case parser::BinaryOp::kAdd:
                    out.tensor.Data()[i] = lv + rv;
                    break;
                case parser::BinaryOp::kSub:
                    out.tensor.Data()[i] = lv - rv;
                    break;
                case parser::BinaryOp::kMul:
                    out.tensor.Data()[i] = lv * rv;
                    break;
                case parser::BinaryOp::kDiv:
                    if (rv == 0.0) {
                        throw util::Error("Division by zero", expr.line,
                                          expr.column);
                    }
                    out.tensor.Data()[i] = lv / rv;
                    break;
                default:
                    throw util::Error("Tensor comparison not supported", 0, 0);
            }
        }
        EnsureFiniteOrThrow(out, expr.line, expr.column);
        return out;
    }
    if (lhs.type == DType::kTuple && rhs.type == DType::kTuple) {
        if (expr.op == parser::BinaryOp::kEq ||
            expr.op == parser::BinaryOp::kNe) {
            bool equal = lhs.tuple.elements.size() == rhs.tuple.elements.size();
            if (equal) {
                for (size_t i = 0; i < lhs.tuple.elements.size(); ++i) {
                    if (lhs.tuple.elements[i].ToString() !=
                        rhs.tuple.elements[i].ToString()) {
                        equal = false;
                        break;
                    }
                }
            }
            return Value::Bool(expr.op == parser::BinaryOp::kEq ? equal
                                                                : !equal);
        }
        throw util::Error("Tuple comparison only supports == and !=", 0, 0);
    }
    if (lhs.type == DType::kRecord && rhs.type == DType::kRecord) {
        if (expr.op == parser::BinaryOp::kEq ||
            expr.op == parser::BinaryOp::kNe) {
            bool equal = lhs.record.fields.size() == rhs.record.fields.size();
            if (equal) {
                for (size_t i = 0; i < lhs.record.fields.size(); ++i) {
                    if (lhs.record.fields[i].first !=
                            rhs.record.fields[i].first ||
                        lhs.record.fields[i].second.ToString() !=
                            rhs.record.fields[i].second.ToString()) {
                        equal = false;
                        break;
                    }
                }
            }
            return Value::Bool(expr.op == parser::BinaryOp::kEq ? equal
                                                                : !equal);
        }
        throw util::Error("Record comparison only supports == and !=", 0, 0);
    }
    return EvaluateScalarBinary(lhs, rhs, expr.op, expr.line, expr.column);
}

}  // namespace lattice::runtime
