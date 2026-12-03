#include "runtime/ops.h"

#include <algorithm>
#include <complex>
#include <cstdint>

#include "ops_internal.h"
#include "util/error.h"

namespace lattice::runtime {
namespace {

int ComplexRank(DType t) {
    if (t == DType::kC128)
        return 2;
    if (t == DType::kC64)
        return 1;
    return 0;
}

int FloatRank(DType t) {
    if (t == DType::kF64)
        return 4;
    if (t == DType::kF32)
        return 3;
    if (t == DType::kBF16)
        return 2;
    if (t == DType::kF16)
        return 1;
    return 0;
}

int SignedRank(DType t) {
    if (t == DType::kI64)
        return 4;
    if (t == DType::kI32)
        return 3;
    if (t == DType::kI16)
        return 2;
    if (t == DType::kI8)
        return 1;
    return 0;
}

int UnsignedRank(DType t) {
    if (t == DType::kU64)
        return 4;
    if (t == DType::kU32)
        return 3;
    if (t == DType::kU16)
        return 2;
    if (t == DType::kU8)
        return 1;
    return 0;
}

DType RankToSigned(int rank) {
    switch (rank) {
        case 1:
            return DType::kI8;
        case 2:
            return DType::kI16;
        case 3:
            return DType::kI32;
        default:
            return DType::kI64;
    }
}

DType RankToUnsigned(int rank) {
    switch (rank) {
        case 1:
            return DType::kU8;
        case 2:
            return DType::kU16;
        case 3:
            return DType::kU32;
        default:
            return DType::kU64;
    }
}

DType RankToFloat(int rank, bool seen_bf16) {
    switch (rank) {
        case 1:
            return DType::kF16;
        case 2:
            return seen_bf16 ? DType::kBF16 : DType::kF16;
        case 3:
            return DType::kF32;
        default:
            return DType::kF64;
    }
}

}  // namespace

DType PromoteType(DType a, DType b, int line, int column) {
    auto is_decimal_or_rational = [](DType t) {
        return t == DType::kDecimal || t == DType::kRational;
    };
    if (a == DType::kString || b == DType::kString) {
        if (a == b)
            return DType::kString;
        throw util::Error("String can only operate with string", line, column);
    }
    if (a == DType::kTensor || b == DType::kTensor) {
        return DType::kTensor;
    }
    if (a == DType::kDecimal && b == DType::kDecimal)
        return DType::kDecimal;
    if (a == DType::kRational && b == DType::kRational)
        return DType::kRational;
    if (is_decimal_or_rational(a) || is_decimal_or_rational(b)) {
        throw util::Error(
            "Decimal/rational cross-type arithmetic not supported in promotion",
            line, column);
    }
    const int complex_rank = std::max(ComplexRank(a), ComplexRank(b));
    const int float_rank = std::max(FloatRank(a), FloatRank(b));
    const bool seen_bf16 = (a == DType::kBF16) || (b == DType::kBF16);
    if (complex_rank > 0 || IsComplex(a) || IsComplex(b)) {
        if (complex_rank == 2 || float_rank >= 4) {
            return DType::kC128;
        }
        if (float_rank >= 3) {
            return DType::kC128;
        }
        if (float_rank >= 1 && complex_rank == 0) {
            // Complex wins; choose width based on float precision.
            return float_rank >= 2 ? DType::kC128 : DType::kC64;
        }
        return complex_rank == 1 ? DType::kC64 : DType::kC128;
    }
    if (float_rank > 0) {
        return RankToFloat(float_rank, seen_bf16);
    }
    const int signed_rank = std::max(SignedRank(a), SignedRank(b));
    const int unsigned_rank = std::max(UnsignedRank(a), UnsignedRank(b));
    if (signed_rank > 0 && unsigned_rank > 0) {
        if (unsigned_rank >= signed_rank) {
            return DType::kI64;
        }
        return RankToSigned(std::max(signed_rank, unsigned_rank));
    }
    if (signed_rank > 0)
        return RankToSigned(signed_rank);
    if (unsigned_rank > 0)
        return RankToUnsigned(unsigned_rank);
    return a;
}

Value CastTo(DType target, const Value& v, int line, int column) {
    auto as_double = [&]() -> double {
        switch (v.type) {
            case DType::kBool:
                return v.boolean ? 1.0 : 0.0;
            case DType::kI8:
            case DType::kI16:
            case DType::kI32:
            case DType::kI64:
                return static_cast<double>(v.i64);
            case DType::kU8:
            case DType::kU16:
            case DType::kU32:
            case DType::kU64:
                return static_cast<double>(v.u64);
            case DType::kF16:
            case DType::kBF16:
            case DType::kF32:
            case DType::kF64:
                return v.f64;
            case DType::kDecimal:
                return static_cast<double>(v.decimal);
            case DType::kRational:
                return static_cast<double>(v.rational.num) /
                       static_cast<double>(v.rational.den);
            default:
                throw util::Error(
                    "Cannot cast complex/decimal/rational/string/function",
                    line, column);
        }
    };
    auto as_signed = [&]() -> int64_t {
        switch (v.type) {
            case DType::kBool:
                return v.boolean ? 1 : 0;
            case DType::kI8:
            case DType::kI16:
            case DType::kI32:
            case DType::kI64:
                return v.i64;
            case DType::kU8:
            case DType::kU16:
            case DType::kU32:
            case DType::kU64:
                return static_cast<int64_t>(v.u64);
            case DType::kF16:
            case DType::kBF16:
            case DType::kF32:
            case DType::kF64:
                return static_cast<int64_t>(v.f64);
            case DType::kDecimal:
                return static_cast<int64_t>(v.decimal);
            case DType::kRational:
                return static_cast<int64_t>(v.rational.num / v.rational.den);
            default:
                throw util::Error(
                    "Cannot cast complex/decimal/rational/function", line,
                    column);
        }
    };
    auto as_unsigned = [&]() -> uint64_t {
        switch (v.type) {
            case DType::kBool:
                return v.boolean ? 1 : 0;
            case DType::kI8:
            case DType::kI16:
            case DType::kI32:
            case DType::kI64:
                return static_cast<uint64_t>(v.i64);
            case DType::kU8:
            case DType::kU16:
            case DType::kU32:
            case DType::kU64:
                return v.u64;
            case DType::kF16:
            case DType::kBF16:
            case DType::kF32:
            case DType::kF64:
                return static_cast<uint64_t>(v.f64);
            case DType::kDecimal:
                return static_cast<uint64_t>(v.decimal);
            case DType::kRational:
                return static_cast<uint64_t>(v.rational.num / v.rational.den);
            default:
                throw util::Error(
                    "Cannot cast complex/decimal/rational/function", line,
                    column);
        }
    };
    switch (target) {
        case DType::kBool:
            return Value::Bool(as_double() != 0.0);
        case DType::kI8:
            return Value::I8(static_cast<int8_t>(as_signed()));
        case DType::kI16:
            return Value::I16(static_cast<int16_t>(as_signed()));
        case DType::kI32:
            return Value::I32(static_cast<int32_t>(as_signed()));
        case DType::kI64:
            return Value::I64(as_signed());
        case DType::kU8:
            return Value::U8(static_cast<uint8_t>(as_unsigned()));
        case DType::kU16:
            return Value::U16(static_cast<uint16_t>(as_unsigned()));
        case DType::kU32:
            return Value::U32(static_cast<uint32_t>(as_unsigned()));
        case DType::kU64:
            return Value::U64(as_unsigned());
        case DType::kF16:
            return Value::F16(static_cast<float>(as_double()));
        case DType::kBF16:
            return Value::BF16(static_cast<float>(as_double()));
        case DType::kF32:
            return Value::F32(static_cast<float>(as_double()));
        case DType::kF64:
            return Value::F64(as_double());
        case DType::kC64:
            if (v.type == DType::kC64) {
                return v;
            }
            if (v.type == DType::kC128) {
                return Value::Complex64(
                    std::complex<float>(static_cast<float>(v.complex.real()),
                                        static_cast<float>(v.complex.imag())));
            }
            return Value::Complex64(
                std::complex<float>(static_cast<float>(as_double()), 0.0f));
        case DType::kC128:
            if (v.type == DType::kC128) {
                return v;
            }
            if (v.type == DType::kC64) {
                return Value::Complex128(
                    std::complex<double>(v.complex.real(), v.complex.imag()));
            }
            return Value::Complex128(std::complex<double>(as_double(), 0.0));
        case DType::kDecimal:
            return Value::Decimal(static_cast<long double>(as_double()));
        case DType::kString:
            if (v.type == DType::kString)
                return v;
            throw util::Error("Cannot cast to string", line, column);
        case DType::kRational: {
            if (v.type == DType::kRational) {
                return v;
            }
            int64_t num = static_cast<int64_t>(as_signed());
            return Value::RationalValueNormalized(num, 1);
        }
        default:
            throw util::Error("Unsupported cast target", line, column);
    }
}

}  // namespace lattice::runtime
