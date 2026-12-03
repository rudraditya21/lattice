#include "runtime/ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(LATTICE_USE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#elif defined(LATTICE_USE_CBLAS)
#include <cblas.h>
#endif

#include "runtime/decimal.h"
#include "builtin_call.h"
#include "ops_internal.h"
#include "runtime/tensor_gpu.h"
#include "runtime/tensor_utils.h"
#include "util/error.h"

namespace lattice::runtime {
namespace {

bool TryBlasMatmul(const Value& lhs,
                   const Value& rhs,
                   DType elem,
                   int64_t m,
                   int64_t n,
                   int64_t k,
                   Value* out,
                   std::string* error) {
#if defined(LATTICE_USE_ACCELERATE) || defined(LATTICE_USE_CBLAS)
    if (!out) {
        if (error)
            *error = "blas output pointer is null";
        return false;
    }
    if (m <= 0 || n <= 0 || k <= 0) {
        *out = Value::Tensor({m, n}, elem, 0.0);
        return true;
    }
    if (m > std::numeric_limits<int>::max() ||
        n > std::numeric_limits<int>::max() ||
        k > std::numeric_limits<int>::max()) {
        if (error)
            *error = "blas matmul dims exceed int limits";
        return false;
    }
    *out = Value::Tensor({m, n}, elem, 0.0);
    const double* a = lhs.tensor.Data();
    const double* b = rhs.tensor.Data();
    double* c = out->tensor.Data();
    const double alpha = 1.0;
    const double beta = 0.0;
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(m),
                static_cast<int>(n), static_cast<int>(k), alpha, a,
                static_cast<int>(k), b, static_cast<int>(n), beta, c,
                static_cast<int>(n));
    return true;
#else
    (void)lhs;
    (void)rhs;
    (void)elem;
    (void)m;
    (void)n;
    (void)k;
    (void)out;
    if (error)
        *error = "BLAS not available";
    return false;
#endif
}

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

}  // namespace

bool TryBuiltinBlasMatmul(const Value& lhs,
                          const Value& rhs,
                          DType elem,
                          int64_t m,
                          int64_t n,
                          int64_t k,
                          Value* out,
                          std::string* error) {
    return TryBlasMatmul(lhs, rhs, elem, m, n, k, out, error);
}

bool IsComplex(DType t) {
    return t == DType::kC64 || t == DType::kC128;
}
bool IsFloat(DType t) {
    return t == DType::kF16 || t == DType::kBF16 || t == DType::kF32 ||
           t == DType::kF64;
}
bool IsSignedInt(DType t) {
    return t == DType::kI8 || t == DType::kI16 || t == DType::kI32 ||
           t == DType::kI64;
}
bool IsUnsignedInt(DType t) {
    return t == DType::kU8 || t == DType::kU16 || t == DType::kU32 ||
           t == DType::kU64;
}

bool IsDenseTensor(const Value& v) {
    return v.type == DType::kTensor && v.tensor.kind == TensorKind::kDense;
}

bool RequireBool(const Value& v, int line, int column) {
    if (v.type != DType::kBool) {
        throw util::Error("Condition must be bool", line, column);
    }
    return v.boolean;
}

DType PromoteTensorElem(DType a, DType b, int line, int column) {
    return PromoteType(a, b, line, column);
}

// Philox2x32-10 and Threefry2x32 implementations for deterministic RNG.
uint64_t MulHi32(uint32_t a, uint32_t b) {
    uint64_t res = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    return res >> 32;
}

uint64_t Philox2x32(uint64_t counter, uint64_t key) {
    uint32_t c0 = static_cast<uint32_t>(counter);
    uint32_t c1 = static_cast<uint32_t>(counter >> 32);
    uint32_t k0 = static_cast<uint32_t>(key);
    uint32_t k1 = static_cast<uint32_t>(key >> 32);
    constexpr uint32_t kPhiloxW = 0x9E3779B9;
    constexpr uint32_t kPhiloxM0 = 0xD256D193;
    for (int round = 0; round < 10; ++round) {
        uint64_t hi = MulHi32(c0, kPhiloxM0);
        uint64_t lo = static_cast<uint64_t>(c0) * kPhiloxM0;
        uint32_t new_c0 = static_cast<uint32_t>(hi) ^ k0 ^ c1;
        uint32_t new_c1 = static_cast<uint32_t>(lo);
        c0 = new_c0;
        c1 = new_c1;
        k0 += kPhiloxW;
        k1 += kPhiloxW;
    }
    return (static_cast<uint64_t>(c1) << 32) | c0;
}

uint64_t Threefry2x32(uint64_t counter, uint64_t key) {
    uint32_t x0 = static_cast<uint32_t>(counter);
    uint32_t x1 = static_cast<uint32_t>(counter >> 32);
    uint32_t k0 = static_cast<uint32_t>(key);
    uint32_t k1 = static_cast<uint32_t>(key >> 32);
    constexpr uint32_t kConst = 0x1BD11BDA;
    uint32_t k2 = kConst ^ k0 ^ k1;
    auto rotl = [](uint32_t v, uint32_t r) {
        return (v << r) | (v >> (32 - r));
    };
    auto inject_key = [&](int s) {
        switch (s % 3) {
            case 0:
                x0 += k0;
                x1 += k1;
                break;
            case 1:
                x0 += k1;
                x1 += k2;
                break;
            case 2:
                x0 += k2;
                x1 += k0;
                break;
        }
        x1 += static_cast<uint32_t>(s);
    };
    inject_key(0);
    const uint32_t R[8] = {13, 15, 26, 6, 17, 29, 16, 24};
    for (int round = 0; round < 8; ++round) {
        x0 += x1;
        x1 = rotl(x1, R[round]);
        x1 ^= x0;
        if ((round & 1) == 1) {
            inject_key((round + 1) / 2);
        }
    }
    return (static_cast<uint64_t>(x1) << 32) | x0;
}

double Uint64ToUnitDouble(uint64_t v) {
    // Use upper 53 bits for a double in [0,1).
    constexpr double kInv = 1.0 / static_cast<double>(uint64_t{1} << 53);
    return (static_cast<double>(v >> 11)) * kInv;
}

double ScalarF64(const Value& v, int line, int column) {
    if (v.type == DType::kTensor) {
        Value dense = ToDenseTensor(v, line, column);
        if (dense.tensor.size != 1) {
            throw util::Error("Expected scalar tensor", line, column);
        }
        return dense.tensor.Data()[0];
    }
    if (v.type == DType::kTensor) {
        throw util::Error("Expected scalar value", line, column);
    }
    return v.f64;
}

std::vector<double> Tensor1DToVector(const Value& v, int line, int column) {
    if (v.type != DType::kTensor) {
        throw util::Error("Expected a tensor argument", line, column);
    }
    Value dense = ToDenseTensor(v, line, column);
    if (dense.tensor.shape.size() != 1) {
        throw util::Error("Expected a 1D tensor", line, column);
    }
    std::vector<double> out(static_cast<size_t>(dense.tensor.size), 0.0);
    for (int64_t i = 0; i < dense.tensor.size; ++i)
        out[static_cast<size_t>(i)] = dense.tensor.Data()[i];
    return out;
}

void EnsureFiniteOrThrow(const Value& v, int line, int column) {
    auto finite = [](double d) { return std::isfinite(d); };
    switch (v.type) {
        case DType::kF16:
        case DType::kBF16:
        case DType::kF32:
        case DType::kF64:
            if (!finite(v.f64)) {
                throw util::Error("Non-finite result (NaN/inf)", line, column);
            }
            break;
        case DType::kC64:
        case DType::kC128:
            if (!finite(v.complex.real()) || !finite(v.complex.imag())) {
                throw util::Error("Non-finite complex result (NaN/inf)", line,
                                  column);
            }
            break;
        case DType::kTensor: {
            const double* data = v.tensor.Data();
            for (int64_t i = 0; i < v.tensor.size; ++i) {
                if (!finite(data[i])) {
                    throw util::Error(
                        "Tensor contains non-finite value (NaN/inf)", line,
                        column);
                }
            }
            break;
        }
        default:
            break;
    }
}

bool IsBoolTypeName(const std::string& name) {
    return name == "bool";
}

bool IsNumericTypeName(const std::string& name) {
    static const std::unordered_set<std::string> kNumeric = {
        "i8",        "i16",        "i32",     "i64",     "u8",  "u16",
        "u32",       "u64",        "f16",     "f32",     "f64", "bfloat16",
        "complex64", "complex128", "decimal", "rational"};
    return kNumeric.find(name) != kNumeric.end();
}
bool ValueMatchesType(const Value& value, const std::string& type_name) {
    if (type_name.empty()) {
        return true;
    }
    if (IsBoolTypeName(type_name)) {
        return value.type == DType::kBool;
    }
    if (type_name == "string") {
        return value.type == DType::kString;
    }
    if (IsNumericTypeName(type_name)) {
        if (value.type == DType::kBool || value.type == DType::kFunction)
            return false;
        if (value.type_name.empty())
            return true;
        if (IsNumericTypeName(value.type_name))
            return true;
        return value.type_name == type_name;
    }
    if (type_name == "tensor") {
        return value.type == DType::kTensor;
    }
    // For now, unsupported or unknown types fail.
    return false;
}

std::string ValueTypeName(const Value& v) {
    if (!v.type_name.empty())
        return v.type_name;
    return DTypeToString(v.type);
}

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

std::string DeriveTypeName(const Value& v) {
    if (!v.type_name.empty())
        return v.type_name;
    if (v.type == DType::kBool)
        return "bool";
    if (v.type == DType::kI32 || v.type == DType::kI64 ||
        v.type == DType::kU32 || v.type == DType::kU64) {
        return v.type_name;
    }
    if (v.type == DType::kF32 || v.type == DType::kF64) {
        return v.type_name;
    }
    if (v.type == DType::kDecimal || v.type == DType::kRational) {
        return v.type_name;
    }
    {
        double intpart;
        if (std::modf(v.f64, &intpart) == 0.0) {
            // Integral literal: assume i32 if in range.
            if (v.f64 >= -2147483648.0 && v.f64 <= 2147483647.0) {
                return "i32";
            }
            return "i64";
        }
        return "f64";
    }
    return "";
}

Evaluator::Evaluator(std::shared_ptr<Environment> env) : env_(std::move(env)) {}

Value Evaluator::Evaluate(const parser::Expression& expr) {
    if (const auto* num = dynamic_cast<const parser::NumberLiteral*>(&expr)) {
        return EvaluateNumber(*num);
    }
    if (const auto* boolean = dynamic_cast<const parser::BoolLiteral*>(&expr)) {
        return EvaluateBool(*boolean);
    }
    if (const auto* str_lit =
            dynamic_cast<const parser::StringLiteral*>(&expr)) {
        return Value::String(str_lit->value);
    }
    if (const auto* unary =
            dynamic_cast<const parser::UnaryExpression*>(&expr)) {
        return EvaluateUnary(*unary);
    }
    if (const auto* binary =
            dynamic_cast<const parser::BinaryExpression*>(&expr)) {
        return EvaluateBinary(*binary);
    }
    if (const auto* identifier =
            dynamic_cast<const parser::Identifier*>(&expr)) {
        return EvaluateIdentifier(*identifier);
    }
    if (const auto* call = dynamic_cast<const parser::CallExpression*>(&expr)) {
        return EvaluateCall(*call);
    }
    if (const auto* tuple = dynamic_cast<const parser::TupleLiteral*>(&expr)) {
        std::vector<Value> elems;
        elems.reserve(tuple->elements.size());
        for (const auto& e : tuple->elements) {
            elems.push_back(Evaluate(*e));
        }
        return Value::Tuple(std::move(elems));
    }
    if (const auto* record =
            dynamic_cast<const parser::RecordLiteral*>(&expr)) {
        std::vector<std::pair<std::string, Value>> fields;
        fields.reserve(record->fields.size());
        for (const auto& f : record->fields) {
            fields.emplace_back(f.first, Evaluate(*f.second));
        }
        return Value::Record(std::move(fields));
    }
    if (const auto* idx = dynamic_cast<const parser::IndexExpression*>(&expr)) {
        Value object = Evaluate(*idx->object);
        Value index = Evaluate(*idx->index);
        if (object.type == DType::kTuple) {
            int64_t pos = static_cast<int64_t>(index.f64);
            if (pos < 0 ||
                pos >= static_cast<int64_t>(object.tuple.elements.size())) {
                throw util::Error("Tuple index out of range", idx->line,
                                  idx->column);
            }
            return object.tuple.elements[static_cast<size_t>(pos)];
        } else if (object.type == DType::kRecord) {
            if (index.type != DType::kString) {
                throw util::Error("Record index must be a string", idx->line,
                                  idx->column);
            }
            auto it = object.record.index.find(index.str);
            if (it == object.record.index.end()) {
                throw util::Error("Record key not found: " + index.str,
                                  idx->line, idx->column);
            }
            return object.record.fields[it->second].second;
        }
        throw util::Error("Indexing not supported on this type", idx->line,
                          idx->column);
    }
    throw std::runtime_error("Unknown expression type");
}

ExecResult Evaluator::EvaluateStatement(parser::Statement& stmt) {
    if (auto* block = dynamic_cast<parser::BlockStatement*>(&stmt)) {
        return EvaluateBlock(*block);
    }
    if (auto* if_stmt = dynamic_cast<parser::IfStatement*>(&stmt)) {
        return EvaluateIf(*if_stmt);
    }
    if (auto* while_stmt = dynamic_cast<parser::WhileStatement*>(&stmt)) {
        return EvaluateWhile(*while_stmt);
    }
    if (auto* for_stmt = dynamic_cast<parser::ForStatement*>(&stmt)) {
        return EvaluateFor(*for_stmt);
    }
    if (dynamic_cast<parser::BreakStatement*>(&stmt) != nullptr) {
        return ExecResult{std::nullopt, ControlSignal::kBreak};
    }
    if (dynamic_cast<parser::ContinueStatement*>(&stmt) != nullptr) {
        return ExecResult{std::nullopt, ControlSignal::kContinue};
    }
    if (auto* ret = dynamic_cast<parser::ReturnStatement*>(&stmt)) {
        return EvaluateReturn(*ret);
    }
    if (auto* func = dynamic_cast<parser::FunctionStatement*>(&stmt)) {
        return EvaluateFunction(*func);
    }
    if (auto* assign = dynamic_cast<parser::AssignmentStatement*>(&stmt)) {
        return EvaluateAssignment(*assign);
    }
    if (auto* expr_stmt = dynamic_cast<parser::ExpressionStatement*>(&stmt)) {
        return EvaluateExpressionStatement(*expr_stmt);
    }
    throw std::runtime_error("Unknown statement type");
}

Value Evaluator::EvaluateNumber(const parser::NumberLiteral& literal) {
    (void)env_;
    std::string tn;
    if (literal.is_integer_token) {
        return Value::I32(static_cast<int32_t>(literal.value));
    }
    size_t digits = 0;
    for (char c : literal.lexeme) {
        if (std::isdigit(static_cast<unsigned char>(c))) {
            ++digits;
        }
    }
    if (digits <= 7) {
        return Value::F32(static_cast<float>(literal.value));
    }
    return Value::F64(literal.value);
}

Value Evaluator::EvaluateBool(const parser::BoolLiteral& literal) {
    (void)env_;
    return Value::Bool(literal.value);
}

Value Evaluator::EvaluateUnary(const parser::UnaryExpression& expr) {
    Value operand = Evaluate(*expr.operand);
    auto ensure = [&](Value v) {
        EnsureFiniteOrThrow(v, expr.line, expr.column);
        return v;
    };
    switch (expr.op) {
        case parser::UnaryOp::kNegate:
            switch (operand.type) {
                case DType::kBool:
                    return ensure(Value::Bool(!operand.boolean));
                case DType::kI32:
                case DType::kI64:
                    return ensure(Value::I64(-operand.i64));
                case DType::kU32:
                case DType::kU64:
                    return ensure(
                        Value::I64(-static_cast<int64_t>(operand.u64)));
                case DType::kF32:
                    return ensure(Value::F32(-static_cast<float>(operand.f64)));
                case DType::kF64:
                    return ensure(Value::F64(-operand.f64));
                default:
                    throw util::Error("Unary negate not supported for type " +
                                          ValueTypeName(operand),
                                      0, 0);
            }
    }
    throw std::runtime_error("Unhandled unary operator");
}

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
                        return ensure(Value::I32(lv + rv));
                    case parser::BinaryOp::kSub:
                        return ensure(Value::I32(lv - rv));
                    case parser::BinaryOp::kMul:
                        return ensure(Value::I32(lv * rv));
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
                        return ensure(Value::I64(lv + rv));
                    case parser::BinaryOp::kSub:
                        return ensure(Value::I64(lv - rv));
                    case parser::BinaryOp::kMul:
                        return ensure(Value::I64(lv * rv));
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

    DType target = PromoteType(lhs.type, rhs.type, expr.line, expr.column);
    Value lcast = CastTo(target, lhs, expr.line, expr.column);
    Value rcast = CastTo(target, rhs, expr.line, expr.column);

    if (target == DType::kDecimal) {
        long double lv = lcast.decimal;
        long double rv = rcast.decimal;
        lv = RoundDecimal(lv);
        rv = RoundDecimal(rv);
        switch (expr.op) {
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
        switch (expr.op) {
            case parser::BinaryOp::kAdd:
                return simplify(ln * rd + rn * ld, ld * rd);
            case parser::BinaryOp::kSub:
                return simplify(ln * rd - rn * ld, ld * rd);
            case parser::BinaryOp::kMul:
                return simplify(ln * rn, ld * rd);
            case parser::BinaryOp::kDiv:
                return simplify(ln * rd, ld * rn);
            case parser::BinaryOp::kEq:
                return Value::Bool(ln * rd == rn * ld);
            case parser::BinaryOp::kNe:
                return Value::Bool(ln * rd != rn * ld);
            case parser::BinaryOp::kGt:
                return Value::Bool(ln * rd > rn * ld);
            case parser::BinaryOp::kGe:
                return Value::Bool(ln * rd >= rn * ld);
            case parser::BinaryOp::kLt:
                return Value::Bool(ln * rd < rn * ld);
            case parser::BinaryOp::kLe:
                return Value::Bool(ln * rd <= rn * ld);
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
        switch (expr.op) {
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
                    throw util::Error("Division by zero", expr.line,
                                      expr.column);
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
                throw util::Error("Complex comparison not supported", expr.line,
                                  expr.column);
        }
    }

    if (is_float(target)) {
        double lv = lcast.f64;
        double rv = rcast.f64;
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
    }

    if (is_int(target)) {
        const bool is_unsigned = IsUnsignedInt(target);
        if (is_unsigned) {
            uint64_t lv = lcast.u64;
            uint64_t rv = rcast.u64;
            switch (expr.op) {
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
        } else {
            int64_t lv = lcast.i64;
            int64_t rv = rcast.i64;
            switch (expr.op) {
                case parser::BinaryOp::kAdd:
                    switch (target) {
                        case DType::kI8:
                            return ensure(
                                Value::I8(static_cast<int8_t>(lv + rv)));
                        case DType::kI16:
                            return ensure(
                                Value::I16(static_cast<int16_t>(lv + rv)));
                        case DType::kI32:
                            return ensure(
                                Value::I32(static_cast<int32_t>(lv + rv)));
                        default:
                            return ensure(Value::I64(lv + rv));
                    }
                case parser::BinaryOp::kSub:
                    switch (target) {
                        case DType::kI8:
                            return ensure(
                                Value::I8(static_cast<int8_t>(lv - rv)));
                        case DType::kI16:
                            return ensure(
                                Value::I16(static_cast<int16_t>(lv - rv)));
                        case DType::kI32:
                            return ensure(
                                Value::I32(static_cast<int32_t>(lv - rv)));
                        default:
                            return ensure(Value::I64(lv - rv));
                    }
                case parser::BinaryOp::kMul:
                    switch (target) {
                        case DType::kI8:
                            return ensure(
                                Value::I8(static_cast<int8_t>(lv * rv)));
                        case DType::kI16:
                            return ensure(
                                Value::I16(static_cast<int16_t>(lv * rv)));
                        case DType::kI32:
                            return ensure(
                                Value::I32(static_cast<int32_t>(lv * rv)));
                        default:
                            return ensure(Value::I64(lv * rv));
                    }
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
        }
    }

    // Fallback to double.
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
                throw util::Error("Division by zero", expr.line, expr.column);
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

Value Evaluator::EvaluateIdentifier(const parser::Identifier& identifier) {
    if (!env_) {
        throw util::Error("Environment is not configured", identifier.line,
                          identifier.column);
    }
    auto value = env_->Get(identifier.name);
    if (!value.has_value()) {
        throw util::Error("Undefined identifier: " + identifier.name,
                          identifier.line, identifier.column);
    }
    return value.value();
}

Value Evaluator::EvaluateCall(const parser::CallExpression& call) {
    if (!env_) {
        throw util::Error("Environment is not configured", 0, 0);
    }
    // Handle cast before evaluating all args to allow type-name first arg.
    if (call.callee == "cast") {
        if (call.args.size() != 2) {
            throw util::Error(
                "cast expects two arguments: type name and expression",
                call.line, call.column);
        }
        const auto* type_id =
            dynamic_cast<const parser::Identifier*>(call.args[0].get());
        if (type_id == nullptr) {
            throw util::Error(
                "cast first argument must be a type name identifier", call.line,
                call.column);
        }
        auto dt = ParseScalarDTypeName(type_id->name);
        if (!dt.has_value() || dt.value() == DType::kString) {
            throw util::Error("Unknown cast target type: " + type_id->name,
                              call.line, call.column);
        }
        Value v = Evaluate(*call.args[1]);
        return CastTo(dt.value(), v, call.line, call.column);
    }
    std::vector<Value> args;
    args.reserve(call.args.size());
    for (const auto& arg : call.args) {
        args.push_back(Evaluate(*arg));
    }
    const std::string& name = call.callee;
    int call_line = call.line;
    int call_col = call.column;
    builtin_detail::BuiltinCallContext builtin_context{
        name, args, call_line, call_col};
    auto expect_args = [&builtin_context](const std::string& func) {
        builtin_context.ExpectArgs(func);
    };
    auto found = env_->Get(name);
    if (found.has_value() && found->type == DType::kFunction) {
        auto fn = found->function;
        if (fn == nullptr) {
            throw util::Error("Function is null: " + name, call.line,
                              call.column);
        }
        if (fn->body == nullptr) {
            if (name == "print") {
                expect_args(name);
                std::cout << args[0].ToString() << "\n";
                return Value::Number(0.0);
            }
            throw util::Error("Function has no body: " + name, call.line,
                              call.column);
        }
        if (fn->parameters.size() != args.size()) {
            throw util::Error(name + " expects " +
                                  std::to_string(fn->parameters.size()) +
                                  " arguments",
                              call.line, call.column);
        }
        auto fn_env = std::make_shared<Environment>(fn->defining_env);
        for (size_t i = 0; i < args.size(); ++i) {
            if (!fn->parameter_types.empty() &&
                i < fn->parameter_types.size()) {
                const std::string& annot = fn->parameter_types[i];
                if (!annot.empty() && !ValueMatchesType(args[i], annot)) {
                    throw util::Error("Type mismatch for parameter '" +
                                          fn->parameters[i] + "' (expected " +
                                          annot + ", got " +
                                          ValueTypeName(args[i]) + ")",
                                      call.line, call.column);
                }
            }
            fn_env->Define(fn->parameters[i], args[i]);
        }
        Evaluator fn_evaluator(fn_env);
        ExecResult body_result = fn_evaluator.EvaluateStatement(*fn->body);
        if (!fn->return_type.empty()) {
            if (!body_result.value.has_value()) {
                throw util::Error("Missing return value in function " + name,
                                  call.line, call.column);
            }
            if (!ValueMatchesType(body_result.value.value(), fn->return_type)) {
                throw util::Error(
                    "Return type mismatch in function " + name + " (expected " +
                        fn->return_type + ", got " +
                        ValueTypeName(body_result.value.value()) + ")",
                    call.line, call.column);
            }
            body_result.value->type_name = fn->return_type;
        }
        if (body_result.control == ControlSignal::kReturn &&
            body_result.value.has_value()) {
            return body_result.value.value();
        }
        if (body_result.value.has_value()) {
            return body_result.value.value();
        }
        return Value::Number(0.0);
    }
    if (auto value =
            builtin_detail::EvaluateValueBuiltin(builtin_context))
        return *value;
    if (auto value =
            builtin_detail::EvaluateScalarMathBuiltin(builtin_context))
        return *value;
    if (auto value =
            builtin_detail::EvaluateTensorBuiltin(builtin_context))
        return *value;
    if (auto value =
            builtin_detail::EvaluateSpecialFunctionBuiltin(builtin_context))
        return *value;
    if (auto value = builtin_detail::EvaluateRandomAndStatisticsBuiltin(
            builtin_context))
        return *value;
    if (auto value =
            builtin_detail::EvaluateRecordBuiltin(builtin_context))
        return *value;
    if (auto value =
            builtin_detail::EvaluateRoundingBuiltin(builtin_context))
        return *value;
    throw util::Error("Unknown function: " + name, call_line, call_col);
}

ExecResult Evaluator::EvaluateBlock(const parser::BlockStatement& block) {
    if (!env_) {
        throw util::Error("Environment is not configured", 0, 0);
    }
    auto block_env = std::make_shared<Environment>(env_);
    Evaluator block_eval(block_env);
    ExecResult last;
    for (const auto& stmt : block.statements) {
        ExecResult result = block_eval.EvaluateStatement(*stmt);
        if (result.control != ControlSignal::kNone) {
            return result;
        }
        last = result;
    }
    return last;
}

ExecResult Evaluator::EvaluateIf(const parser::IfStatement& stmt) {
    Value condition = Evaluate(*stmt.condition);
    if (RequireBool(condition, stmt.condition->line, stmt.condition->column)) {
        return EvaluateStatement(*stmt.then_branch);
    }
    if (stmt.else_branch) {
        return EvaluateStatement(*stmt.else_branch);
    }
    return ExecResult{};
}

ExecResult Evaluator::EvaluateWhile(const parser::WhileStatement& stmt) {
    ExecResult last;
    while (true) {
        Value condition = Evaluate(*stmt.condition);
        if (!RequireBool(condition, stmt.condition->line,
                         stmt.condition->column)) {
            break;
        }
        ExecResult body = EvaluateStatement(*stmt.body);
        if (body.control == ControlSignal::kBreak) {
            body.control = ControlSignal::kNone;
            return body;
        }
        if (body.control == ControlSignal::kReturn) {
            return body;
        }
        if (body.control == ControlSignal::kContinue) {
            continue;
        }
        last = body;
    }
    return last;
}

ExecResult Evaluator::EvaluateFor(const parser::ForStatement& stmt) {
    if (!env_) {
        throw util::Error("Environment is not configured", 0, 0);
    }
    auto loop_env = std::make_shared<Environment>(env_);
    Evaluator loop_eval(loop_env);
    ExecResult last;
    if (stmt.init) {
        ExecResult init_result = loop_eval.EvaluateStatement(*stmt.init);
        if (init_result.control != ControlSignal::kNone) {
            return init_result;
        }
    }
    while (true) {
        if (stmt.condition) {
            Value cond_val = loop_eval.Evaluate(*stmt.condition);
            if (!RequireBool(cond_val, stmt.condition->line,
                             stmt.condition->column)) {
                break;
            }
        }
        ExecResult body = loop_eval.EvaluateStatement(*stmt.body);
        if (body.control == ControlSignal::kBreak) {
            body.control = ControlSignal::kNone;
            return body;
        }
        if (body.control == ControlSignal::kReturn) {
            return body;
        }
        if (body.control == ControlSignal::kContinue) {
            // fall through to increment
        } else {
            last = body;
        }
        if (stmt.increment) {
            ExecResult inc = loop_eval.EvaluateStatement(*stmt.increment);
            if (inc.control == ControlSignal::kBreak) {
                inc.control = ControlSignal::kNone;
                return inc;
            }
            if (inc.control == ControlSignal::kReturn) {
                return inc;
            }
            if (inc.control == ControlSignal::kContinue) {
                // continue outer loop
            }
            if (inc.value.has_value()) {
                last.value = inc.value;
            }
        }
    }
    return last;
}

ExecResult Evaluator::EvaluateReturn(const parser::ReturnStatement& stmt) {
    if (stmt.expr) {
        Value v = Evaluate(*stmt.expr);
        return ExecResult{v, ControlSignal::kReturn};
    }
    return ExecResult{std::nullopt, ControlSignal::kReturn};
}

ExecResult Evaluator::EvaluateFunction(parser::FunctionStatement& stmt) {
    if (!env_) {
        throw util::Error("Environment is not configured", 0, 0);
    }
    auto fn = std::make_shared<Function>();
    fn->parameters = stmt.parameters;
    fn->parameter_types.reserve(stmt.parameter_types.size());
    for (const auto& ann : stmt.parameter_types) {
        if (ann.type) {
            fn->parameter_types.push_back(ann.type->name);
        } else {
            fn->parameter_types.push_back("");
        }
    }
    if (stmt.return_type.type) {
        fn->return_type = stmt.return_type.type->name;
    }
    fn->body = std::move(stmt.body);
    fn->defining_env = env_;
    env_->Define(stmt.name, Value::Func(fn));
    return ExecResult{};
}

ExecResult Evaluator::EvaluateAssignment(
    const parser::AssignmentStatement& stmt) {
    if (!env_) {
        throw util::Error("Environment is not configured", 0, 0);
    }
    auto bind_value = [&](const std::string& name, const Value& value) {
        if (!env_->Assign(name, value)) {
            env_->Define(name, value);
        }
    };
    if (stmt.tuple_pattern) {
        if (stmt.annotation.type) {
            throw util::Error(
                "Annotations are not supported on destructuring assignments",
                stmt.line, stmt.column);
        }
        Value rhs = Evaluate(*stmt.value);
        if (rhs.type != DType::kTuple) {
            throw util::Error("Destructuring expects a tuple value",
                              stmt.tuple_pattern->line,
                              stmt.tuple_pattern->column);
        }
        if (rhs.tuple.elements.size() != stmt.tuple_pattern->names.size()) {
            throw util::Error("Tuple destructuring arity mismatch",
                              stmt.tuple_pattern->line,
                              stmt.tuple_pattern->column);
        }
        for (size_t i = 0; i < stmt.tuple_pattern->names.size(); ++i) {
            bind_value(stmt.tuple_pattern->names[i], rhs.tuple.elements[i]);
        }
        return ExecResult{rhs, ControlSignal::kNone};
    }
    if (stmt.record_pattern) {
        if (stmt.annotation.type) {
            throw util::Error(
                "Annotations are not supported on destructuring assignments",
                stmt.line, stmt.column);
        }
        Value rhs = Evaluate(*stmt.value);
        if (rhs.type != DType::kRecord) {
            throw util::Error("Destructuring expects a record value",
                              stmt.record_pattern->line,
                              stmt.record_pattern->column);
        }
        if (rhs.record.fields.size() != stmt.record_pattern->fields.size()) {
            throw util::Error("Record destructuring field mismatch",
                              stmt.record_pattern->line,
                              stmt.record_pattern->column);
        }
        for (size_t i = 0; i < stmt.record_pattern->fields.size(); ++i) {
            const auto& key = stmt.record_pattern->fields[i].first;
            if (rhs.record.index.find(key) == rhs.record.index.end()) {
                throw util::Error(
                    "Record key not found in destructuring: " + key,
                    stmt.record_pattern->line, stmt.record_pattern->column);
            }
            size_t idx = rhs.record.index[key];
            bind_value(stmt.record_pattern->fields[i].second,
                       rhs.record.fields[idx].second);
        }
        return ExecResult{rhs, ControlSignal::kNone};
    }
    Value value = Evaluate(*stmt.value);
    if (stmt.annotation.type) {
        if (!ValueMatchesType(value, stmt.annotation.type->name)) {
            throw util::Error("Type mismatch for variable '" + stmt.name + "'",
                              stmt.line, stmt.column);
        }
        value.type_name = stmt.annotation.type->name;
    }
    bind_value(stmt.name, value);
    return ExecResult{value, ControlSignal::kNone};
}

ExecResult Evaluator::EvaluateExpressionStatement(
    const parser::ExpressionStatement& stmt) {
    return ExecResult{Evaluate(*stmt.expr), ControlSignal::kNone};
}


}  // namespace lattice::runtime
