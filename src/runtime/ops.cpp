#include "runtime/ops.h"

#include <algorithm>
#include <cmath>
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

#include "runtime/decimal.h"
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
    auto dtype = ParseScalarDTypeName(name);
    return dtype.has_value() && dtype.value() != DType::kBool &&
           dtype.value() != DType::kString;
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

Evaluator::Evaluator(std::shared_ptr<Environment> env) : env_(std::move(env)) {}




}  // namespace lattice::runtime
