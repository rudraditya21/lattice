#include "runtime/builtin_signatures.h"

namespace lattice::runtime {

const std::unordered_map<std::string, BuiltinSignature>& BuiltinSignatures() {
    static const auto signatures = [] {
        std::unordered_map<std::string, BuiltinSignature> functions;
        // Shared metadata for runtime arity checks and static type checking.
        functions["print"] = BuiltinSignature{{std::nullopt}, std::nullopt};
        functions["pow"] = BuiltinSignature{{std::nullopt, std::nullopt}, Type{DType::kF64}};
        functions["gcd"] = BuiltinSignature{{std::nullopt, std::nullopt}, Type{DType::kI64}};
        functions["lcm"] = BuiltinSignature{{std::nullopt, std::nullopt}, Type{DType::kI64}};
        functions["abs"] = BuiltinSignature{{std::nullopt}, std::nullopt};
        functions["sign"] = BuiltinSignature{{std::nullopt}, std::nullopt};
        functions["mod"] = BuiltinSignature{{std::nullopt, std::nullopt}, std::nullopt};
        functions["floor"] = BuiltinSignature{{std::nullopt}, std::nullopt};
        functions["ceil"] = BuiltinSignature{{std::nullopt}, std::nullopt};
        functions["round"] = BuiltinSignature{{std::nullopt}, std::nullopt};
        functions["clamp"] =
            BuiltinSignature{{std::nullopt, std::nullopt, std::nullopt}, std::nullopt};
        functions["min"] = BuiltinSignature{{std::nullopt, std::nullopt}, std::nullopt};
        functions["max"] = BuiltinSignature{{std::nullopt, std::nullopt}, std::nullopt};
        functions["set_decimal_precision"] =
            BuiltinSignature{{Type{DType::kI32}}, std::nullopt};
        functions["get_decimal_precision"] = BuiltinSignature{{}, Type{DType::kI32}};
        functions["int"] = BuiltinSignature{{std::nullopt}, Type{DType::kI64}};
        functions["float"] = BuiltinSignature{{std::nullopt}, Type{DType::kF64}};
        functions["decimal"] = BuiltinSignature{{std::nullopt}, Type{DType::kDecimal}};
        functions["rational"] =
            BuiltinSignature{{std::nullopt, std::nullopt}, Type{DType::kRational}};
        functions["complex"] =
            BuiltinSignature{{std::nullopt, std::nullopt}, Type{DType::kC128}};
        auto tensor_type = [&](TensorKind k,
                               std::optional<DType> elem = std::nullopt) {
            return Type::Tensor(k, elem);
        };
        functions["tensor"] =
            BuiltinSignature{{std::nullopt, std::nullopt}, tensor_type(TensorKind::kDense)};
        functions["tensor_values"] =
            BuiltinSignature{{std::nullopt}, tensor_type(TensorKind::kDense)};
        functions["tensor_sparse_csr"] =
            BuiltinSignature{{std::nullopt, std::nullopt, std::nullopt, std::nullopt},
                   tensor_type(TensorKind::kSparseCSR)};
        functions["tensor_sparse_coo"] =
            BuiltinSignature{{std::nullopt, std::nullopt, std::nullopt, std::nullopt},
                   tensor_type(TensorKind::kSparseCOO)};
        functions["tensor_ragged"] =
            BuiltinSignature{{std::nullopt, std::nullopt}, tensor_type(TensorKind::kRagged)};
        functions["to_dense"] =
            BuiltinSignature{{Type{DType::kTensor}}, tensor_type(TensorKind::kDense)};
        functions["to_sparse_csr"] =
            BuiltinSignature{{Type{DType::kTensor}}, tensor_type(TensorKind::kSparseCSR)};
        functions["to_sparse_coo"] =
            BuiltinSignature{{Type{DType::kTensor}}, tensor_type(TensorKind::kSparseCOO)};
        functions["sum"] = BuiltinSignature{{std::nullopt}, std::nullopt};
        functions["mean"] = BuiltinSignature{{std::nullopt}, std::nullopt};
        functions["var"] = BuiltinSignature{{std::nullopt}, std::nullopt};
        functions["std"] = BuiltinSignature{{std::nullopt}, std::nullopt};
        functions["transpose"] =
            BuiltinSignature{{Type{DType::kTensor}}, tensor_type(TensorKind::kDense)};
        functions["matmul"] = BuiltinSignature{{Type{DType::kTensor}, Type{DType::kTensor}},
                                      tensor_type(TensorKind::kDense)};
        functions["solve"] = BuiltinSignature{{Type{DType::kTensor}, Type{DType::kTensor}},
                                     tensor_type(TensorKind::kDense)};
        functions["lu"] = BuiltinSignature{{Type{DType::kTensor}}, Type{DType::kTuple}};
        functions["qr"] = BuiltinSignature{{Type{DType::kTensor}}, Type{DType::kTuple}};
        functions["svd"] = BuiltinSignature{{Type{DType::kTensor}}, Type{DType::kTuple}};
        functions["conv2d"] = BuiltinSignature{{Type{DType::kTensor}, Type{DType::kTensor}},
                                      tensor_type(TensorKind::kDense)};
        functions["max_pool2d"] =
            BuiltinSignature{{Type{DType::kTensor}, Type{DType::kI64}, Type{DType::kI64}},
                   tensor_type(TensorKind::kDense)};
        functions["fft1d"] = BuiltinSignature{{Type{DType::kTensor}}, Type{DType::kTuple}};
        functions["philox"] =
            BuiltinSignature{{Type{DType::kU64}, Type{DType::kU64}, Type{DType::kU64}},
                   Type{DType::kF64}};
        functions["threefry"] =
            BuiltinSignature{{Type{DType::kU64}, Type{DType::kU64}, Type{DType::kU64}},
                   Type{DType::kF64}};
        functions["gamma"] = BuiltinSignature{{std::nullopt}, Type{DType::kF64}};
        functions["beta"] =
            BuiltinSignature{{std::nullopt, std::nullopt}, Type{DType::kF64}};
        functions["erf"] = BuiltinSignature{{std::nullopt}, Type{DType::kF64}};
        functions["erfc"] = BuiltinSignature{{std::nullopt}, Type{DType::kF64}};
        functions["igamma"] =
            BuiltinSignature{{std::nullopt, std::nullopt}, Type{DType::kF64}};
        functions["normal_pdf"] =
            BuiltinSignature{{std::nullopt, std::nullopt, std::nullopt}, Type{DType::kF64}};
        functions["normal_cdf"] =
            BuiltinSignature{{std::nullopt, std::nullopt, std::nullopt}, Type{DType::kF64}};
        functions["normal_sample"] =
            BuiltinSignature{{std::nullopt, std::nullopt, Type{DType::kU64},
                    Type{DType::kU64}, Type{DType::kU64}},
                   Type{DType::kF64}};
        functions["uniform_pdf"] =
            BuiltinSignature{{std::nullopt, std::nullopt, std::nullopt}, Type{DType::kF64}};
        functions["uniform_cdf"] =
            BuiltinSignature{{std::nullopt, std::nullopt, std::nullopt}, Type{DType::kF64}};
        functions["uniform_sample"] = BuiltinSignature{
            {std::nullopt, std::nullopt, Type{DType::kU64}, Type{DType::kU64}},
            Type{DType::kF64}};
        functions["exponential_pdf"] =
            BuiltinSignature{{std::nullopt, std::nullopt}, Type{DType::kF64}};
        functions["exponential_cdf"] =
            BuiltinSignature{{std::nullopt, std::nullopt}, Type{DType::kF64}};
        functions["exponential_sample"] =
            BuiltinSignature{{std::nullopt, Type{DType::kU64}, Type{DType::kU64}},
                   Type{DType::kF64}};
        functions["poisson_pmf"] =
            BuiltinSignature{{std::nullopt, std::nullopt}, Type{DType::kF64}};
        functions["poisson_sample"] =
            BuiltinSignature{{std::nullopt, Type{DType::kU64}, Type{DType::kU64}},
                   Type{DType::kI64}};
        functions["binomial_pmf"] =
            BuiltinSignature{{std::nullopt, std::nullopt, std::nullopt}, Type{DType::kF64}};
        functions["binomial_sample"] = BuiltinSignature{
            {std::nullopt, std::nullopt, Type{DType::kU64}, Type{DType::kU64}},
            Type{DType::kI64}};
        functions["quantile"] =
            BuiltinSignature{{Type{DType::kTensor}, std::nullopt}, Type{DType::kF64}};
        functions["correlation"] =
            BuiltinSignature{{Type{DType::kTensor}, Type{DType::kTensor}}, Type{DType::kF64}};
        functions["regression"] = BuiltinSignature{
            {Type{DType::kTensor}, Type{DType::kTensor}}, Type{DType::kTuple}};
        functions["len"] = BuiltinSignature{{std::nullopt}, Type{DType::kI64}};
        functions["keys"] = BuiltinSignature{{Type{DType::kRecord}}, Type{DType::kTuple}};
        functions["values"] = BuiltinSignature{{Type{DType::kRecord}}, Type{DType::kTuple}};
        functions["has_key"] = BuiltinSignature{{Type{DType::kRecord}, Type{DType::kString}},
                                       Type{DType::kBool}};
        return functions;
    }();
    return signatures;
}

}  // namespace lattice::runtime
