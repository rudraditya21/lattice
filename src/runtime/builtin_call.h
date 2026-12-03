#ifndef LATTICE_RUNTIME_BUILTIN_CALL_H_
#define LATTICE_RUNTIME_BUILTIN_CALL_H_

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/builtin_signatures.h"
#include "runtime/decimal.h"
#include "runtime/ops.h"
#include "runtime/tensor_gpu.h"
#include "runtime/tensor_utils.h"
#include "util/error.h"
#include "ops_internal.h"

namespace lattice::runtime::builtin_detail {

struct BuiltinCallContext {
    const std::string& name;
    const std::vector<Value>& args;
    int line;
    int column;

    void ExpectArgs(const std::string& func) const {
        const auto& signatures = BuiltinSignatures();
        auto signature = signatures.find(func);
        if (signature == signatures.end()) {
            throw std::logic_error("Missing builtin signature: " + func);
        }
        const size_t expected_count = signature->second.params.size();
        if (args.size() != expected_count) {
            throw util::Error(
                func + " expects " + std::to_string(expected_count) +
                    " arguments",
                line, column);
        }
    }

    void EnsureNotTensor(const Value& value, const std::string& func) const {
        if (value.type == DType::kTensor) {
            throw util::Error(func + " does not support tensor arguments", line,
                              column);
        }
    }
};

std::optional<Value> EvaluateValueBuiltin(const BuiltinCallContext& context);
std::optional<Value> EvaluateScalarMathBuiltin(
    const BuiltinCallContext& context);
std::optional<Value> EvaluateTensorBuiltin(const BuiltinCallContext& context);
std::optional<Value> EvaluateSpecialFunctionBuiltin(
    const BuiltinCallContext& context);
std::optional<Value> EvaluateRandomAndStatisticsBuiltin(
    const BuiltinCallContext& context);
std::optional<Value> EvaluateRecordBuiltin(const BuiltinCallContext& context);
std::optional<Value> EvaluateRoundingBuiltin(const BuiltinCallContext& context);

}  // namespace lattice::runtime::builtin_detail

#endif  // LATTICE_RUNTIME_BUILTIN_CALL_H_
