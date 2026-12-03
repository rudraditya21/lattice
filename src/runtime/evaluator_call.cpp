#include "runtime/ops.h"

#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "builtin_call.h"
#include "ops_internal.h"
#include "runtime/decimal.h"
#include "util/error.h"

namespace lattice::runtime {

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


}  // namespace lattice::runtime
