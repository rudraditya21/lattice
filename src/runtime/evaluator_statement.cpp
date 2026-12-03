#include "runtime/ops.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "ops_internal.h"
#include "util/error.h"

namespace lattice::runtime {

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
