#include "runtime/ops.h"

#include <cctype>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ops_internal.h"
#include "util/error.h"

namespace lattice::runtime {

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
                    return ensure(Value::I64(-operand.i64));
                case DType::kI64:
                    if (operand.i64 == std::numeric_limits<int64_t>::min()) {
                        throw util::Error("Integer overflow", expr.line,
                                          expr.column);
                    }
                    return ensure(Value::I64(-operand.i64));
                case DType::kU32:
                    return ensure(
                        Value::I64(-static_cast<int64_t>(operand.u64)));
                case DType::kU64:
                    if (operand.u64 > (uint64_t{1} << 63)) {
                        throw util::Error("Integer overflow", expr.line,
                                          expr.column);
                    }
                    if (operand.u64 == (uint64_t{1} << 63)) {
                        return ensure(Value::I64(
                            std::numeric_limits<int64_t>::min()));
                    }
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



}  // namespace lattice::runtime
