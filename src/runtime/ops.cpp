#include "runtime/ops.h"

#include <algorithm>
#include <cmath>
#include <iostream>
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
