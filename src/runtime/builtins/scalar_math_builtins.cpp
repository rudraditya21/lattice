#include "../builtin_call.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace lattice::runtime::builtin_detail {

std::optional<Value> EvaluateScalarMathBuiltin(
    const BuiltinCallContext& context) {
    const std::string& name = context.name;
    const std::vector<Value>& args = context.args;
    const int call_line = context.line;
    const int call_col = context.column;
    auto expect_args = [&context](const std::string& func) {
        context.ExpectArgs(func);
    };
    auto ensure_not_tensor = [&context](const Value& value,
                                        const std::string& func) {
        context.EnsureNotTensor(value, func);
    };
    if (name == "pow") {
        expect_args(name);
        ensure_not_tensor(args[0], name);
        ensure_not_tensor(args[1], name);
        if ((args[0].type == DType::kC64 || args[0].type == DType::kC128) ||
            (args[1].type == DType::kC64 || args[1].type == DType::kC128)) {
            std::complex<double> base =
                args[0].type == DType::kC128
                    ? args[0].complex
                    : std::complex<double>(args[0].f64, 0.0);
            std::complex<double> expv =
                args[1].type == DType::kC128
                    ? args[1].complex
                    : std::complex<double>(args[1].f64, 0.0);
            auto res = std::pow(base, expv);
            return Value::Complex128(res);
        }
        return Value::F64(std::pow(args[0].f64, args[1].f64));
    }
    if (name == "gcd") {
        expect_args(name);
        ensure_not_tensor(args[0], name);
        ensure_not_tensor(args[1], name);
        if (IsComplex(args[0].type) || IsComplex(args[1].type) ||
            IsFloat(args[0].type) || IsFloat(args[1].type) ||
            args[0].type == DType::kDecimal ||
            args[0].type == DType::kRational ||
            args[1].type == DType::kDecimal ||
            args[1].type == DType::kRational) {
            throw util::Error("gcd requires integer arguments", call_line,
                              call_col);
        }
        auto a = static_cast<long long>(
            CastTo(DType::kI64, args[0], call_line, call_col).i64);
        auto b = static_cast<long long>(
            CastTo(DType::kI64, args[1], call_line, call_col).i64);
        return Value::I64(std::gcd(a, b));
    }
    if (name == "lcm") {
        expect_args(name);
        ensure_not_tensor(args[0], name);
        ensure_not_tensor(args[1], name);
        if (IsComplex(args[0].type) || IsComplex(args[1].type) ||
            IsFloat(args[0].type) || IsFloat(args[1].type) ||
            args[0].type == DType::kDecimal ||
            args[0].type == DType::kRational ||
            args[1].type == DType::kDecimal ||
            args[1].type == DType::kRational) {
            throw util::Error("lcm requires integer arguments", call_line,
                              call_col);
        }
        auto a = static_cast<long long>(
            CastTo(DType::kI64, args[0], call_line, call_col).i64);
        auto b = static_cast<long long>(
            CastTo(DType::kI64, args[1], call_line, call_col).i64);
        return Value::I64(std::lcm(a, b));
    }
    if (name == "abs") {
        expect_args(name);
        ensure_not_tensor(args[0], name);
        switch (args[0].type) {
            case DType::kC64:
            case DType::kC128:
                return Value::F64(std::abs(args[0].complex));
            case DType::kDecimal:
                return Value::Decimal(std::fabs(args[0].decimal));
            case DType::kRational:
                return Value::RationalValueNormalized(
                    std::abs(args[0].rational.num),
                    std::abs(args[0].rational.den));
            case DType::kI8:
            case DType::kI16:
            case DType::kI32:
            case DType::kI64:
                return Value::I64(std::abs(args[0].i64));
            case DType::kU8:
            case DType::kU16:
            case DType::kU32:
            case DType::kU64:
                return args[0];
            default:
                return Value::F64(std::fabs(args[0].f64));
        }
    }
    if (name == "sign") {
        expect_args(name);
        ensure_not_tensor(args[0], name);
        double v = args[0].f64;
        if (v > 0)
            return Value::I32(1);
        if (v < 0)
            return Value::I32(-1);
        return Value::I32(0);
    }
    if (name == "mod") {
        expect_args(name);
        ensure_not_tensor(args[0], name);
        ensure_not_tensor(args[1], name);
        if (args[1].f64 == 0.0) {
            throw util::Error("mod divisor cannot be zero", call_line,
                              call_col);
        }
        if (!IsFloat(args[0].type) && !IsFloat(args[1].type) &&
            !IsComplex(args[0].type) && !IsComplex(args[1].type) &&
            args[0].type != DType::kDecimal &&
            args[0].type != DType::kRational &&
            args[1].type != DType::kDecimal &&
            args[1].type != DType::kRational) {
            auto lhs = CastTo(DType::kI64, args[0], call_line, call_col).i64;
            auto rhs = CastTo(DType::kI64, args[1], call_line, call_col).i64;
            return Value::I64(lhs % rhs);
        }
        return Value::F64(std::fmod(args[0].f64, args[1].f64));
    }
    return std::nullopt;
}

std::optional<Value> EvaluateSpecialFunctionBuiltin(
    const BuiltinCallContext& context) {
    const std::string& name = context.name;
    const std::vector<Value>& args = context.args;
    const int call_line = context.line;
    const int call_col = context.column;
    auto expect_args = [&context](const std::string& func) {
        context.ExpectArgs(func);
    };
    if (name == "gamma") {
        expect_args(name);
        double x = ScalarF64(args[0], call_line, call_col);
        return Value::F64(std::tgamma(x));
    }
    if (name == "beta") {
        expect_args(name);
        double a = ScalarF64(args[0], call_line, call_col);
        double b = ScalarF64(args[1], call_line, call_col);
        return Value::F64(std::tgamma(a) * std::tgamma(b) / std::tgamma(a + b));
    }
    if (name == "erf") {
        expect_args(name);
        double x = ScalarF64(args[0], call_line, call_col);
        return Value::F64(std::erf(x));
    }
    if (name == "erfc") {
        expect_args(name);
        double x = ScalarF64(args[0], call_line, call_col);
        return Value::F64(std::erfc(x));
    }
    if (name == "igamma") {  // Regularized lower incomplete gamma P(a,x)
        expect_args(name);
        double a = ScalarF64(args[0], call_line, call_col);
        double x = ScalarF64(args[1], call_line, call_col);
        if (a <= 0 || x < 0) {
            throw util::Error("igamma expects a>0 and x>=0", call_line,
                              call_col);
        }
        auto series = [&](double aa, double xx) {
            double sum = 1.0 / aa;
            double del = sum;
            for (int n = 1; n < 100; ++n) {
                del *= xx / (aa + n);
                sum += del;
                if (std::abs(del) < std::abs(sum) * 1e-12)
                    break;
            }
            return sum * std::exp(-xx + aa * std::log(xx) - std::lgamma(aa));
        };
        auto contfrac = [&](double aa, double xx) {
            const double eps = 1e-12;
            const double fpmin = 1e-30;
            double b0 = 0.0;
            double b1 = 1.0;
            double fac = 1.0;
            double c1 = 1.0 / fpmin;
            double d1 = 1.0 / (xx - aa + 1.0);
            double h = d1;
            for (int i = 1; i < 1000; ++i) {
                double an =
                    -static_cast<double>(i) * (static_cast<double>(i) - aa);
                double d = an * d1 + (xx + 2.0 * static_cast<double>(i) - aa);
                if (std::abs(d) < fpmin)
                    d = fpmin;
                c1 = (xx + 2.0 * static_cast<double>(i) - aa) + an / c1;
                if (std::abs(c1) < fpmin)
                    c1 = fpmin;
                d1 = 1.0 / d;
                double del = d1 * c1;
                h *= del;
                if (std::abs(del - 1.0) < eps)
                    break;
            }
            return std::exp(-xx + aa * std::log(xx) - std::lgamma(aa)) * h;
        };
        double result;
        if (x < a + 1.0) {
            result = series(a, x);
        } else {
            result = 1.0 - contfrac(a, x);
        }
        return Value::F64(result);
    }
    return std::nullopt;
}

std::optional<Value> EvaluateRoundingBuiltin(
    const BuiltinCallContext& context) {
    const std::string& name = context.name;
    const std::vector<Value>& args = context.args;
    const int call_line = context.line;
    const int call_col = context.column;
    auto expect_args = [&context](const std::string& func) {
        context.ExpectArgs(func);
    };
    auto ensure_not_tensor = [&context](const Value& value,
                                        const std::string& func) {
        context.EnsureNotTensor(value, func);
    };
    if (name == "floor") {
        expect_args(name);
        ensure_not_tensor(args[0], name);
        if (IsFloat(args[0].type) || args[0].type == DType::kDecimal) {
            return Value::F64(std::floor(args[0].f64));
        }
        return args[0];
    }
    if (name == "ceil") {
        expect_args(name);
        ensure_not_tensor(args[0], name);
        if (IsFloat(args[0].type) || args[0].type == DType::kDecimal) {
            return Value::F64(std::ceil(args[0].f64));
        }
        return args[0];
    }
    if (name == "round") {
        expect_args(name);
        ensure_not_tensor(args[0], name);
        if (IsFloat(args[0].type) || args[0].type == DType::kDecimal) {
            return Value::F64(std::round(args[0].f64));
        }
        return args[0];
    }
    if (name == "clamp") {
        expect_args(name);
        ensure_not_tensor(args[0], name);
        ensure_not_tensor(args[1], name);
        ensure_not_tensor(args[2], name);
        DType target = PromoteType(
            PromoteType(args[0].type, args[1].type, call_line, call_col),
            args[2].type, call_line, call_col);
        Value v0 = CastTo(target, args[0], call_line, call_col);
        Value v1 = CastTo(target, args[1], call_line, call_col);
        Value v2 = CastTo(target, args[2], call_line, call_col);
        if (IsFloat(target)) {
            double res = std::clamp(v0.f64, v1.f64, v2.f64);
            return target == DType::kF32 ? Value::F32(static_cast<float>(res))
                                         : Value::F64(res);
        }
        int64_t res = std::clamp(v0.i64, v1.i64, v2.i64);
        return Value::I64(res);
    }
    if (name == "min") {
        expect_args(name);
        ensure_not_tensor(args[0], name);
        ensure_not_tensor(args[1], name);
        DType target =
            PromoteType(args[0].type, args[1].type, call_line, call_col);
        Value v0 = CastTo(target, args[0], call_line, call_col);
        Value v1 = CastTo(target, args[1], call_line, call_col);
        if (IsFloat(target)) {
            double res = std::min(v0.f64, v1.f64);
            return target == DType::kF32 ? Value::F32(static_cast<float>(res))
                                         : Value::F64(res);
        }
        int64_t res = std::min(v0.i64, v1.i64);
        return Value::I64(res);
    }
    if (name == "max") {
        expect_args(name);
        ensure_not_tensor(args[0], name);
        ensure_not_tensor(args[1], name);
        DType target =
            PromoteType(args[0].type, args[1].type, call_line, call_col);
        Value v0 = CastTo(target, args[0], call_line, call_col);
        Value v1 = CastTo(target, args[1], call_line, call_col);
        if (IsFloat(target)) {
            double res = std::max(v0.f64, v1.f64);
            return target == DType::kF32 ? Value::F32(static_cast<float>(res))
                                         : Value::F64(res);
        }
        int64_t res = std::max(v0.i64, v1.i64);
        return Value::I64(res);
    }
    return std::nullopt;
}

}  // namespace lattice::runtime::builtin_detail
