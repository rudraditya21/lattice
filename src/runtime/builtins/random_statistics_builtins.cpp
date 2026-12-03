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

std::optional<Value> EvaluateRandomAndStatisticsBuiltin(
    const BuiltinCallContext& context) {
    const std::string& name = context.name;
    const std::vector<Value>& args = context.args;
    const int call_line = context.line;
    const int call_col = context.column;
    if (name == "philox") {
        context.ExpectArgs(name);
        uint64_t seed = static_cast<uint64_t>(
            CastTo(DType::kU64, args[0], call_line, call_col).u64);
        uint64_t stream = static_cast<uint64_t>(
            CastTo(DType::kU64, args[1], call_line, call_col).u64);
        uint64_t ctr = static_cast<uint64_t>(
            CastTo(DType::kU64, args[2], call_line, call_col).u64);
        uint64_t key = seed ^ (stream + 0x9E3779B97F4A7C15ULL);
        double out = Uint64ToUnitDouble(Philox2x32(ctr, key));
        return Value::F64(out);
    }
    if (name == "threefry") {
        context.ExpectArgs(name);
        uint64_t seed = static_cast<uint64_t>(
            CastTo(DType::kU64, args[0], call_line, call_col).u64);
        uint64_t stream = static_cast<uint64_t>(
            CastTo(DType::kU64, args[1], call_line, call_col).u64);
        uint64_t ctr = static_cast<uint64_t>(
            CastTo(DType::kU64, args[2], call_line, call_col).u64);
        uint64_t key = seed ^ (stream + 0x9E3779B97F4A7C15ULL);
        double out = Uint64ToUnitDouble(Threefry2x32(ctr, key));
        return Value::F64(out);
    }
    if (name == "normal_pdf") {
        context.ExpectArgs(name);
        double x = ScalarF64(args[0], call_line, call_col);
        double mu = ScalarF64(args[1], call_line, call_col);
        double sigma = ScalarF64(args[2], call_line, call_col);
        if (sigma <= 0.0)
            throw util::Error("normal_pdf sigma must be > 0", call_line,
                              call_col);
        double z = (x - mu) / sigma;
        double coef = 1.0 / (sigma * std::sqrt(2.0 * M_PI));
        return Value::F64(coef * std::exp(-0.5 * z * z));
    }
    if (name == "normal_cdf") {
        context.ExpectArgs(name);
        double x = ScalarF64(args[0], call_line, call_col);
        double mu = ScalarF64(args[1], call_line, call_col);
        double sigma = ScalarF64(args[2], call_line, call_col);
        if (sigma <= 0.0)
            throw util::Error("normal_cdf sigma must be > 0", call_line,
                              call_col);
        double z = (x - mu) / (sigma * std::sqrt(2.0));
        return Value::F64(0.5 * (1.0 + std::erf(z)));
    }
    if (name == "normal_sample") {
        context.ExpectArgs(name);
        double mu = ScalarF64(args[0], call_line, call_col);
        double sigma = ScalarF64(args[1], call_line, call_col);
        if (sigma <= 0.0)
            throw util::Error("normal_sample sigma must be > 0", call_line,
                              call_col);
        uint64_t seed = static_cast<uint64_t>(
            CastTo(DType::kU64, args[2], call_line, call_col).u64);
        uint64_t stream = static_cast<uint64_t>(
            CastTo(DType::kU64, args[3], call_line, call_col).u64);
        uint64_t ctr = static_cast<uint64_t>(
            CastTo(DType::kU64, args[4], call_line, call_col).u64);
        uint64_t key = seed ^ (stream + 0x9E3779B97F4A7C15ULL);
        double u1 = Uint64ToUnitDouble(Philox2x32(ctr, key));
        double u2 = Uint64ToUnitDouble(Philox2x32(ctr + 1, key));
        double r = std::sqrt(-2.0 * std::log(std::max(u1, 1e-12)));
        double theta = 2.0 * M_PI * u2;
        double z = r * std::cos(theta);
        return Value::F64(mu + sigma * z);
    }
    if (name == "uniform_pdf") {
        context.ExpectArgs(name);
        double x = ScalarF64(args[0], call_line, call_col);
        double a = ScalarF64(args[1], call_line, call_col);
        double b = ScalarF64(args[2], call_line, call_col);
        if (!(a < b))
            throw util::Error("uniform_pdf requires a < b", call_line,
                              call_col);
        if (x < a || x > b)
            return Value::F64(0.0);
        return Value::F64(1.0 / (b - a));
    }
    if (name == "uniform_cdf") {
        context.ExpectArgs(name);
        double x = ScalarF64(args[0], call_line, call_col);
        double a = ScalarF64(args[1], call_line, call_col);
        double b = ScalarF64(args[2], call_line, call_col);
        if (!(a < b))
            throw util::Error("uniform_cdf requires a < b", call_line,
                              call_col);
        if (x <= a)
            return Value::F64(0.0);
        if (x >= b)
            return Value::F64(1.0);
        return Value::F64((x - a) / (b - a));
    }
    if (name == "uniform_sample") {
        context.ExpectArgs(name);
        double a = ScalarF64(args[0], call_line, call_col);
        double b = ScalarF64(args[1], call_line, call_col);
        if (!(a < b))
            throw util::Error("uniform_sample requires a < b", call_line,
                              call_col);
        uint64_t seed = static_cast<uint64_t>(
            CastTo(DType::kU64, args[2], call_line, call_col).u64);
        uint64_t ctr = static_cast<uint64_t>(
            CastTo(DType::kU64, args[3], call_line, call_col).u64);
        double u =
            Uint64ToUnitDouble(Philox2x32(ctr, seed ^ 0x9E3779B97F4A7C15ULL));
        return Value::F64(a + (b - a) * u);
    }
    if (name == "exponential_pdf") {
        context.ExpectArgs(name);
        double x = ScalarF64(args[0], call_line, call_col);
        double lambda = ScalarF64(args[1], call_line, call_col);
        if (lambda <= 0)
            throw util::Error("exponential_pdf lambda must be > 0", call_line,
                              call_col);
        if (x < 0)
            throw util::Error("exponential_pdf domain requires x>=0", call_line,
                              call_col);
        return Value::F64(lambda * std::exp(-lambda * x));
    }
    if (name == "exponential_cdf") {
        context.ExpectArgs(name);
        double x = ScalarF64(args[0], call_line, call_col);
        double lambda = ScalarF64(args[1], call_line, call_col);
        if (lambda <= 0)
            throw util::Error("exponential_cdf lambda must be > 0", call_line,
                              call_col);
        if (x < 0)
            throw util::Error("exponential_cdf domain requires x>=0", call_line,
                              call_col);
        return Value::F64(1.0 - std::exp(-lambda * x));
    }
    if (name == "exponential_sample") {
        context.ExpectArgs(name);
        double lambda = ScalarF64(args[0], call_line, call_col);
        if (lambda <= 0)
            throw util::Error("exponential_sample lambda must be > 0",
                              call_line, call_col);
        uint64_t seed = static_cast<uint64_t>(
            CastTo(DType::kU64, args[1], call_line, call_col).u64);
        uint64_t ctr = static_cast<uint64_t>(
            CastTo(DType::kU64, args[2], call_line, call_col).u64);
        double u = std::max(
            Uint64ToUnitDouble(Philox2x32(ctr, seed ^ 0x517cc1b727220a95ULL)),
            1e-12);
        return Value::F64(-std::log(u) / lambda);
    }
    if (name == "poisson_pmf") {
        context.ExpectArgs(name);
        double k = ScalarF64(args[0], call_line, call_col);
        double lambda = ScalarF64(args[1], call_line, call_col);
        if (lambda <= 0)
            throw util::Error("poisson_pmf lambda must be > 0", call_line,
                              call_col);
        if (k < 0 || std::floor(k) != k) {
            throw util::Error("poisson_pmf k must be non-negative integer",
                              call_line, call_col);
        }
        double pmf =
            std::exp(-lambda + k * std::log(lambda) - std::lgamma(k + 1.0));
        return Value::F64(pmf);
    }
    if (name == "poisson_sample") {
        context.ExpectArgs(name);
        double lambda = ScalarF64(args[0], call_line, call_col);
        if (lambda <= 0)
            throw util::Error("poisson_sample lambda must be > 0", call_line,
                              call_col);
        uint64_t seed = static_cast<uint64_t>(
            CastTo(DType::kU64, args[1], call_line, call_col).u64);
        uint64_t ctr = static_cast<uint64_t>(
            CastTo(DType::kU64, args[2], call_line, call_col).u64);
        double L = std::exp(-lambda);
        double p = 1.0;
        int k = 0;
        uint64_t key = seed ^ 0x94d049bb133111ebULL;
        uint64_t local_ctr = ctr;
        do {
            ++k;
            p *= Uint64ToUnitDouble(Philox2x32(local_ctr++, key));
        } while (p > L && k < 1000000);
        return Value::I64(k - 1);
    }
    if (name == "binomial_pmf") {
        context.ExpectArgs(name);
        double k = ScalarF64(args[0], call_line, call_col);
        double n = ScalarF64(args[1], call_line, call_col);
        double p = ScalarF64(args[2], call_line, call_col);
        if (p < 0 || p > 1)
            throw util::Error("binomial_pmf p must be in [0,1]", call_line,
                              call_col);
        if (n < 0 || std::floor(n) != n)
            throw util::Error("binomial_pmf n must be integer >=0", call_line,
                              call_col);
        if (k < 0 || k > n || std::floor(k) != k) {
            throw util::Error("binomial_pmf k must be integer in [0,n]",
                              call_line, call_col);
        }
        double log_c = std::lgamma(n + 1.0) - std::lgamma(k + 1.0) -
                       std::lgamma(n - k + 1.0);
        double pmf =
            std::exp(log_c + k * std::log(p) + (n - k) * std::log(1 - p));
        return Value::F64(pmf);
    }
    if (name == "binomial_sample") {
        context.ExpectArgs(name);
        double n = ScalarF64(args[0], call_line, call_col);
        double p = ScalarF64(args[1], call_line, call_col);
        if (n < 0 || std::floor(n) != n)
            throw util::Error("binomial_sample n must be integer >=0",
                              call_line, call_col);
        if (p < 0 || p > 1)
            throw util::Error("binomial_sample p must be in [0,1]", call_line,
                              call_col);
        uint64_t seed = static_cast<uint64_t>(
            CastTo(DType::kU64, args[2], call_line, call_col).u64);
        uint64_t ctr = static_cast<uint64_t>(
            CastTo(DType::kU64, args[3], call_line, call_col).u64);
        uint64_t key = seed ^ 0xd9532fca9d4b5c15ULL;
        int64_t successes = 0;
        for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
            double u = Uint64ToUnitDouble(Philox2x32(ctr++, key));
            if (u < p)
                ++successes;
        }
        return Value::I64(successes);
    }
    if (name == "quantile") {
        context.ExpectArgs(name);
        auto data = Tensor1DToVector(args[0], call_line, call_col);
        double q = ScalarF64(args[1], call_line, call_col);
        if (data.empty())
            throw util::Error("quantile of empty data", call_line, call_col);
        if (q < 0.0 || q > 1.0)
            throw util::Error("quantile q must be in [0,1]", call_line,
                              call_col);
        {
            std::string gpu_error;
            auto gpu_value =
                TryGpuQuantile(args[0], q, call_line, call_col, &gpu_error);
            if (gpu_value.has_value())
                return gpu_value.value();
        }
        std::sort(data.begin(), data.end());
        double pos = q * (static_cast<double>(data.size() - 1));
        size_t idx = static_cast<size_t>(pos);
        double frac = pos - static_cast<double>(idx);
        double val = data[idx];
        if (idx + 1 < data.size())
            val = val + frac * (data[idx + 1] - data[idx]);
        return Value::F64(val);
    }
    if (name == "correlation") {
        context.ExpectArgs(name);
        auto x = Tensor1DToVector(args[0], call_line, call_col);
        auto y = Tensor1DToVector(args[1], call_line, call_col);
        if (x.size() != y.size() || x.empty()) {
            throw util::Error("correlation requires equal non-empty vectors",
                              call_line, call_col);
        }
        {
            std::string gpu_error;
            auto gpu_value = TryGpuCorrelation(args[0], args[1], call_line,
                                               call_col, &gpu_error);
            if (gpu_value.has_value())
                return gpu_value.value();
        }
        double sumx = 0, sumy = 0, sumxx = 0, sumyy = 0, sumxy = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            sumx += x[i];
            sumy += y[i];
            sumxx += x[i] * x[i];
            sumyy += y[i] * y[i];
            sumxy += x[i] * y[i];
        }
        double n = static_cast<double>(x.size());
        double num = n * sumxy - sumx * sumy;
        double den =
            std::sqrt((n * sumxx - sumx * sumx) * (n * sumyy - sumy * sumy));
        if (den == 0.0)
            throw util::Error("correlation undefined (zero variance)",
                              call_line, call_col);
        return Value::F64(num / den);
    }
    if (name == "regression") {
        context.ExpectArgs(name);
        auto x = Tensor1DToVector(args[0], call_line, call_col);
        auto y = Tensor1DToVector(args[1], call_line, call_col);
        if (x.size() != y.size() || x.empty()) {
            throw util::Error("regression requires equal non-empty vectors",
                              call_line, call_col);
        }
        {
            std::string gpu_error;
            auto gpu_value = TryGpuRegression(args[0], args[1], call_line,
                                              call_col, &gpu_error);
            if (gpu_value.has_value())
                return gpu_value.value();
        }
        double sumx = 0, sumy = 0, sumxx = 0, sumxy = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            sumx += x[i];
            sumy += y[i];
            sumxx += x[i] * x[i];
            sumxy += x[i] * y[i];
        }
        double n = static_cast<double>(x.size());
        double denom = (n * sumxx - sumx * sumx);
        if (denom == 0.0)
            throw util::Error("regression undefined (zero variance)", call_line,
                              call_col);
        double slope = (n * sumxy - sumx * sumy) / denom;
        double intercept = (sumy - slope * sumx) / n;
        return Value::Tuple({Value::F64(slope), Value::F64(intercept)});
    }
    return std::nullopt;
}

}  // namespace lattice::runtime::builtin_detail
