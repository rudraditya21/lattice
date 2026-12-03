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

std::optional<Value> EvaluateRecordBuiltin(
    const BuiltinCallContext& context) {
    const std::string& name = context.name;
    const std::vector<Value>& args = context.args;
    const int call_line = context.line;
    const int call_col = context.column;
    auto expect_args = [&context](const std::string& func) {
        context.ExpectArgs(func);
    };
    if (name == "keys") {
        expect_args(name);
        const Value& v = args[0];
        if (v.type != DType::kRecord) {
            throw util::Error("keys expects a record", call_line, call_col);
        }
        std::vector<Value> elems;
        elems.reserve(v.record.fields.size());
        for (const auto& f : v.record.fields) {
            elems.push_back(Value::String(f.first));
        }
        return Value::Tuple(std::move(elems));
    }
    if (name == "values") {
        expect_args(name);
        const Value& v = args[0];
        if (v.type != DType::kRecord) {
            throw util::Error("values expects a record", call_line, call_col);
        }
        std::vector<Value> elems;
        elems.reserve(v.record.fields.size());
        for (const auto& f : v.record.fields) {
            elems.push_back(f.second);
        }
        return Value::Tuple(std::move(elems));
    }
    if (name == "has_key") {
        expect_args(name);
        const Value& v = args[0];
        const Value& key = args[1];
        if (v.type != DType::kRecord || key.type != DType::kString) {
            throw util::Error("has_key expects (record, string)", call_line,
                              call_col);
        }
        return Value::Bool(v.record.index.find(key.str) !=
                           v.record.index.end());
    }
    return std::nullopt;
}

}  // namespace lattice::runtime::builtin_detail
