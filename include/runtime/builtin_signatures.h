#ifndef LATTICE_RUNTIME_BUILTIN_SIGNATURES_H_
#define LATTICE_RUNTIME_BUILTIN_SIGNATURES_H_

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "runtime/dtype.h"

namespace lattice::runtime {

struct BuiltinSignature {
    std::vector<std::optional<Type>> params;
    std::optional<Type> ret;
};

const std::unordered_map<std::string, BuiltinSignature>& BuiltinSignatures();

}  // namespace lattice::runtime

#endif  // LATTICE_RUNTIME_BUILTIN_SIGNATURES_H_
