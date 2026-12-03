#ifndef LATTICE_RUNTIME_BACKENDS_ENV_UTILS_H_
#define LATTICE_RUNTIME_BACKENDS_ENV_UTILS_H_

#include <algorithm>
#include <cctype>
#include <string>

namespace lattice::runtime {

inline bool IsTrueEnvValue(const char* value) {
    if (!value)
        return false;
    std::string normalized(value);
    std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                   [](unsigned char c) {
                       return static_cast<char>(std::tolower(c));
                   });
    return normalized == "1" || normalized == "true" ||
           normalized == "yes" || normalized == "on";
}

}  // namespace lattice::runtime

#endif  // LATTICE_RUNTIME_BACKENDS_ENV_UTILS_H_
