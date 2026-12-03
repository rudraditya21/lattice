#ifndef LATTICE_RUNTIME_BACKENDS_BACKEND_UTILS_H_
#define LATTICE_RUNTIME_BACKENDS_BACKEND_UTILS_H_

#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "runtime/backends/device_caps.h"

namespace lattice::runtime::backend_detail {

inline int CapabilityToInt(CapabilityStatus status) {
    switch (status) {
        case CapabilityStatus::kYes:
            return 1;
        case CapabilityStatus::kNo:
            return 0;
        default:
            return -1;
    }
}

inline bool ReadFile(const std::filesystem::path& path,
                     std::string* out,
                     std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error) {
            *error = "Failed to open file: " + path.string();
        }
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    *out = ss.str();
    return true;
}

inline std::vector<std::string> SplitOptions(const std::string& options) {
    std::vector<std::string> out;
    std::string current;
    bool in_quote = false;
    for (char c : options) {
        if (c == '"') {
            in_quote = !in_quote;
            continue;
        }
        if (!in_quote && std::isspace(static_cast<unsigned char>(c))) {
            if (!current.empty()) {
                out.push_back(current);
                current.clear();
            }
        } else {
            current.push_back(c);
        }
    }
    if (!current.empty())
        out.push_back(current);
    return out;
}

}  // namespace lattice::runtime::backend_detail

#endif  // LATTICE_RUNTIME_BACKENDS_BACKEND_UTILS_H_
