#include <cstdint>

#include "ops_internal.h"

namespace lattice::runtime {
namespace {

uint64_t MulHi32(uint32_t a, uint32_t b) {
    uint64_t res = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    return res >> 32;
}

}  // namespace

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

}  // namespace lattice::runtime
