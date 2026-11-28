#pragma once

// Convert between float32 and IEEE binary16 with round to nearest even, as torch .half() does.

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace babble {

#if defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
using HalfStorage = __fp16;
#else
using HalfStorage = _Float16;
#endif
static_assert(sizeof(HalfStorage) == sizeof(uint16_t));

inline void to_half(const float *src, uint16_t *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        HalfStorage h = static_cast<HalfStorage>(src[i]);
        memcpy(&dst[i], &h, 2);
    }
}

inline void from_half(const uint16_t *src, float *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        HalfStorage h;
        memcpy(&h, &src[i], 2);
        dst[i] = static_cast<float>(h);
    }
}

}
