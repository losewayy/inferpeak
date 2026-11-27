#pragma once

#include "inferpeak/common.hpp"

#include <cstddef>
#include <cstdint>

namespace inferpeak::cpu {

struct Q4Block {
    uint16_t scale;
    uint8_t quants[16];
};
static_assert(sizeof(Q4Block) == 18);

inline bool can_use_avx2(const HostInfo& host) {
#ifdef INFERPEAK_HAVE_AVX2
    return host.avx2 && host.fma && host.f16c;
#else
    static_cast<void>(host);
    return false;
#endif
}

float q4_dot_scalar(const Q4Block* weights, const int8_t* input, size_t blocks);

#ifdef INFERPEAK_HAVE_AVX2
float q4_dot_avx2(const Q4Block* weights, const int8_t* input, size_t blocks);
float sum_avx2(const float* data, size_t size);
void gemm_tile_avx2(const float* a, const float* b, float* c, int n, int k_count, int m0, int n0);
float fp16_dot_avx2(const uint16_t* weights, const float* input, int size);
float q8_float_dot_avx2(const int8_t* weights, const uint16_t* scales, const float* input, int blocks);
float q4_float_dot_avx2(const uint8_t* weights, const uint16_t* scales, const float* input, int blocks);
#endif

} // namespace inferpeak::cpu
