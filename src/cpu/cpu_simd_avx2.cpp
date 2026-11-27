#include "cpu_simd.hpp"

#include <immintrin.h>

namespace inferpeak::cpu {
namespace {

float half_to_float(uint16_t bits) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
}

float horizontal_sum(__m256 value) {
    float lanes[8];
    _mm256_storeu_ps(lanes, value);
    float sum = 0.0f;
    for (float lane : lanes) sum += lane;
    return sum;
}

} // namespace

float q4_dot_avx2(const Q4Block* weights, const int8_t* input, size_t blocks) {
    const auto mask = _mm_set1_epi8(15);
    const auto offset = _mm_set1_epi8(8);
    auto sum = _mm256_setzero_ps();
    for (size_t b = 0; b < blocks; ++b) {
        const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(weights[b].quants));
        const auto lo = _mm_sub_epi8(_mm_and_si128(packed, mask), offset);
        const auto hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask), offset);
        const auto* x = input + b * 32;
        const auto lo_input = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x));
        const auto hi_input = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + 16));
        const auto low_dot = _mm256_madd_epi16(_mm256_cvtepi8_epi16(lo), _mm256_cvtepi8_epi16(lo_input));
        const auto high_dot = _mm256_madd_epi16(_mm256_cvtepi8_epi16(hi), _mm256_cvtepi8_epi16(hi_input));
        const auto dot = _mm256_cvtepi32_ps(_mm256_add_epi32(low_dot, high_dot));
        const float scale = half_to_float(weights[b].scale);
        sum = _mm256_fmadd_ps(dot, _mm256_set1_ps(scale), sum);
    }
    return horizontal_sum(sum);
}

float sum_avx2(const float* data, size_t size) {
    __m256 v0 = _mm256_setzero_ps();
    __m256 v1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= size; i += 16) {
        v0 = _mm256_add_ps(v0, _mm256_loadu_ps(data + i));
        v1 = _mm256_add_ps(v1, _mm256_loadu_ps(data + i + 8));
    }
    v0 = _mm256_add_ps(v0, v1);
    float sum = horizontal_sum(v0);
    for (; i < size; ++i) sum += data[i];
    return sum;
}

void gemm_tile_avx2(const float* a, const float* b, float* c, int n, int k_count, int m0, int n0) {
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    const float* a0 = a + static_cast<size_t>(m0) * k_count;
    const float* a1 = a0 + k_count;
    const float* a2 = a1 + k_count;
    const float* a3 = a2 + k_count;
    for (int k = 0; k < k_count; ++k) {
        const float* bp = b + static_cast<size_t>(k) * n + n0;
        __m256 b0 = _mm256_loadu_ps(bp);
        __m256 b1 = _mm256_loadu_ps(bp + 8);
        c00 = _mm256_fmadd_ps(_mm256_broadcast_ss(a0 + k), b0, c00);
        c01 = _mm256_fmadd_ps(_mm256_broadcast_ss(a0 + k), b1, c01);
        c10 = _mm256_fmadd_ps(_mm256_broadcast_ss(a1 + k), b0, c10);
        c11 = _mm256_fmadd_ps(_mm256_broadcast_ss(a1 + k), b1, c11);
        c20 = _mm256_fmadd_ps(_mm256_broadcast_ss(a2 + k), b0, c20);
        c21 = _mm256_fmadd_ps(_mm256_broadcast_ss(a2 + k), b1, c21);
        c30 = _mm256_fmadd_ps(_mm256_broadcast_ss(a3 + k), b0, c30);
        c31 = _mm256_fmadd_ps(_mm256_broadcast_ss(a3 + k), b1, c31);
    }
    _mm256_storeu_ps(c + static_cast<size_t>(m0) * n + n0, c00);
    _mm256_storeu_ps(c + static_cast<size_t>(m0) * n + n0 + 8, c01);
    _mm256_storeu_ps(c + static_cast<size_t>(m0 + 1) * n + n0, c10);
    _mm256_storeu_ps(c + static_cast<size_t>(m0 + 1) * n + n0 + 8, c11);
    _mm256_storeu_ps(c + static_cast<size_t>(m0 + 2) * n + n0, c20);
    _mm256_storeu_ps(c + static_cast<size_t>(m0 + 2) * n + n0 + 8, c21);
    _mm256_storeu_ps(c + static_cast<size_t>(m0 + 3) * n + n0, c30);
    _mm256_storeu_ps(c + static_cast<size_t>(m0 + 3) * n + n0 + 8, c31);
}

float fp16_dot_avx2(const uint16_t* wp, const float* xp, int size) {
    __m256 vacc = _mm256_setzero_ps();
    for (int k = 0; k < size; k += 8) {
        __m128i wh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + k));
        __m256 wf = _mm256_cvtph_ps(wh);
        __m256 xf = _mm256_loadu_ps(xp + k);
        vacc = _mm256_fmadd_ps(wf, xf, vacc);
    }
    return horizontal_sum(vacc);
}

float q8_float_dot_avx2(const int8_t* weights, const uint16_t* scales, const float* input, int blocks) {
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const auto* qblk = weights + b * 32;
        const auto* xblk = input + b * 32;
        __m256 vacc = _mm256_setzero_ps();
        for (int k = 0; k < 32; k += 8) {
            __m128i qi8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qblk + k));
            __m256i qi32 = _mm256_cvtepi8_epi32(qi8);
            __m256 qf = _mm256_cvtepi32_ps(qi32);
            vacc = _mm256_fmadd_ps(qf, _mm256_loadu_ps(xblk + k), vacc);
        }
        sum += half_to_float(scales[b]) * horizontal_sum(vacc);
    }
    return sum;
}

float q4_float_dot_avx2(const uint8_t* weights, const uint16_t* scales, const float* input, int blocks) {
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const auto* qblk = weights + b * 16;
        const auto* xblk = input + b * 32;
        const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qblk));
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m128i off8 = _mm_set1_epi8(8);
        const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(raw16, mask0f), off8);
        const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f), off8);
        const __m256 lo_f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
        const __m256 lo_f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
        const __m256 hi_f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
        const __m256 hi_f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));
        __m256 vacc = _mm256_fmadd_ps(lo_f0, _mm256_loadu_ps(xblk), _mm256_setzero_ps());
        vacc = _mm256_fmadd_ps(lo_f1, _mm256_loadu_ps(xblk + 8), vacc);
        vacc = _mm256_fmadd_ps(hi_f0, _mm256_loadu_ps(xblk + 16), vacc);
        vacc = _mm256_fmadd_ps(hi_f1, _mm256_loadu_ps(xblk + 24), vacc);
        sum += half_to_float(scales[b]) * horizontal_sum(vacc);
    }
    return sum;
}

} // namespace inferpeak::cpu
