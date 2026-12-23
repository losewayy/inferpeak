#include "inferpeak/backend.hpp"
#include "inferpeak/report.hpp"
#include "inferpeak/stats.hpp"
#include "calibration.hpp"
#include "ggml_geometry.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <cublasLt.h>

#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <type_traits>
#include <vector>

namespace inferpeak {
namespace {

using Clock = std::chrono::steady_clock;

std::string format_bytes_label(uint64_t b) {
    if (b >= 1024ULL * 1024ULL) return std::to_string(b / (1024ULL * 1024ULL)) + "MB";
    return std::to_string(b / 1024ULL) + "KB";
}

// ---------- Kernels ----------

__global__ void noop_kernel(volatile int* sink, int flag) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && flag == 0x7FFFFFFF) {
        *sink = 1;
    }
}

__global__ void vram_copy_vec4_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_vec4, uint32_t pattern) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_vec4; i += stride) {
        uint4 v = src[i];
        v.x ^= pattern;
        dst[i] = v;
    }
}

template <bool PerSm>
__global__ void cache_ladder_kernel(const uint4* __restrict__ src, uint32_t* __restrict__ sink,
                                   size_t ws_vec4, uint32_t repeats) {
    size_t start = PerSm ? threadIdx.x : blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = PerSm ? blockDim.x : gridDim.x * blockDim.x;
    uint4 acc{0, 0, 0, 0};
    for (uint32_t r = 0; r < repeats; ++r) {
        for (size_t i = start; i < ws_vec4; i += stride) {
            uint4 v;
            if constexpr (PerSm) {
                asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src + i));
            } else {
                asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src + i));
            }
            acc.x ^= v.x;
            acc.y ^= v.y;
            acc.z ^= v.z;
            acc.w ^= v.w;
        }
    }
    if (threadIdx.x == 0) sink[blockIdx.x] = acc.x ^ acc.y ^ acc.z ^ acc.w;
}

// Fallback tiled FP32 GEMM when cublasLt is unavailable
__global__ void gemm_fp32_tiled_kernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];
    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < K; t += 16) {
        As[threadIdx.y][threadIdx.x] = (row < M && t + threadIdx.x < K) ? A[row * K + t + threadIdx.x] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (t + threadIdx.y < K && col < N) ? B[(t + threadIdx.y) * N + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) acc = fmaf(As[threadIdx.y][k], Bs[k][threadIdx.x], acc);
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}

// Fallback WMMA FP16 Tensor Core GEMM
__global__ void gemm_fp16_wmma_kernel(const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C, int M, int N, int K) {
    using namespace nvcuda;
    int warpM = (blockIdx.y * blockDim.y + threadIdx.y);
    int warpN = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int row = warpM * 16;
    int col = warpN * 16;
    if (row >= M || col >= N) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a_frag, A + row * K + k, K);
        wmma::load_matrix_sync(b_frag, B + k * N + col, N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    wmma::fragment<wmma::accumulator, 16, 16, 16, half> out_frag;
    for (int i = 0; i < c_frag.num_elements; ++i) out_frag.x[i] = __float2half(c_frag.x[i]);
    wmma::store_matrix_sync(C + row * N + col, out_frag, N, wmma::mem_row_major);
}

// Decode GEMV (M=1..8): FP16 (half2 coalesced), Q8_0 (34B/32-elem block), Q4_0 (18B/32-elem block)
struct __align__(2) BlockQ8_0 {
    half d;
    int8_t qs[ggml_type(8).block];
};

struct __align__(2) BlockQ4_0 {
    half d;
    uint8_t qs[ggml_type(2).block / 2];
};

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

struct BlockQ8Activation {
    half d;
    half sum;
    int qs[8];
};
static_assert(sizeof(BlockQ4_0) == ggml_type(2).bytes && sizeof(BlockQ8_0) == ggml_type(8).bytes);
static_assert(sizeof(BlockQ8Activation) == ggml_type(9).bytes);

__device__ __forceinline__ int signed_q4_bytes(uint32_t nibbles) {
    // Extend each (nibble - 8) to a signed byte without borrowing between bytes.
    return (nibbles & 0x07070707u) | (((nibbles & 0x08080808u) * 31u) ^ 0xf8f8f8f8u);
}

template <bool Q4, int Rows, int Batch>
__global__ void gemv_dp4a_kernel(const void* __restrict__ weights, const BlockQ8Activation* __restrict__ x,
                                 float* __restrict__ y, int n, int blocks_k) {
    using Block = std::conditional_t<Q4, BlockQ4_0, BlockQ8_0>;
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * Rows;
    const int token = blockIdx.y * Batch;
    const int chunk = lane % 4;
    const auto* w_row = static_cast<const Block*>(weights) + static_cast<size_t>(row) * blocks_k;
    float acc[Rows][Batch]{};
    for (int block = lane / 4; block < blocks_k; block += 8) {
        int x_lo[Batch], x_hi[Batch];
        float x_scale[Batch];
        #pragma unroll
        for (int m = 0; m < Batch; ++m) {
            const auto& xb = x[(token + m) * blocks_k + block];
            x_lo[m] = xb.qs[chunk];
            x_hi[m] = xb.qs[chunk + 4];
            x_scale[m] = __half2float(xb.d);
        }
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const auto& wb = w_row[r * blocks_k + block];
            int w_lo, w_hi;
            memcpy(&w_lo, wb.qs + 4 * chunk, sizeof(w_lo));
            if constexpr (Q4) {
                w_hi = signed_q4_bytes((static_cast<uint32_t>(w_lo) >> 4) & 0x0f0f0f0fu);
                w_lo = signed_q4_bytes(static_cast<uint32_t>(w_lo) & 0x0f0f0f0fu);
            } else {
                memcpy(&w_hi, wb.qs + 16 + 4 * chunk, sizeof(w_hi));
            }
            const float wd = __half2float(wb.d);
            #pragma unroll
            for (int m = 0; m < Batch; ++m) {
                const int dot = __dp4a(w_hi, x_hi[m], __dp4a(w_lo, x_lo[m], 0));
                acc[r][m] += wd * x_scale[m] * dot;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        #pragma unroll
        for (int m = 0; m < Batch; ++m) {
            const float sum = warp_reduce_sum(acc[r][m]);
            if (lane == 0) y[(token + m) * n + row + r] = sum;
        }
    }
}

// Stage one quantization block in FP16 for WMMA. Both paths read the same Q4/Q8 inputs.
template <int TileM, int TileN>
__global__ void calibration_gemm_kernel(const BlockQ4_0* w, const BlockQ8Activation* x, float* y,
                                        int m, int n, int blocks_k) {
    using namespace nvcuda::wmma;
    constexpr int warp_tiles = (TileM / 16) * (TileN / 16);
    constexpr int warps = warp_tiles < 8 ? warp_tiles : 8;
    constexpr int stride = 32;
    __shared__ __align__(32) half a[TileM][stride], b[TileN][stride];
    const int row = blockIdx.y * TileM;
    const int col = blockIdx.x * TileN;
    const int warp = threadIdx.x / 32;
    fragment<accumulator, 16, 16, 16, float> accum[warp_tiles / warps];

    #pragma unroll
    for (auto& acc : accum) fill_fragment(acc, 0.0f);
    for (int block = 0; block < blocks_k; ++block) {
        for (int i = threadIdx.x; i < TileM * stride; i += blockDim.x) {
            const int r = i / stride, k = i % stride;
            const auto& xb = x[(row + r) * blocks_k + block];
            const int q = static_cast<int8_t>(static_cast<uint32_t>(xb.qs[k / 4]) >> (8 * (k % 4)));
            a[r][k] = __float2half(row + r < m ? __half2float(xb.d) * q : 0.0f);
        }
        for (int i = threadIdx.x; i < TileN * stride; i += blockDim.x) {
            const int c = i / stride, k = i % stride;
            const auto& wb = w[(col + c) * blocks_k + block];
            const int q = ((wb.qs[k % 16] >> (4 * (k / 16))) & 15) - 8;
            b[c][k] = __float2half(__half2float(wb.d) * q);
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < warp_tiles / warps; ++i) {
            const int tile = warp + i * warps;
            const int r = 16 * (tile / (TileN / 16));
            const int c = 16 * (tile % (TileN / 16));
            #pragma unroll
            for (int k = 0; k < stride; k += 16) {
                fragment<matrix_a, 16, 16, 16, half, row_major> af;
                fragment<matrix_b, 16, 16, 16, half, col_major> bf;
                load_matrix_sync(af, &a[r][k], stride);
                load_matrix_sync(bf, &b[c][k], stride);
                mma_sync(accum[i], af, bf, accum[i]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < warp_tiles / warps; ++i) {
        const int tile = warp + i * warps;
        const int r = row + 16 * (tile / (TileN / 16));
        const int c = col + 16 * (tile % (TileN / 16));
        // The crossover allocates a full 16-row tile and times the padded store.
        store_matrix_sync(y + r * n + c, accum[i], n, mem_row_major);
    }
}

__global__ void init_calibration_inputs(BlockQ4_0* q4, BlockQ8_0* q8, BlockQ8Activation* x,
                                        int weight_blocks, int activation_blocks) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < weight_blocks) {
        q4[i].d = __float2half(0.125f);
        q8[i].d = __float2half(0.0625f);
        for (int j = 0; j < 16; ++j) {
            q4[i].qs[j] = static_cast<uint8_t>(i * 11 + j * 37);
            q8[i].qs[j] = static_cast<int8_t>((i + j * 13) % 127 - 63);
            q8[i].qs[j + 16] = static_cast<int8_t>((i + j * 17) % 127 - 63);
        }
    }
    if (i < activation_blocks) {
        x[i].d = __float2half(0.03125f);
        for (int j = 0; j < 8; ++j) x[i].qs[j] = 0x07030501u ^ ((i + j * 11) * 0x010101u);
    }
}

template <int M_BATCH>
__global__ void gemv_fp16_kernel(const half2* __restrict__ W, const half2* __restrict__ X, float* __restrict__ Y, int N, int K) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N) return;

    int k2 = K >> 1;
    const half2* w_row = W + static_cast<size_t>(warp_id) * k2;
    float acc[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    for (int i = lane; i < k2; i += 32) {
        float2 wf = __half22float2(__ldg(w_row + i));
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            float2 xf = __half22float2(__ldg(X + static_cast<size_t>(m) * k2 + i));
            acc[m] += wf.x * xf.x + wf.y * xf.y;
        }
    }
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[static_cast<size_t>(m) * N + warp_id] = sum;
    }
}

template <int M_BATCH>
__global__ void gemv_q8_0_kernel(const BlockQ8_0* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int N, int K) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N) return;

    int n_blocks = K >> 5;
    const BlockQ8_0* w_row = W + static_cast<size_t>(warp_id) * n_blocks;
    float acc[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        float d = __half2float(w_row[b].d);
        float q = static_cast<float>(w_row[b].qs[lane]);
        float w = d * q;
        int k_idx = (b << 5) + lane;
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            acc[m] += w * __ldg(X + static_cast<size_t>(m) * K + k_idx);
        }
    }
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[static_cast<size_t>(m) * N + warp_id] = sum;
    }
}

template <int M_BATCH>
__global__ void gemv_q4_0_kernel(const BlockQ4_0* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int N, int K) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N) return;

    int n_blocks = K >> 5;
    const BlockQ4_0* w_row = W + static_cast<size_t>(warp_id) * n_blocks;
    float acc[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    // 16 bytes per block -> 2 lanes read same byte or 16 threads handle 2 elements
    int byte_idx = lane & 15;
    int hi_nibble = lane >> 4;
    for (int b = 0; b < n_blocks; ++b) {
        float d = __half2float(w_row[b].d);
        uint8_t raw = w_row[b].qs[byte_idx];
        int q = hi_nibble ? static_cast<int>(raw >> 4) - 8 : static_cast<int>(raw & 0x0Fu) - 8;
        float w = d * static_cast<float>(q);
        int k_idx = (b << 5) + lane;
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            acc[m] += w * __ldg(X + static_cast<size_t>(m) * K + k_idx);
        }
    }
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[static_cast<size_t>(m) * N + warp_id] = sum;
    }
}

// Suite E: GQA KV-cache scan decode (1 block per Q head, 256 threads = 8 warps splitting seq_len, zero inner barriers)
__global__ void gqa_kv_scan_kernel(const float* __restrict__ Q, const half2* __restrict__ K_cache, const half2* __restrict__ V_cache,
                                   float* __restrict__ Out, int seq_len, int n_q_heads, int n_kv_heads, int head_dim) {
    int qh = blockIdx.x;
    int tid = threadIdx.x;
    if (qh >= n_q_heads) return;

    // head_dim = 128 -> 64 half2 elements; each warp (32 lanes) handles 2 half2 (4 floats) per lane!
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int kvh = qh / (n_q_heads / n_kv_heads);
    int half_d = head_dim >> 1;
    size_t kv_base = static_cast<size_t>(kvh) * seq_len * half_d;

    float q0x = 0.0f, q0y = 0.0f, q1x = 0.0f, q1y = 0.0f;
    if (lane * 2 + 1 < head_dim) {
        q0x = Q[qh * head_dim + lane * 2];
        q0y = Q[qh * head_dim + lane * 2 + 1];
    }
    if ((lane + 32) * 2 + 1 < head_dim) {
        q1x = Q[qh * head_dim + (lane + 32) * 2];
        q1y = Q[qh * head_dim + (lane + 32) * 2 + 1];
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0x = 0.0f, acc0y = 0.0f, acc1x = 0.0f, acc1y = 0.0f;

    for (int s = warp_id; s < seq_len; s += 8) {
        size_t off = kv_base + static_cast<size_t>(s) * half_d;
        float2 k0 = __half22float2(__ldg(K_cache + off + lane));
        float2 k1 = __half22float2(__ldg(K_cache + off + lane + 32));
        float dot_val = k0.x * q0x + k0.y * q0y + k1.x * q1x + k1.y * q1y;
        float score = warp_reduce_sum(dot_val) * 0.0883883476f;
        score = __shfl_sync(0xFFFFFFFFu, score, 0);

        float new_m = fmaxf(m_max, score);
        float alpha = expf(m_max - new_m);
        float p = expf(score - new_m);
        l_sum = l_sum * alpha + p;

        float2 v0 = __half22float2(__ldg(V_cache + off + lane));
        float2 v1 = __half22float2(__ldg(V_cache + off + lane + 32));
        acc0x = acc0x * alpha + p * v0.x;
        acc0y = acc0y * alpha + p * v0.y;
        acc1x = acc1x * alpha + p * v1.x;
        acc1y = acc1y * alpha + p * v1.y;
        m_max = new_m;
    }

    __shared__ float smem_m[8];
    __shared__ float smem_l[8];
    __shared__ float smem_o[8][128];
    if (lane == 0) {
        smem_m[warp_id] = m_max;
        smem_l[warp_id] = l_sum;
    }
    smem_o[warp_id][lane * 2] = acc0x;
    smem_o[warp_id][lane * 2 + 1] = acc0y;
    smem_o[warp_id][(lane + 32) * 2] = acc1x;
    smem_o[warp_id][(lane + 32) * 2 + 1] = acc1y;
    __syncthreads();

    if (tid < head_dim) {
        float g_m = -1e30f;
        for (int w = 0; w < 8; ++w) g_m = fmaxf(g_m, smem_m[w]);
        float g_l = 0.0f;
        float g_o = 0.0f;
        for (int w = 0; w < 8; ++w) {
            float scale = expf(smem_m[w] - g_m);
            g_l += smem_l[w] * scale;
            g_o += smem_o[w][tid] * scale;
        }
        Out[qh * head_dim + tid] = g_o / fmaxf(g_l, 1e-6f);
    }
}

// Suite E: GatedDeltaNet recurrent state update (1 block per head, 128 threads for Dv=128)
__global__ void gated_deltanet_step_kernel(float* __restrict__ S, const float* __restrict__ QKV, float* __restrict__ Out,
                                           int n_heads, int head_dim, float decay, float beta) {
    int h = blockIdx.x;
    int j = threadIdx.x;
    if (h >= n_heads || j >= head_dim) return;

    __shared__ float smem_k[128];
    __shared__ float smem_q[128];
    smem_q[j] = QKV[h * head_dim + j];
    smem_k[j] = QKV[n_heads * head_dim + h * head_dim + j];
    float vj = QKV[2 * n_heads * head_dim + h * head_dim + j];
    __syncthreads();

    float* S_h = S + static_cast<size_t>(h) * head_dim * head_dim;
    float sk = 0.0f;
    for (int i = 0; i < head_dim; ++i) {
        sk += S_h[i * head_dim + j] * smem_k[i];
    }
    float delta = beta * (vj - decay * sk);
    float oq = 0.0f;
    for (int i = 0; i < head_dim; ++i) {
        float s_new = decay * S_h[i * head_dim + j] + smem_k[i] * delta;
        S_h[i * head_dim + j] = s_new;
        oq += s_new * smem_q[i];
    }
    Out[h * head_dim + j] = oq;
}

// ---------- Dynamic cublasLt loader ----------
struct CublasLtDyn {
    bool ok = false;
    cublasStatus_t init_status = CUBLAS_STATUS_NOT_SUPPORTED;
#ifdef _WIN32
    HMODULE mod = nullptr;
#endif
    cublasLtHandle_t handle = nullptr;
    decltype(&cublasLtCreate) create = nullptr;
    decltype(&cublasLtDestroy) destroy = nullptr;
    decltype(&cublasLtMatmulDescCreate) matmul_desc_create = nullptr;
    decltype(&cublasLtMatmulDescSetAttribute) matmul_desc_set = nullptr;
    decltype(&cublasLtMatmulDescDestroy) matmul_desc_destroy = nullptr;
    decltype(&cublasLtMatrixLayoutCreate) layout_create = nullptr;
    decltype(&cublasLtMatrixLayoutDestroy) layout_destroy = nullptr;
    decltype(&cublasLtMatmulPreferenceCreate) pref_create = nullptr;
    decltype(&cublasLtMatmulPreferenceDestroy) pref_destroy = nullptr;
    decltype(&cublasLtMatmulPreferenceSetAttribute) pref_set = nullptr;
    decltype(&cublasLtMatmulAlgoGetHeuristic) get_heuristic = nullptr;
    decltype(&cublasLtMatmulAlgoCapGetAttribute) algo_cap_get = nullptr;
    decltype(&cublasLtMatmul) matmul = nullptr;

    void init() {
#ifdef _WIN32
        const auto dll = "cublasLt64_" + std::to_string(CUDART_VERSION / 1000) + ".dll";
        mod = LoadLibraryA(dll.c_str());
        if (!mod) {
            char cuda_path[MAX_PATH] = {};
            const auto length = GetEnvironmentVariableA("CUDA_PATH", cuda_path, MAX_PATH);
            if (length > 0 && length < MAX_PATH) {
                std::string p1 = std::string(cuda_path) + "\\bin\\x64\\" + dll;
                mod = LoadLibraryA(p1.c_str());
                if (!mod) {
                    std::string p2 = std::string(cuda_path) + "\\bin\\" + dll;
                    mod = LoadLibraryA(p2.c_str());
                }
            }
        }
        if (!mod) return;
        create = reinterpret_cast<decltype(create)>(GetProcAddress(mod, "cublasLtCreate"));
        destroy = reinterpret_cast<decltype(destroy)>(GetProcAddress(mod, "cublasLtDestroy"));
        matmul_desc_create = reinterpret_cast<decltype(matmul_desc_create)>(GetProcAddress(mod, "cublasLtMatmulDescCreate"));
        matmul_desc_set = reinterpret_cast<decltype(matmul_desc_set)>(GetProcAddress(mod, "cublasLtMatmulDescSetAttribute"));
        matmul_desc_destroy = reinterpret_cast<decltype(matmul_desc_destroy)>(GetProcAddress(mod, "cublasLtMatmulDescDestroy"));
        layout_create = reinterpret_cast<decltype(layout_create)>(GetProcAddress(mod, "cublasLtMatrixLayoutCreate"));
        layout_destroy = reinterpret_cast<decltype(layout_destroy)>(GetProcAddress(mod, "cublasLtMatrixLayoutDestroy"));
        pref_create = reinterpret_cast<decltype(pref_create)>(GetProcAddress(mod, "cublasLtMatmulPreferenceCreate"));
        pref_destroy = reinterpret_cast<decltype(pref_destroy)>(GetProcAddress(mod, "cublasLtMatmulPreferenceDestroy"));
        pref_set = reinterpret_cast<decltype(pref_set)>(GetProcAddress(mod, "cublasLtMatmulPreferenceSetAttribute"));
        get_heuristic = reinterpret_cast<decltype(get_heuristic)>(GetProcAddress(mod, "cublasLtMatmulAlgoGetHeuristic"));
        algo_cap_get = reinterpret_cast<decltype(algo_cap_get)>(GetProcAddress(mod, "cublasLtMatmulAlgoCapGetAttribute"));
        matmul = reinterpret_cast<decltype(matmul)>(GetProcAddress(mod, "cublasLtMatmul"));
#else
        create = &cublasLtCreate;
        destroy = &cublasLtDestroy;
        matmul_desc_create = &cublasLtMatmulDescCreate;
        matmul_desc_set = &cublasLtMatmulDescSetAttribute;
        matmul_desc_destroy = &cublasLtMatmulDescDestroy;
        layout_create = &cublasLtMatrixLayoutCreate;
        layout_destroy = &cublasLtMatrixLayoutDestroy;
        pref_create = &cublasLtMatmulPreferenceCreate;
        pref_destroy = &cublasLtMatmulPreferenceDestroy;
        pref_set = &cublasLtMatmulPreferenceSetAttribute;
        get_heuristic = &cublasLtMatmulAlgoGetHeuristic;
        algo_cap_get = &cublasLtMatmulAlgoCapGetAttribute;
        matmul = &cublasLtMatmul;
#endif
        if (!create || !destroy || !matmul_desc_create || !matmul_desc_set || !matmul_desc_destroy ||
            !layout_create || !layout_destroy || !pref_create || !pref_destroy || !pref_set ||
            !get_heuristic || !algo_cap_get || !matmul) return;
        init_status = create(&handle);
        if (init_status == CUBLAS_STATUS_SUCCESS) {
            ok = true;
        }
    }

    ~CublasLtDyn() {
        if (ok && handle && destroy) destroy(handle);
#ifdef _WIN32
        if (mod) FreeLibrary(mod);
#endif
    }
};

struct CudaBuffer {
    void* data = nullptr;

    CudaBuffer() = default;
    CudaBuffer(const CudaBuffer&) = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;
    ~CudaBuffer() { reset(); }
    void reset() {
        if (data) cudaFree(data);
        data = nullptr;
    }

    cudaError_t try_allocate(size_t bytes) { return cudaMalloc(&data, bytes); }
    bool allocate(size_t bytes) { return try_allocate(bytes) == cudaSuccess; }
    bool fill(size_t bytes, cudaStream_t stream, int pattern = 1) {
        return allocate(bytes) && cudaMemsetAsync(data, pattern, bytes, stream) == cudaSuccess;
    }
};

bool algorithm_unavailable(cublasStatus_t status) {
    return status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH;
}

class TensorCoreMatmul {
public:
    explicit TensorCoreMatmul(const CublasLtDyn& api) : lt(api) {}
    TensorCoreMatmul(const TensorCoreMatmul&) = delete;
    TensorCoreMatmul& operator=(const TensorCoreMatmul&) = delete;

    ~TensorCoreMatmul() {
        if (pref) lt.pref_destroy(pref);
        if (c) lt.layout_destroy(c);
        if (b) lt.layout_destroy(b);
        if (a) lt.layout_destroy(a);
        if (op) lt.matmul_desc_destroy(op);
    }

    cublasStatus_t prepare(int m, int n, int k, bool int8, size_t workspace_bytes) {
        return prepare(m, n, k, int8 ? CUDA_R_8I : CUDA_R_16F, int8 ? CUDA_R_32I : CUDA_R_32F,
                       int8 ? CUBLAS_COMPUTE_32I : CUBLAS_COMPUTE_32F, int8 ? CUDA_R_32I : CUDA_R_32F,
                       workspace_bytes, int8 ? CUBLASLT_NUMERICAL_IMPL_FLAGS_IMMA : CUBLASLT_NUMERICAL_IMPL_FLAGS_HMMA);
    }

    cublasStatus_t prepare(int m, int n, int k, cudaDataType_t input, cudaDataType_t output,
                           cublasComputeType_t compute, cudaDataType_t scale, size_t workspace_bytes,
                           uint64_t required = 0, const void* scale_a = nullptr, const void* scale_b = nullptr,
                           bool collect_candidates = false) {
        if (!lt.ok) return lt.init_status;
        integer = scale == CUDA_R_32I;
        const cublasOperation_t transpose = CUBLAS_OP_T;
        // W[N,K] and X[M,K] are row-major. Compute Y^T = W * X^T with TN operands.
        cublasStatus_t status = lt.matmul_desc_create(&op, compute, scale);
        const auto set = [&](cublasLtMatmulDescAttributes_t key, const auto& value) {
            if (status == CUBLAS_STATUS_SUCCESS) status = lt.matmul_desc_set(op, key, &value, sizeof(value));
        };
        set(CUBLASLT_MATMUL_DESC_TRANSA, transpose);
        if (scale_a && scale_b) {
            set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, scale_a);
            set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, scale_b);
#if CUDART_VERSION >= 12080
            if (input == CUDA_R_4F_E2M1) {
                set(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
                set(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
            }
#endif
        }
        if (status == CUBLAS_STATUS_SUCCESS) status = lt.layout_create(&a, input, k, n, k);
        if (status == CUBLAS_STATUS_SUCCESS) status = lt.layout_create(&b, input, k, m, k);
        if (status == CUBLAS_STATUS_SUCCESS) status = lt.layout_create(&c, output, n, m, n);
        if (status == CUBLAS_STATUS_SUCCESS) status = lt.pref_create(&pref);
        if (status == CUBLAS_STATUS_SUCCESS) {
            status = lt.pref_set(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes));
        }
        if (status != CUBLAS_STATUS_SUCCESS) return status;

        std::array<cublasLtMatmulHeuristicResult_t, 16> results{};
        int count = 0;
        status = lt.get_heuristic(lt.handle, op, a, b, c, c, pref, static_cast<int>(results.size()),
                                  results.data(), &count);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        auto unavailable = CUBLAS_STATUS_NOT_SUPPORTED;
        for (int i = 0; i < count; ++i) {
            if (results[i].state != CUBLAS_STATUS_SUCCESS) {
                if (!algorithm_unavailable(results[i].state)) unavailable = results[i].state;
                continue;
            }
            uint64_t flags = 0;
            const auto capabilities = lt.algo_cap_get(&results[i].algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
                                                       &flags, sizeof(flags), nullptr);
            if (capabilities != CUBLAS_STATUS_SUCCESS && required) {
                if (!algorithm_unavailable(capabilities)) unavailable = capabilities;
                continue;
            }
            if (required && !(flags & required)) continue;
            Candidate candidate{results[i].algo, results[i].workspaceSize, flags};
            if (candidates.empty()) select(candidate);
            if (!collect_candidates) return CUBLAS_STATUS_SUCCESS;
            candidates.push_back(candidate);
        }
        return candidates.empty() ? unavailable : CUBLAS_STATUS_SUCCESS;
    }

    struct Candidate {
        cublasLtMatmulAlgo_t algo;
        size_t workspace_size;
        uint64_t numerical_flags;
    };

    void select(const Candidate& candidate) { selected = candidate; }
    const std::vector<Candidate>& alternatives() const { return candidates; }
    bool uses_tensor_cores(uint64_t flags) const { return (selected.numerical_flags & flags) != 0; }

    bool run(const void* w, const void* x, void* y, void* workspace, cudaStream_t stream) const {
        const float one_f = 1.0f, zero_f = 0.0f;
        const int32_t one_i = 1, zero_i = 0;
        const void* alpha = integer ? static_cast<const void*>(&one_i) : &one_f;
        const void* beta = integer ? static_cast<const void*>(&zero_i) : &zero_f;
        return lt.matmul(lt.handle, op, alpha, w, a, x, b, beta, y, c, y, c, &selected.algo,
                         workspace, selected.workspace_size, stream) == CUBLAS_STATUS_SUCCESS;
    }

private:
    const CublasLtDyn& lt;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    Candidate selected{};
    std::vector<Candidate> candidates;
    bool integer = false;
};

template <typename Prepare, typename Launch>
std::optional<TimingStats> measure_cuda(const RunOptions& opts, cudaStream_t stream, cudaEvent_t start,
                                        cudaEvent_t stop, Prepare prepare, Launch launch) {
    std::vector<double> samples;
    for (int i = -opts.warmup_iters; i < opts.measured_iters; ++i) {
        if (i >= 0) prepare();
        float ms = 0.0f;
        if (cudaEventRecord(start, stream) != cudaSuccess || !launch() ||
            cudaEventRecord(stop, stream) != cudaSuccess || cudaEventSynchronize(stop) != cudaSuccess ||
            cudaEventElapsedTime(&ms, start, stop) != cudaSuccess || ms <= 0.0f) return std::nullopt;
        if (i >= 0) samples.push_back(ms * 1000.0);
    }
    return compute_timing_stats(samples, "us");
}

template <bool Q4>
bool launch_dp4a(const void* w, const void* x, void* y, int m, int n, int k, int warps, int rows,
                 cudaStream_t stream) {
    const int batch = std::min(m, 4);
    const dim3 grid(n / (warps * rows), m / batch);
    auto dispatch = [&]<int Rows, int Batch>() {
        gemv_dp4a_kernel<Q4, Rows, Batch><<<grid, warps * 32, 0, stream>>>(
            w, static_cast<const BlockQ8Activation*>(x), static_cast<float*>(y), n, k / 32);
    };
    auto dispatch_batch = [&]<int Rows>() {
        if (batch == 1) dispatch.template operator()<Rows, 1>();
        else if (batch == 2) dispatch.template operator()<Rows, 2>();
        else dispatch.template operator()<Rows, 4>();
    };
    if (rows == 1) dispatch_batch.template operator()<1>();
    else dispatch_batch.template operator()<2>();
    return cudaGetLastError() == cudaSuccess;
}

template <int TileM, int TileN>
bool launch_calibration_gemm(const void* w, const void* x, void* y, int m, cudaStream_t stream) {
    constexpr int n = kCalibrationWidth, blocks_k = kCalibrationWidth / 32;
    constexpr int threads = 32 * std::min(8, TileM * TileN / 256);
    const dim3 grid(n / TileN, (m + TileM - 1) / TileM);
    calibration_gemm_kernel<TileM, TileN><<<grid, threads, 0, stream>>>(
        static_cast<const BlockQ4_0*>(w), static_cast<const BlockQ8Activation*>(x),
        static_cast<float*>(y), m, n, blocks_k);
    return cudaGetLastError() == cudaSuccess;
}

template <typename Time>
void run_cuda_calibration(const DeviceInfo& device, int compute_major, cudaStream_t stream,
                          Time time_us, RunReport& report) {
    constexpr int width = kCalibrationWidth, blocks_k = width / 32, prefill_m = 128;
    constexpr size_t q4_row_bytes = blocks_k * sizeof(BlockQ4_0);
    constexpr int rows_per_grid_step = 8 * 2;
    // Keep the packed Q4 weights at least 1.5x the reported L2 size.
    const size_t min_weight_bytes = device.l2_cache_bytes + device.l2_cache_bytes / 2;
    const size_t step_bytes = rows_per_grid_step * q4_row_bytes;
    const int gemv_n = static_cast<int>(std::max<size_t>(
        24576, ((min_weight_bytes + step_bytes - 1) / step_bytes) * rows_per_grid_step));
    const int weight_blocks = gemv_n * blocks_k;
    const size_t flush_bytes = std::max<size_t>(64 * 1024 * 1024, 2 * device.l2_cache_bytes);
    CudaBuffer q4, q8, x, y, cache_flush;
    auto setup = calibration_entry(device, "setup", "inputs", "Initialize CUDA calibration inputs", "bytes", 1);
    if (compute_major < 7) {
        setup.status = "skip";
        setup.expected_skip = true;
        setup.notes = "Calibration requires CUDA Tensor Cores";
        report.benchmarks.push_back(std::move(setup));
        return;
    }
    if (!q4.allocate(weight_blocks * sizeof(BlockQ4_0)) || !q8.allocate(weight_blocks * sizeof(BlockQ8_0)) ||
        !x.allocate(prefill_m * blocks_k * sizeof(BlockQ8Activation)) ||
        !y.allocate(std::max(prefill_m * width, gemv_n) * sizeof(float)) || !cache_flush.allocate(flush_bytes)) {
        setup.status = "fail";
        setup.notes = "Could not allocate CUDA calibration buffers";
        report.benchmarks.push_back(std::move(setup));
        return;
    }
    init_calibration_inputs<<<weight_blocks / 256, 256, 0, stream>>>(
        static_cast<BlockQ4_0*>(q4.data), static_cast<BlockQ8_0*>(q8.data),
        static_cast<BlockQ8Activation*>(x.data), weight_blocks, prefill_m * blocks_k);

    struct Layout { int warps, rows; };
    constexpr Layout layouts[] = {{4, 1}, {4, 2}, {8, 1}, {8, 2}};
    for (const bool use_q4 : {true, false}) {
        std::vector<BenchmarkEntry> race;
        for (const auto [warps, rows] : layouts) {
            auto e = calibration_entry(device, use_q4 ? kCudaGemvLayoutProbe : "gemv_layout_q8_cold",
                                       "w" + std::to_string(warps) + ".r" + std::to_string(rows),
                                       "CUDA quantized GEMV layout", use_q4 ? "q4_0_dp4a" : "q8_0_dp4a", 1);
            e.shape["warps"] = warps;
            e.shape["rows_per_warp"] = rows;
            e.shape["N"] = gemv_n;
            e.shape["weight_bytes"] = weight_blocks * (use_q4 ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0));
            e.shape["l2_flush_bytes"] = flush_bytes;
            race.push_back(std::move(e));
        }
        measure_race(race, [&](size_t i) {
            const auto [warps, rows] = layouts[i];
            if (cudaMemsetAsync(cache_flush.data, 0x5a, flush_bytes, stream) != cudaSuccess) return -1.0;
            return time_us([&]() {
                return use_q4 ? launch_dp4a<true>(q4.data, x.data, y.data, 1, gemv_n, width, warps, rows, stream)
                              : launch_dp4a<false>(q8.data, x.data, y.data, 1, gemv_n, width, warps, rows, stream);
            });
        });
        const double bytes = weight_blocks * (use_q4 ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0)) +
                             blocks_k * sizeof(BlockQ8Activation) + gemv_n * sizeof(float);
        for (auto& e : race) {
            if (has_valid_measurement(e)) {
                e.metrics.achieved_bandwidth_gbps = bytes / (e.timing->median * 1000.0);
                // M=1 layout race is memory-bound; leave achieved_tflops unset so
                // measured_dp4a_tops reflects compute/crossover probes or is omitted.
                e.notes = "L2 flush outside the timed region; effective packed input and output bandwidth";
            }
            report.benchmarks.push_back(std::move(e));
        }
    }
    q8.reset();
    cache_flush.reset();
    const auto* best = select_calibration_winner(report, device, kCudaGemvLayoutProbe);
    const int warps = best ? static_cast<int>(best->shape.at("warps")) : 0;
    const int rows = best ? static_cast<int>(best->shape.at("rows_per_warp")) : 0;

    using Launch = bool (*)(const void*, const void*, void*, int, cudaStream_t);
    struct Tile { int m, n; Launch launch; };
    constexpr Tile tiles[] = {
        {64, 64, launch_calibration_gemm<64, 64>}, {64, 128, launch_calibration_gemm<64, 128>},
        {128, 64, launch_calibration_gemm<128, 64>}, {128, 128, launch_calibration_gemm<128, 128>},
    };
    std::vector<BenchmarkEntry> prefill;
    for (const auto& tile : tiles) {
        auto e = calibration_entry(device, "fp16_wmma_tile", std::to_string(tile.m) + "x" + std::to_string(tile.n),
                                   "CUDA FP16 WMMA prefill tile", "q4_0_wmma", prefill_m);
        e.shape["tile_m"] = tile.m;
        e.shape["tile_n"] = tile.n;
        prefill.push_back(std::move(e));
    }
    measure_race(prefill, [&](size_t i) {
        return time_us([&]() { return tiles[i].launch(q4.data, x.data, y.data, prefill_m, stream); });
    });
    for (auto& e : prefill) {
        if (has_valid_measurement(e)) e.metrics.achieved_tflops = 2.0 * prefill_m * width * width / (e.timing->median * 1e6);
        report.benchmarks.push_back(std::move(e));
    }

    if (!warps) return;
    for (const int m : kCrossoverRows) {
        const auto suffix = "m" + std::to_string(m);
        std::array pair{
            calibration_entry(device, "crossover_gemv", suffix, "CUDA batched Q4 GEMV", "q4_0_dp4a", m),
            calibration_entry(device, "crossover_gemm", suffix, "CUDA tiled Q4 GEMM", "q4_0_wmma", m),
        };
        pair[0].shape["warps"] = warps;
        pair[0].shape["rows_per_warp"] = rows;
        pair[1].shape["tile_m"] = 16;
        pair[1].shape["tile_n"] = 64;
        measure_race(pair, [&](size_t i) {
            return time_us([&]() {
                return i == 0 ? launch_dp4a<true>(q4.data, x.data, y.data, m, width, width, warps, rows, stream)
                              : launch_calibration_gemm<16, 64>(q4.data, x.data, y.data, m, stream);
            });
        });
        for (auto& e : pair) report.benchmarks.push_back(std::move(e));
    }
}

template <typename Flush>
void run_llm_suite(const RunOptions& opts, const DeviceInfo& device, const CublasLtDyn& lt, cudaStream_t stream,
                   cudaEvent_t start, cudaEvent_t stop, Flush flush, RunReport& report) {
    constexpr int n = 4096, k = 4096, max_m = 256;
    constexpr int largest_n = 151936, largest_k = 2048;
    constexpr size_t workspace_bytes = 16 * 1024 * 1024;
    CudaBuffer weights, x, y, workspace;
    const bool inputs_ready =
        weights.fill(static_cast<size_t>(largest_n) * (largest_k / 32) * sizeof(BlockQ8_0), stream) &&
        x.fill(max_m * k * sizeof(half), stream) && y.allocate(max_m * n * sizeof(float));
    const bool tc_ready = inputs_ready && workspace.allocate(workspace_bytes);
    const auto* best = select_calibration_winner(report, device, kCudaGemvLayoutProbe);
    const int best_warps = best ? static_cast<int>(best->shape.at("warps")) : 4;
    const int best_rows = best ? static_cast<int>(best->shape.at("rows_per_warp")) : 1;

    auto run = [&](const char* probe, const char* dtype, int m, int out, int inner, auto launch) {
        BenchmarkEntry e;
        e.id = "cuda" + std::to_string(device.index) + ".llm." + probe + "." + dtype + "." +
               std::to_string(m) + "x" + std::to_string(out) + "x" + std::to_string(inner);
        e.suite = to_string(SuiteKind::Llm);
        e.name = std::string(dtype) + " " + std::to_string(m) + "x" + std::to_string(out) + "x" + std::to_string(inner);
        e.backend = BackendKind::Cuda;
        e.device_index = device.index;
        e.dtype = dtype;
        e.shape = {{"M", m}, {"N", out}, {"K", inner}};
        e.metrics.extra_strings["probe"] = probe;
        e.timing = measure_cuda(opts, stream, start, stop, flush, launch);
        if (e.timing) {
            e.metrics.achieved_tflops = (2.0 * m * out * inner) / (e.timing->median * 1e6);
        } else {
            e.status = "fail";
            e.notes = "CUDA LLM allocation, execution or timing failed";
        }
        return e;
    };

    auto gemv = [&](const char* probe, auto quant, int m, int out, int inner, int warps, int rows) {
        using Quant = decltype(quant);
        constexpr bool q4 = Quant::value;
        const char* dtype = q4 ? "q4_0_dp4a" : "q8_0_dp4a";
        const int batch = std::min(m, 4);
        auto e = run(probe, dtype, m, out, inner, [&]() {
            return inputs_ready && launch_dp4a<q4>(weights.data, x.data, y.data, m, out, inner, warps, rows, stream);
        });
        e.shape["warps"] = warps;
        e.shape["rows_per_warp"] = rows;
        if (e.timing) {
            const double weight_bytes = static_cast<double>(out) * (inner / 32) *
                                        (q4 ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0));
            const double bytes = weight_bytes * (m / batch) +
                                 static_cast<double>(m) * ((inner / 32) * sizeof(BlockQ8Activation) + out * sizeof(float));
            e.metrics.achieved_bandwidth_gbps = bytes / (e.timing->median * 1000.0);
            e.metrics.arithmetic_intensity_flops_per_byte = 2.0 * m * out * inner / bytes;
            e.notes = "Prequantized Q8 activation; effective bytes, weight reuse within up to four tokens";
        }
        const double latency = e.timing ? e.timing->median : 0.0;
        report.benchmarks.push_back(std::move(e));
        return latency;
    };

    for (const auto [out, inner] : {std::pair{2048, 2048}, std::pair{6144, 2048}, std::pair{largest_n, largest_k},
                                    std::pair{n, k}, std::pair{14336, 4096}}) {
        gemv("sweep", std::true_type{}, 1, out, inner, 4, 1);
        gemv("sweep", std::false_type{}, 1, out, inner, 4, 1);
    }
    for (int m : {1, 2, 4, 8, 16, 32, 64, 128, 256}) {
        gemv("crossover", std::true_type{}, m, n, k, best_warps, best_rows);
        gemv("crossover", std::false_type{}, m, n, k, 4, 1);
        for (bool int8 : {false, true}) {
            TensorCoreMatmul matmul(lt);
            const auto prepared = tc_ready ? matmul.prepare(m, n, k, int8, workspace_bytes) : CUBLAS_STATUS_ALLOC_FAILED;
            auto e = run("crossover", int8 ? "int8_tc" : "fp16_tc", m, n, k, [&]() {
                return prepared == CUBLAS_STATUS_SUCCESS &&
                       matmul.run(weights.data, x.data, y.data, workspace.data, stream);
            });
            if (e.timing) {
                e.notes = "cublasLt Tensor Core, descriptors and heuristic excluded from timing";
                e.metrics.extra_strings["compute_path"] = "tensor_core";
            } else if (algorithm_unavailable(prepared)) {
                e.status = "skip";
                e.expected_skip = true;
                e.notes = "No supported cuBLASLt Tensor Core algorithm for this shape and dtype";
            } else if (prepared != CUBLAS_STATUS_SUCCESS) {
                e.notes = "CUDA LLM Tensor Core preparation failed (cuBLAS status " + std::to_string(prepared) + ")";
            }
            report.benchmarks.push_back(std::move(e));
        }
    }
}

} // namespace

std::vector<DeviceInfo> discover_cuda_devices() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return {};
    int drv_ver = 0, rt_ver = 0;
    cudaDriverGetVersion(&drv_ver);
    cudaRuntimeGetVersion(&rt_ver);

    std::vector<DeviceInfo> out;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, i) != cudaSuccess) continue;
        DeviceInfo d;
        d.index = i;
        d.name = p.name;
        d.backend = BackendKind::Cuda;
        d.vendor = "NVIDIA";
        d.device_uuid = format_device_uuid(p.uuid.bytes);
        char bus_id[32]{};
        if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), i) == cudaSuccess) d.pci_bus_id = bus_id;
        d.driver_version = std::to_string(drv_ver / 1000) + "." + std::to_string((drv_ver % 1000) / 10);
        d.runtime_version = "CUDA " + std::to_string(rt_ver / 1000) + "." + std::to_string((rt_ver % 1000) / 10);
        d.compute_capability = "sm_" + std::to_string(p.major * 10 + p.minor);
        d.l2_cache_bytes = static_cast<uint64_t>(p.l2CacheSize);
        d.shared_mem_per_sm_bytes = static_cast<uint64_t>(p.sharedMemPerMultiprocessor);
        d.vram_total_mb = static_cast<double>(p.totalGlobalMem) / (1024.0 * 1024.0);
        d.sm_count = p.multiProcessorCount;
        d.subgroup_size = p.warpSize;
        d.timestamp_supported = true;
        out.push_back(std::move(d));
    }
    return out;
}

static void run_cuda_cache_ladder(const DeviceInfo& device, cudaStream_t stream, cudaEvent_t start,
                                  cudaEvent_t stop, RunReport& report) {
    constexpr uint64_t kib = 1024;
    const uint64_t cold_bytes = cold_read_bytes(device.backend, device.l2_cache_bytes);
    std::vector<uint64_t> ladder{4, 16, 64, 256, 1024, 4096, 8192, 16384, 24576, 32768, 49152,
                                 65536, 98304, 131072, 262144, 524288};
    for (auto& bytes : ladder) bytes *= kib;
    ladder.push_back(cold_bytes);
    std::sort(ladder.begin(), ladder.end());
    ladder.erase(std::unique(ladder.begin(), ladder.end()), ladder.end());

    CudaBuffer src, sink;
    const unsigned sms = static_cast<unsigned>(device.sm_count);
    const unsigned blocks = 4 * sms;
    const auto capacity = allocate_probe_ladder(ladder, [&](uint64_t bytes) {
        const auto status = src.try_allocate(bytes);
        if (status == cudaSuccess) return ProbeAllocation::Ready;
        cudaGetLastError();
        return status == cudaErrorMemoryAllocation ? ProbeAllocation::MemoryLimit : ProbeAllocation::Failed;
    });
    const auto allocated_bytes = capacity.bytes;
    bool ready = allocated_bytes && sink.allocate(blocks * sizeof(uint32_t)) &&
                 cudaMemsetAsync(src.data, 1, allocated_bytes, stream) == cudaSuccess;
    if (ready) {
        // Let memory clocks ramp before recording the bandwidth plateau.
        const auto warm_until = Clock::now() + std::chrono::milliseconds(150);
        do {
            for (int i = 0; i < 8; ++i) {
                cache_ladder_kernel<false><<<blocks, 256, 0, stream>>>(
                    static_cast<const uint4*>(src.data), static_cast<uint32_t*>(sink.data),
                    allocated_bytes / sizeof(uint4), 1);
            }
            ready = cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(stream) == cudaSuccess;
        } while (ready && Clock::now() < warm_until);
    }
    RunOptions opts;
    opts.warmup_iters = kCalibrationWarmups;
    opts.measured_iters = kCalibrationSamples;
    bool have_cold_read = false;
    const auto sample = [&]<bool PerSm>(uint64_t bytes) {
        BenchmarkEntry e;
        e.id = "cuda" + std::to_string(device.index) + (PerSm ? ".cache.l1." : ".cache.read.") +
               format_bytes_label(bytes);
        e.suite = "cache";
        e.name = (PerSm ? "L1 cache ladder " : "Cache ladder ") + format_bytes_label(bytes);
        e.backend = BackendKind::Cuda;
        e.device_index = device.index;
        e.dtype = "uint4";
        e.shape["working_set_bytes"] = bytes;
        constexpr unsigned threads = 256;
        const unsigned grid = PerSm ? sms : blocks;
        const uint64_t bytes_per_pass = bytes * (PerSm ? grid : 1);
        const auto repeats = static_cast<uint32_t>(std::clamp<uint64_t>(
            (256 * kib * kib) / bytes_per_pass, 1, 4096));
        e.shape["passes"] = repeats;
        if (ready && bytes <= allocated_bytes) e.timing = measure_cuda(opts, stream, start, stop, [] {}, [&] {
            cache_ladder_kernel<PerSm><<<grid, threads, 0, stream>>>(
                static_cast<const uint4*>(src.data), static_cast<uint32_t*>(sink.data), bytes / sizeof(uint4), repeats);
            return cudaGetLastError() == cudaSuccess;
        });
        if (e.timing) {
            e.metrics.achieved_bandwidth_gbps = bytes_per_pass * repeats / (e.timing->median * 1000.0);
            e.metrics.bottleneck = BottleneckKind::BandwidthBound;
            if (!PerSm && bytes >= cold_bytes) have_cold_read = true;
        } else if (bytes > allocated_bytes) {
            mark_probe_unavailable(e, have_cold_read && capacity.memory_limited, "CUDA cache ladder working set allocation failed");
        } else {
            mark_probe_unavailable(e, false, "CUDA cache ladder setup, execution or timing failed");
        }
        report.benchmarks.push_back(std::move(e));
    };
    for (const auto bytes : ladder) sample.template operator()<false>(bytes);
    for (const uint64_t kb : {4, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 160, 192, 256}) {
        sample.template operator()<true>(kb * kib);
    }
}

static void run_cuda_transfers(const DeviceInfo& device, const RunOptions& options, cudaStream_t stream,
                               cudaStream_t stream2, cudaEvent_t start, cudaEvent_t stop, RunReport& report) {
    constexpr size_t kib = 1024, mib = kib * kib;
    const size_t cold = cold_read_bytes(device.backend, device.l2_cache_bytes);
    const bool full = options.suite_transfer;
    auto opts = options;
    if (!full) {
        opts.warmup_iters = kCalibrationWarmups;
        opts.measured_iters = kCalibrationSamples;
    }
    std::vector<size_t> sizes{4 * kib, 16 * mib, 64 * mib};
    if (full) {
        sizes = {4 * kib, 16 * kib, 64 * kib, 256 * kib, mib, 4 * mib, 16 * mib, 64 * mib, 256 * mib};
        if (!opts.quick) sizes.push_back(512 * mib);
    }

    enum class Transfer { Pinned, Pageable, Bidirectional, Device, ProfileDevice };
    const auto probe = [&](Transfer kind, const std::vector<size_t>& rungs) {
        const bool pinned = kind == Transfer::Pinned || kind == Transfer::Bidirectional;
        const bool pageable = kind == Transfer::Pageable;
        const bool two_devices = (!pinned && !pageable) || kind == Transfer::Bidirectional;
        const bool dedicated = kind == Transfer::ProfileDevice;
        CudaBuffer a, b;
        struct PinnedBuffer {
            void* data = nullptr;
            ~PinnedBuffer() { if (data) cudaFreeHost(data); }
        } host;
        std::vector<uint8_t> page;
        const auto room = allocate_probe_ladder(rungs, [&](size_t bytes) {
            auto allocation = a.try_allocate(bytes);
            if (allocation == cudaSuccess && two_devices) allocation = b.try_allocate(bytes);
            if (allocation == cudaSuccess && pinned) allocation = cudaMallocHost(&host.data, bytes);
            if (allocation == cudaSuccess && pageable) {
                try {
                    page.assign(bytes, 0x5A);
                } catch (const std::bad_alloc&) {
                    allocation = cudaErrorMemoryAllocation;
                }
            }
            if (allocation == cudaSuccess) return ProbeAllocation::Ready;
            a.reset();
            b.reset();
            cudaGetLastError();
            return allocation == cudaErrorMemoryAllocation ? ProbeAllocation::MemoryLimit : ProbeAllocation::Failed;
        });
        const auto capacity = room.bytes;
        if (host.data) std::memset(host.data, 0x5A, capacity);
        const bool initialized = capacity && cudaMemsetAsync(a.data, 1, capacity, stream) == cudaSuccess &&
            (!two_devices || cudaMemsetAsync(b.data, 2, capacity, stream) == cudaSuccess) &&
            cudaStreamSynchronize(stream) == cudaSuccess;
        for (const auto bytes : rungs) {
            const auto emit = [&](const char* suffix, const char* name, size_t traffic, auto launch) {
                BenchmarkEntry e;
                const auto label = format_bytes_label(bytes);
                e.id = "cuda" + std::to_string(device.index) + ".transfer." + suffix + "." + label;
                e.suite = "transfer";
                e.name = std::string(name) + " " + label;
                e.backend = BackendKind::Cuda;
                e.device_index = device.index;
                e.dtype = "bytes";
                e.shape["bytes"] = bytes;
                if (bytes > capacity) {
                    const bool optional = room.memory_limited && (capacity > 0 || dedicated);
                    mark_probe_unavailable(e, optional, "CUDA transfer buffer allocation failed");
                } else if (initialized) {
                    if (kind == Transfer::Bidirectional) {
                        std::vector<double> samples;
                        for (int it = -opts.warmup_iters; it < opts.measured_iters; ++it) {
                            const auto begin = Clock::now();
                            const bool ok = launch();
                            if (it >= 0) samples.push_back(ok
                                ? std::chrono::duration<double, std::micro>(Clock::now() - begin).count() : -1.0);
                        }
                        e.timing = compute_timing_stats(samples, "us");
                    } else {
                        e.timing = measure_cuda(opts, stream, start, stop, [] {}, launch);
                    }
                    if (has_valid_measurement(e)) {
                        e.metrics.achieved_bandwidth_gbps = traffic / (e.timing->median * 1000.0);
                        e.metrics.bottleneck = bytes < 256 * kib ? BottleneckKind::LaunchBound : BottleneckKind::BandwidthBound;
                        if (kind != Transfer::Bidirectional) e.metrics.extra_strings["timer_source"] = "cuda_event";
                    } else {
                        mark_probe_unavailable(e, false, "CUDA transfer execution or timing failed");
                    }
                } else {
                    mark_probe_unavailable(e, false, "CUDA transfer buffer initialization failed");
                }
                report.benchmarks.push_back(std::move(e));
            };
            if (kind == Transfer::Pinned || pageable) {
                void* cpu = pinned ? host.data : page.data();
                emit(pinned ? "pinned_h2d" : "pageable_h2d", pinned ? "Pinned H2D" : "Pageable H2D", bytes, [&] {
                    return cudaMemcpyAsync(a.data, cpu, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
                });
                emit(pinned ? "pinned_d2h" : "pageable_d2h", pinned ? "Pinned D2H" : "Pageable D2H", bytes, [&] {
                    return cudaMemcpyAsync(cpu, a.data, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess;
                });
            } else if (kind == Transfer::Bidirectional) {
                emit("bidir", "Bidir H2D+D2H", bytes, [&] {
                    const auto h2d = cudaMemcpyAsync(a.data, host.data, bytes / 2, cudaMemcpyHostToDevice, stream);
                    const auto d2h = cudaMemcpyAsync(static_cast<uint8_t*>(host.data) + bytes / 2, b.data,
                                                    bytes / 2, cudaMemcpyDeviceToHost, stream2);
                    const auto sync_h2d = cudaStreamSynchronize(stream);
                    const auto sync_d2h = cudaStreamSynchronize(stream2);
                    return h2d == cudaSuccess && d2h == cudaSuccess &&
                           sync_h2d == cudaSuccess && sync_d2h == cudaSuccess;
                });
            } else {
                emit(dedicated ? "vram_d2d.profile" : "vram_d2d",
                     dedicated ? "VRAM D2D profile" : "VRAM D2D", 2 * bytes, [&] {
                    vram_copy_vec4_kernel<<<256, 256, 0, stream>>>(static_cast<const uint4*>(a.data),
                                                                static_cast<uint4*>(b.data), bytes / 16, 0);
                    return cudaGetLastError() == cudaSuccess;
                });
            }
        }
    };
    probe(Transfer::Pinned, sizes);
    probe(Transfer::ProfileDevice, {cold});
    if (full) {
        probe(Transfer::Pageable, sizes);
        probe(Transfer::Bidirectional, sizes);
        probe(Transfer::Device, sizes);
    }
}

static void run_cuda_profile_gemm(const DeviceInfo& device, const CublasLtDyn& lt, cudaStream_t stream,
                                  cudaEvent_t start, cudaEvent_t stop, RunReport& report,
                                  bool probe_fp32 = true) {
    constexpr int n = 4096, k = 4096;
    constexpr size_t ws_bytes = 32 * 1024 * 1024;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device.index) != cudaSuccess) return;
    const int sm = prop.major * 10 + prop.minor;
    struct Config {
        const char* dtype;
        cudaDataType_t input, output;
        int bits, pattern, min_sm;
    };
    constexpr Config configs[] = {
        {"fp16", CUDA_R_16F, CUDA_R_16F, 16, 0x3a, 70},
        {"bf16", CUDA_R_16BF, CUDA_R_16BF, 16, 0x3f, 80},
#if CUDART_VERSION >= 11080
        {"fp8", CUDA_R_8F_E4M3, CUDA_R_16F, 8, 0x38, 89},
#endif
#if CUDART_VERSION >= 12080
        {"fp4", CUDA_R_4F_E2M1, CUDA_R_16F, 4, 0x22, 100},
#endif
        {"int8", CUDA_R_8I, CUDA_R_32I, 8, 1, 0},
        {"fp32", CUDA_R_32F, CUDA_R_32F, 32, 1, 0},
    };
    RunOptions opts;
    opts.warmup_iters = kCalibrationWarmups;
    opts.measured_iters = kCalibrationSamples;
    for (const auto& cfg : configs) {
        const std::string_view dtype = cfg.dtype;
        const bool fp32 = dtype == "fp32", int8 = dtype == "int8";
        if (fp32 && !probe_fp32) continue;
        const int m = fp32 || int8 ? 512 : 4096;
        const bool fp4 = dtype == "fp4", fp8 = dtype == "fp8";

        BenchmarkEntry e;
        e.suite = "gemm";
        e.name = std::string("Profile GEMM ") + cfg.dtype;
        e.dtype = dtype;
        e.id = "cuda" + std::to_string(device.index) + ".gemm.profile." + e.dtype;
        e.backend = BackendKind::Cuda;
        e.device_index = device.index;
        e.shape = {{"M", m}, {"N", n}, {"K", k}};
        if (sm < cfg.min_sm) {
            e.status = "skip";
            e.expected_skip = true;
            e.notes = "Tensor Core input type unsupported on this CUDA architecture";
            report.benchmarks.push_back(std::move(e));
            continue;
        }

        const float one = 1.0f;
        CudaBuffer w, x, y, workspace, a_scale, b_scale;
        const bool ready = w.fill(size_t{n} * k * cfg.bits / 8, stream, cfg.pattern) &&
                           x.fill(static_cast<size_t>(m) * k * cfg.bits / 8, stream, cfg.pattern) &&
                           y.allocate(static_cast<size_t>(m) * n * (fp32 || int8 ? 4 : 2));
        const bool scales_ready = ready && (fp4
            // Block scales have a swizzled layout, but all entries are UE4M3 1.0.
            ? a_scale.fill(n * k / 16, stream, 0x38) && b_scale.fill(m * k / 16, stream, 0x38)
            : !fp8 || (a_scale.allocate(sizeof(one)) &&
                cudaMemcpyAsync(a_scale.data, &one, sizeof(one), cudaMemcpyHostToDevice, stream) == cudaSuccess));
        TensorCoreMatmul matmul(lt);
        auto status = CUBLAS_STATUS_ALLOC_FAILED;
        if (scales_ready && workspace.allocate(ws_bytes)) {
            status = matmul.prepare(m, n, k, cfg.input, cfg.output,
                int8 ? CUBLAS_COMPUTE_32I : CUBLAS_COMPUTE_32F, int8 ? CUDA_R_32I : CUDA_R_32F, ws_bytes,
                int8 ? CUBLASLT_NUMERICAL_IMPL_FLAGS_IMMA : fp32 ? 0 : CUBLASLT_NUMERICAL_IMPL_FLAGS_HMMA,
                a_scale.data, fp8 ? a_scale.data : b_scale.data, !fp32 && !int8);
        }
        const auto measure = [&](const RunOptions& options) {
            return measure_cuda(options, stream, start, stop, []() {}, [&]() {
                return matmul.run(w.data, x.data, y.data, workspace.data, stream);
            });
        };
        if (status == CUBLAS_STATUS_SUCCESS) {
            if (!matmul.alternatives().empty()) {
                auto trial = opts;
                trial.warmup_iters = 2;
                trial.measured_iters = 5;
                double best_us = std::numeric_limits<double>::infinity();
                const auto* best = &matmul.alternatives().front();
                for (const auto& candidate : matmul.alternatives()) {
                    matmul.select(candidate);
                    if (const auto timing = measure(trial); timing && timing->median < best_us) {
                        best = &candidate;
                        best_us = timing->median;
                    }
                }
                matmul.select(*best);
                e.metrics.extra_numbers["cublaslt_candidates"] = static_cast<double>(matmul.alternatives().size());
            }
            e.timing = measure(opts);
        } else if (fp32 && ready) {
            cudaGetLastError();
            e.timing = measure_cuda(opts, stream, start, stop, []() {}, [&]() {
                gemm_fp32_tiled_kernel<<<dim3(n / 16, m / 16), dim3(16, 16), 0, stream>>>(
                    static_cast<const float*>(x.data), static_cast<const float*>(w.data),
                    static_cast<float*>(y.data), m, n, k);
                return cudaGetLastError() == cudaSuccess;
            });
            if (e.timing) e.notes = "Tiled FP32 GEMM";
        }
        if (e.timing) {
            e.metrics.achieved_tflops = 2.0 * m * n * k / (e.timing->median * 1e6);
            if (!fp32) e.metrics.extra_strings["compute_path"] = "tensor_core";
            if (fp8 || fp4) e.notes = fp8 ? "E4M3 with tensorwide scales" : "NVFP4 E2M1 with block-16 UE4M3 scales";
        } else if (!fp32 && algorithm_unavailable(status)) {
            e.status = "skip";
            e.expected_skip = true;
            e.notes = "No supported cuBLASLt Tensor Core algorithm for this shape and dtype";
        } else {
            e.status = "fail";
            e.notes = "CUDA profile GEMM allocation, execution or timing failed";
        }
        report.benchmarks.push_back(std::move(e));
    }
}

DeviceProfile probe_cuda_profile(const DeviceInfo& device, const HostInfo& host) {
    RunReport report;
    report.generated_at = utc_now_iso8601();
    report.host = host;
    if (cudaSetDevice(device.index) != cudaSuccess) return make_device_profile(report, device);
    cudaEvent_t start = nullptr, stop = nullptr;
    if (cudaEventCreate(&start) == cudaSuccess && cudaEventCreate(&stop) == cudaSuccess) {
        run_cuda_cache_ladder(device, nullptr, start, stop, report);
        RunOptions probe_options;
        probe_options.suite_transfer = false;
        run_cuda_transfers(device, probe_options, nullptr, nullptr, start, stop, report);
        CublasLtDyn lt;
        lt.init();
        run_cuda_profile_gemm(device, lt, nullptr, start, stop, report);
    }
    if (start) cudaEventDestroy(start);
    if (stop) cudaEventDestroy(stop);
    run_cpu_profile_benchmarks(host, report);
    return make_device_profile(report, device);
}

void run_cuda_benchmarks(const RunOptions& opts, const NvmlSession& nvml, RunReport& report) {
    const int warmup = opts.warmup_iters;
    const int iters = opts.measured_iters;

    for (const auto& device : report.devices) {
        if (device.backend != BackendKind::Cuda) continue;
        const int dev_idx = device.index;
        const std::string dev_prefix = "cuda" + std::to_string(dev_idx);
        cudaDeviceProp prop{};
        cudaStream_t stream = nullptr, stream2 = nullptr;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        auto destroy_timers = [&]() {
            if (ev0) cudaEventDestroy(ev0);
            if (ev1) cudaEventDestroy(ev1);
            if (stream) cudaStreamDestroy(stream);
            if (stream2) cudaStreamDestroy(stream2);
        };
        auto setup = cudaSetDevice(dev_idx);
        if (setup == cudaSuccess) setup = cudaGetDeviceProperties(&prop, dev_idx);
        if (setup == cudaSuccess) setup = cudaStreamCreate(&stream);
        if (setup == cudaSuccess) setup = cudaStreamCreate(&stream2);
        if (setup == cudaSuccess) setup = cudaEventCreate(&ev0);
        if (setup == cudaSuccess) setup = cudaEventCreate(&ev1);
        if (setup != cudaSuccess) {
            BenchmarkEntry e;
            e.id = dev_prefix + ".setup";
            e.suite = "setup";
            e.name = "Initialize CUDA benchmark device";
            e.backend = BackendKind::Cuda;
            e.device_index = dev_idx;
            e.status = "fail";
            e.notes = cudaGetErrorString(setup);
            report.benchmarks.push_back(std::move(e));
            destroy_timers();
            continue;
        }
        CublasLtDyn lt;
        const bool profile_probes = opts.calibration_only || !opts.out_profile.empty();
        if (opts.suite_gemm || opts.suite_llm || profile_probes) lt.init();

        // L2 flush buffer: 2x L2 cache (min 64MB)
        uint64_t flush_bytes = std::max<uint64_t>(static_cast<uint64_t>(prop.l2CacheSize) * 2ULL, 64ULL * 1024 * 1024);
        void *d_flush_src = nullptr, *d_flush_dst = nullptr;
        if (opts.suite_gemm || opts.suite_context || opts.suite_llm) {
            if (cudaMalloc(&d_flush_src, flush_bytes) == cudaSuccess &&
                cudaMalloc(&d_flush_dst, flush_bytes) == cudaSuccess) {
                cudaMemset(d_flush_src, 1, flush_bytes);
            } else {
                if (d_flush_src) cudaFree(d_flush_src);
                if (d_flush_dst) cudaFree(d_flush_dst);
                d_flush_src = d_flush_dst = nullptr;
                cudaGetLastError();
            }
        }
        auto flush_l2 = [&]() {
            if (!d_flush_src || !d_flush_dst) return;
            size_t n_vec4 = flush_bytes / 16ULL;
            vram_copy_vec4_kernel<<<256, 256, 0, stream>>>(
                static_cast<const uint4*>(d_flush_src), static_cast<uint4*>(d_flush_dst), n_vec4, 0xA5A5A5A5u);
        };

        auto time_cuda_event_us = [&](auto&& fn) -> double {
            if (cudaEventRecord(ev0, stream) != cudaSuccess) return -1.0;
            if constexpr (std::is_same_v<decltype(fn()), bool>) {
                if (!fn()) return -1.0;
            } else {
                fn();
            }
            float ms = 0.0f;
            if (cudaGetLastError() != cudaSuccess || cudaEventRecord(ev1, stream) != cudaSuccess ||
                cudaEventSynchronize(ev1) != cudaSuccess || cudaEventElapsedTime(&ms, ev0, ev1) != cudaSuccess) {
                return -1.0;
            }
            return static_cast<double>(ms) * 1000.0;
        };

        auto run_t0 = Clock::now();
        auto add_nvml_sample = [&](TimingStats& ts) {
            if (nvml.matches_pci_bus_id(device.pci_bus_id)) {
                double ms = std::chrono::duration<double, std::milli>(Clock::now() - run_t0).count();
                ts.clock_temp_samples.push_back(nvml.sample(ms));
            }
        };

        if (profile_probes || opts.suite_cache) {
            run_cuda_cache_ladder(device, stream, ev0, ev1, report);
        }
        if (profile_probes || opts.suite_transfer) {
            run_cuda_transfers(device, opts, stream, stream2, ev0, ev1, report);
        }
        if (profile_probes || opts.suite_gemm || opts.suite_llm) {
            run_cuda_profile_gemm(device, lt, stream, ev0, ev1, report, !opts.suite_gemm);
        }
        if (profile_probes || opts.suite_llm) run_cuda_calibration(device, prop.major, stream, time_cuda_event_us, report);

        // (c) Launch & submission floor: 1x sync vs 1000x async vs CUDA Graph capture/replay
        if (opts.suite_launch || profile_probes) {
            const int launch_warmups = opts.suite_launch ? warmup : kCalibrationWarmups;
            const int launch_iters = opts.suite_launch ? iters : kCalibrationSamples;
            int* d_sink = nullptr;
            cudaMalloc(&d_sink, sizeof(int));
            const int N_LAUNCH = 1000;

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t graph_exec = nullptr;
            auto graph_status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
            if (graph_status == cudaSuccess) {
                for (int k = 0; k < N_LAUNCH; ++k) {
                    noop_kernel<<<1, 64, 0, stream>>>(d_sink, 0);
                }
                graph_status = cudaStreamEndCapture(stream, &graph);
            }
            if (graph_status == cudaSuccess && graph) {
                graph_status = cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0);
            }
            if (!graph_exec) cudaGetLastError();

            std::vector<double> s_single, s_async_wall, s_async_gpu, s_graph_wall;
            for (int it = -launch_warmups; it < launch_iters; ++it) {
                auto t0 = Clock::now();
                noop_kernel<<<1, 64, 0, stream>>>(d_sink, 0);
                const bool single_ok = cudaStreamSynchronize(stream) == cudaSuccess && cudaGetLastError() == cudaSuccess;
                double u1 = single_ok ? std::chrono::duration<double, std::micro>(Clock::now() - t0).count() : -1.0;

                auto a0 = Clock::now();
                const auto start_event = cudaEventRecord(ev0, stream);
                for (int k = 0; k < N_LAUNCH; ++k) noop_kernel<<<1, 64, 0, stream>>>(d_sink, 0);
                const auto stop_event = cudaEventRecord(ev1, stream);
                const auto sync = cudaStreamSynchronize(stream);
                const bool async_ok = cudaGetLastError() == cudaSuccess && sync == cudaSuccess &&
                                      start_event == cudaSuccess && stop_event == cudaSuccess;
                double u_awall = async_ok ? std::chrono::duration<double, std::micro>(Clock::now() - a0).count() / N_LAUNCH : -1.0;
                float ms_gpu = 0.0f;
                if (async_ok) cudaEventElapsedTime(&ms_gpu, ev0, ev1);
                double u_agpu = static_cast<double>(ms_gpu) * 1000.0 / N_LAUNCH;

                double u_gr = -1.0;
                if (graph_exec) {
                    auto g0 = Clock::now();
                    const auto launch = cudaGraphLaunch(graph_exec, stream);
                    const auto sync_graph = cudaStreamSynchronize(stream);
                    u_gr = launch == cudaSuccess && sync_graph == cudaSuccess
                        ? std::chrono::duration<double, std::micro>(Clock::now() - g0).count() / N_LAUNCH : -1.0;
                }

                if (it >= 0) {
                    s_single.push_back(u1);
                    s_async_wall.push_back(u_awall);
                    s_async_gpu.push_back(u_agpu);
                    s_graph_wall.push_back(u_gr);
                }
            }
            auto ts1 = compute_timing_stats(s_single, "us");
            auto ts_aw = compute_timing_stats(s_async_wall, "us");
            auto ts_ag = compute_timing_stats(s_async_gpu, "us");
            auto ts_gr = compute_timing_stats(s_graph_wall, "us");

            GraphSplitStats split;
            split.end_to_end_us = ts_aw.median;
            split.pure_kernel_us = ts_ag.median;
            split.host_launch_overhead_us = std::max(0.0, ts_aw.median - ts_ag.median);
            if (graph_exec && ts_gr.median > 0.0) split.speedup_factor = ts_aw.median / ts_gr.median;
            ts_aw.graph_split = split;


            BenchmarkEntry e1;
            e1.id = dev_prefix + ".launch.single";
            e1.suite = "launch";
            e1.name = "Single Kernel Launch+Sync";
            e1.backend = BackendKind::Cuda;
            e1.device_index = dev_idx;
            e1.dtype = "none";
            e1.timing = ts1;
            e1.metrics.bottleneck = BottleneckKind::LaunchBound;
            report.benchmarks.push_back(std::move(e1));

            BenchmarkEntry e2;
            e2.id = dev_prefix + ".launch.async_1000";
            e2.suite = "launch";
            e2.name = "1000x Async Launches (us/kern)";
            e2.backend = BackendKind::Cuda;
            e2.device_index = dev_idx;
            e2.dtype = "none";
            e2.timing = ts_aw;
            e2.metrics.speedup_vs_baseline = ts1.median / std::max(1e-6, ts_aw.median);
            e2.metrics.baseline_id = dev_prefix + ".launch.single";
            e2.metrics.bottleneck = BottleneckKind::LaunchBound;
            report.benchmarks.push_back(std::move(e2));

            BenchmarkEntry e3;
            e3.id = dev_prefix + ".launch.cuda_graph_1000";
            e3.suite = "launch";
            e3.name = "CUDA Graph 1000-node (us/node)";
            e3.backend = BackendKind::Cuda;
            e3.device_index = dev_idx;
            e3.dtype = "none";
            e3.timing = ts_gr;
            e3.metrics.speedup_vs_baseline = ts_aw.median / std::max(1e-6, ts_gr.median);
            e3.metrics.baseline_id = dev_prefix + ".launch.async_1000";
            e3.metrics.bottleneck = BottleneckKind::LaunchBound;
            if (!graph_exec) {
                e3.status = "fail";
                e3.notes = std::string("CUDA Graph capture or instantiation failed: ") +
                           (graph_status == cudaSuccess ? "no executable graph" : cudaGetErrorString(graph_status));
                e3.timing.reset();
                e3.metrics.speedup_vs_baseline.reset();
            }
            report.benchmarks.push_back(std::move(e3));

            if (graph_exec) cudaGraphExecDestroy(graph_exec);
            if (graph) cudaGraphDestroy(graph);
            if (d_sink) cudaFree(d_sink);
        }

        // (d) LLM/DiT Matrix suite: Prefill GEMM + Decode GEMV
        if (opts.suite_gemm) {
            struct GemmCfg { int M, N, K; const char* tag; };
            std::vector<GemmCfg> gemms = {
                {128, 4096, 4096, "128x4096x4096"},
                {512, 4096, 4096, "512x4096x4096"},
                {2048, 4096, 4096, "2048x4096x4096"}
            };
            if (!opts.quick) {
                gemms.push_back({512, 11008, 4096, "512x11008x4096"});
                gemms.push_back({2048, 11008, 4096, "2048x11008x4096"});
            }

            size_t max_a = 0, max_b = 0, max_c = 0;
            for (const auto& cfg : gemms) {
                max_a = std::max(max_a, size_t{4} * cfg.M * cfg.K);
                max_b = std::max(max_b, size_t{4} * cfg.N * cfg.K);
                max_c = std::max(max_c, size_t{4} * cfg.M * cfg.N);
            }
            CudaBuffer a, b, c, workspace;
            constexpr size_t ws_size = 32ULL * 1024 * 1024;
            const bool buffers_ready = a.fill(max_a, stream) && b.fill(max_b, stream) && c.allocate(max_c);
            const bool workspace_ready = buffers_ready && workspace.allocate(ws_size);

            for (const auto& cfg : gemms) {
                const int n_it = opts.probe_iters(7, 15);
                struct DtypeRun {
                    const char* name;
                    cudaDataType_t ab;
                    cudaDataType_t c;
                    cublasComputeType_t comp;
                    cudaDataType_t scale;
                    int elem_bytes;
                };
                std::vector<DtypeRun> dtypes = {
                    {"fp32", CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F, CUDA_R_32F, 4},
                    {"fp16", CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F, CUDA_R_32F, 2},
                    {"bf16", CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F, CUDA_R_32F, 2},
                    {"int8", CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I, CUDA_R_32I, 1}
                };
                for (const auto& dt : dtypes) {
                    BenchmarkEntry e;
                    e.id = dev_prefix + ".gemm." + dt.name + "." + cfg.tag;
                    e.suite = "gemm";
                    e.name = std::string("GEMM ") + dt.name + " " + cfg.tag;
                    e.backend = BackendKind::Cuda;
                    e.device_index = dev_idx;
                    e.dtype = dt.name;
                    e.shape = {{"M", cfg.M}, {"N", cfg.N}, {"K", cfg.K}};
                    if (!buffers_ready) {
                        e.status = "fail";
                        e.notes = "Could not allocate or initialize CUDA GEMM buffers";
                        report.benchmarks.push_back(std::move(e));
                        continue;
                    }
                    TensorCoreMatmul matmul(lt);
                    const auto prepared = workspace_ready
                        ? matmul.prepare(cfg.M, cfg.N, cfg.K, dt.ab, dt.c, dt.comp, dt.scale, ws_size)
                        : CUBLAS_STATUS_ALLOC_FAILED;
                    const bool lt_supported = prepared == CUBLAS_STATUS_SUCCESS;
                    const bool fp16 = dt.ab == CUDA_R_16F;
                    const bool builtin = algorithm_unavailable(prepared) && (dt.ab == CUDA_R_32F || fp16);
                    if (!lt_supported && !builtin) {
                        e.expected_skip = algorithm_unavailable(prepared);
                        e.status = e.expected_skip ? "skip" : "fail";
                        e.notes = e.expected_skip ? "No supported cuBLASLt algorithm for this shape and dtype"
                            : "CUDA GEMM preparation failed (cuBLAS status " + std::to_string(prepared) + ")";
                        report.benchmarks.push_back(std::move(e));
                        continue;
                    }
                    const bool tensor_core = (fp16 && builtin) ||
                        ((fp16 || dt.ab == CUDA_R_16BF) && matmul.uses_tensor_cores(CUBLASLT_NUMERICAL_IMPL_FLAGS_HMMA)) ||
                        (dt.ab == CUDA_R_8I && matmul.uses_tensor_cores(CUBLASLT_NUMERICAL_IMPL_FLAGS_IMMA));

                    std::vector<double> smp;
                    for (int it = -warmup; it < n_it; ++it) {
                        if (it >= 0) flush_l2();
                        double us = time_cuda_event_us([&]() {
                            if (lt_supported) {
                                return matmul.run(b.data, a.data, c.data, workspace.data, stream);
                            } else if (std::string(dt.name) == "fp32") {
                                dim3 blk(16, 16), grd((cfg.N + 15) / 16, (cfg.M + 15) / 16);
                                gemm_fp32_tiled_kernel<<<grd, blk, 0, stream>>>(
                                    static_cast<const float*>(a.data), static_cast<const float*>(b.data), static_cast<float*>(c.data), cfg.M, cfg.N, cfg.K);
                            } else {
                                dim3 blk(32, 4), grd((cfg.N + 15) / 16, (cfg.M + 63) / 64);
                                gemm_fp16_wmma_kernel<<<grd, blk, 0, stream>>>(
                                    static_cast<const half*>(a.data), static_cast<const half*>(b.data), static_cast<half*>(c.data), cfg.M, cfg.N, cfg.K);
                            }
                            return true;
                        });
                        if (it >= 0) smp.push_back(us);
                    }
                    auto ts = compute_timing_stats(smp, "us");
                    add_nvml_sample(ts);
                    double flops = 2.0 * cfg.M * cfg.N * cfg.K;
                    double bytes = static_cast<double>(dt.elem_bytes) * (static_cast<double>(cfg.M) * cfg.K + static_cast<double>(cfg.K) * cfg.N)
                                 + 4.0 * static_cast<double>(cfg.M) * cfg.N;
                    double tf = ts.median > 0.0 ? flops / (ts.median * 1e6) : 0.0;

                    e.timing = ts;
                    e.metrics.achieved_tflops = tf;
                    e.metrics.arithmetic_intensity_flops_per_byte = flops / bytes;
                    e.metrics.bottleneck = BottleneckKind::ComputeBound;
                    e.notes = lt_supported ? "cublasLt" : "WMMA/tiled fallback";
                    if (tensor_core) e.metrics.extra_strings["compute_path"] = "tensor_core";
                    report.benchmarks.push_back(std::move(e));
                }
            }
            // Release the GEMM buffers before allocating GEMV weights.
            a.reset();
            b.reset();
            c.reset();
            workspace.reset();

            // Decode GEMV (M=1,2,4,8 across Qwen3/Llama dims in FP16, Q8_0, Q4_0)
            struct GemvCfg { int N, K; const char* label; };
            std::vector<GemvCfg> gemvs = {
                {2048, 2048, "2048x2048"},
                {4096, 4096, "4096x4096"},
                {12288, 4096, "12288x4096"}
            };
            if (!opts.quick) gemvs.push_back({13824, 5120, "13824x5120"});

            size_t max_w = 13824ULL * 5120ULL * 2ULL;
            void *dW = nullptr, *dX = nullptr, *dY = nullptr;
            cudaMalloc(&dW, max_w);
            cudaMalloc(&dX, 8ULL * 5120ULL * 4ULL);
            cudaMalloc(&dY, 8ULL * 13824ULL * 4ULL);
            cudaMemset(dW, 1, max_w);
            cudaMemset(dX, 1, 8ULL * 5120ULL * 4ULL);

            std::vector<int> m_list = opts.quick ? std::vector<int>{1, 4} : std::vector<int>{1, 2, 4, 8};
            for (const auto& g : gemvs) {
                for (int M : m_list) {
                    std::vector<double> s_fp16, s_q8, s_q4;
                    int warps_per_blk = 4;
                    int blocks = (g.N + warps_per_blk - 1) / warps_per_blk;
                    int threads = warps_per_blk * 32;
                    const int n_it = opts.probe_iters(7, 15);

                    auto launch_m = [&](int fmt) {
                        auto dispatch = [&](auto tag_m) {
                            constexpr int MB = decltype(tag_m)::value;
                            if (fmt == 0) gemv_fp16_kernel<MB><<<blocks, threads, 0, stream>>>(static_cast<const half2*>(dW), static_cast<const half2*>(dX), static_cast<float*>(dY), g.N, g.K);
                            else if (fmt == 1) gemv_q8_0_kernel<MB><<<blocks, threads, 0, stream>>>(static_cast<const BlockQ8_0*>(dW), static_cast<const float*>(dX), static_cast<float*>(dY), g.N, g.K);
                            else gemv_q4_0_kernel<MB><<<blocks, threads, 0, stream>>>(static_cast<const BlockQ4_0*>(dW), static_cast<const float*>(dX), static_cast<float*>(dY), g.N, g.K);
                        };
                        if (M == 1) dispatch(std::integral_constant<int, 1>{});
                        else if (M == 2) dispatch(std::integral_constant<int, 2>{});
                        else if (M == 4) dispatch(std::integral_constant<int, 4>{});
                        else dispatch(std::integral_constant<int, 8>{});
                    };

                    for (int it = -warmup; it < n_it; ++it) {
                        if (it >= 0) flush_l2();
                        double u0 = time_cuda_event_us([&]() { launch_m(0); });
                        if (it >= 0) flush_l2();
                        double u1 = time_cuda_event_us([&]() { launch_m(1); });
                        if (it >= 0) flush_l2();
                        double u2 = time_cuda_event_us([&]() { launch_m(2); });
                        if (it >= 0) {
                            s_fp16.push_back(u0);
                            s_q8.push_back(u1);
                            s_q4.push_back(u2);
                        }
                    }

                    auto emit_gemv = [&](const char* dtype_name, const std::vector<double>& smp, double bpw, double model_gb_8b) {
                        auto ts = compute_timing_stats(smp, "us");
                        add_nvml_sample(ts);
                        double bytes = static_cast<double>(g.N) * g.K * bpw + 4.0 * (static_cast<double>(M) * g.K + static_cast<double>(M) * g.N);
                        double flops = 2.0 * M * g.N * g.K;
                        BenchmarkEntry e;
                        e.id = dev_prefix + ".gemv." + dtype_name + ".m" + std::to_string(M) + "." + g.label;
                        e.suite = "gemv";
                        e.name = std::string("GEMV ") + dtype_name + " M=" + std::to_string(M) + " " + g.label;
                        e.backend = BackendKind::Cuda;
                        e.device_index = dev_idx;
                        e.dtype = dtype_name;
                        e.shape = {{"M", M}, {"N", g.N}, {"K", g.K}};
                        if (positive_finite(ts.median)) {
                            e.timing = std::move(ts);
                            const double bw = bytes / (e.timing->median * 1000.0);
                            e.metrics.achieved_bandwidth_gbps = bw;
                            e.metrics.achieved_tflops = flops / (e.timing->median * 1e6);
                            e.metrics.arithmetic_intensity_flops_per_byte = flops / bytes;
                            e.metrics.decode_tok_per_s = bw / model_gb_8b * M;
                            e.metrics.bottleneck = BottleneckKind::BandwidthBound;
                        } else {
                            e.status = "fail";
                            e.notes = "CUDA GEMV did not produce a positive event median";
                        }
                        report.benchmarks.push_back(std::move(e));
                    };
                    emit_gemv("fp16", s_fp16, 2.0, 16.0);
                    emit_gemv("q8_0", s_q8, 34.0 / 32.0, 8.5);
                    emit_gemv("q4_0", s_q4, 18.0 / 32.0, 4.5);
                }
            }
            if (dW) cudaFree(dW);
            if (dX) cudaFree(dX);
            if (dY) cudaFree(dY);
        }

        if (opts.suite_llm) {
            run_llm_suite(opts, device, lt, stream, ev0, ev1, flush_l2, report);
        }

        // (e) Context-scaling probe (512 -> 64K)
        if (opts.suite_context) {
            const int n_q_heads = 32, n_kv_heads = 8, head_dim = 128, gdn_heads = 16;
            const int max_seq = 65536;
            void *dQ = nullptr, *dK = nullptr, *dV = nullptr, *dO = nullptr;
            void *dS = nullptr, *dQKV = nullptr, *dGO = nullptr;
            cudaMalloc(&dQ, static_cast<size_t>(n_q_heads) * head_dim * 4);
            cudaMalloc(&dK, static_cast<size_t>(n_kv_heads) * max_seq * head_dim * 2);
            cudaMalloc(&dV, static_cast<size_t>(n_kv_heads) * max_seq * head_dim * 2);
            cudaMalloc(&dO, static_cast<size_t>(n_q_heads) * head_dim * 4);
            cudaMalloc(&dS, static_cast<size_t>(gdn_heads) * head_dim * head_dim * 4);
            cudaMalloc(&dQKV, static_cast<size_t>(3 * gdn_heads) * head_dim * 4);
            cudaMalloc(&dGO, static_cast<size_t>(gdn_heads) * head_dim * 4);
            cudaMemset(dK, 1, static_cast<size_t>(n_kv_heads) * max_seq * head_dim * 2);
            cudaMemset(dV, 1, static_cast<size_t>(n_kv_heads) * max_seq * head_dim * 2);

            std::vector<int> seqs = opts.quick
                ? std::vector<int>{512, 2048, 8192, 32768, 65536}
                : std::vector<int>{512, 1024, 2048, 4096, 8192, 16384, 32768, 65536};
            for (int seq : seqs) {
                std::vector<double> s_gqa, s_gdn;
                const int n_it = opts.probe_iters(7, 15);
                for (int it = -warmup; it < n_it; ++it) {
                    if (it >= 0) flush_l2();
                    double ug = time_cuda_event_us([&]() {
                        gqa_kv_scan_kernel<<<n_q_heads, 256, 0, stream>>>(
                            static_cast<const float*>(dQ), static_cast<const half2*>(dK), static_cast<const half2*>(dV),
                            static_cast<float*>(dO), seq, n_q_heads, n_kv_heads, head_dim);
                    });
                    if (it >= 0) flush_l2();
                    double ud = time_cuda_event_us([&]() {
                        gated_deltanet_step_kernel<<<gdn_heads, 128, 0, stream>>>(
                            static_cast<float*>(dS), static_cast<const float*>(dQKV), static_cast<float*>(dGO),
                            gdn_heads, head_dim, 0.98f, 0.15f);
                    });
                    if (it >= 0) {
                        s_gqa.push_back(ug);
                        s_gdn.push_back(ud);
                    }
                }
                auto ts_gqa = compute_timing_stats(s_gqa, "us");
                auto ts_gdn = compute_timing_stats(s_gdn, "us");

                uint64_t gqa_bytes = 2ULL * n_kv_heads * seq * head_dim * 2ULL;
                BenchmarkEntry eg;
                eg.id = dev_prefix + ".context.gqa_kv.seq" + std::to_string(seq);
                eg.suite = "context";
                eg.name = "GQA KV scan seq=" + std::to_string(seq);
                eg.backend = BackendKind::Cuda;
                eg.device_index = dev_idx;
                eg.dtype = "fp16";
                eg.shape = {{"seq_len", seq}, {"kv_heads", n_kv_heads}, {"q_heads", n_q_heads}, {"head_dim", head_dim}};
                eg.timing = ts_gqa;

                uint64_t gdn_bytes = 2ULL * gdn_heads * head_dim * head_dim * 4ULL;
                BenchmarkEntry ed;
                ed.id = dev_prefix + ".context.gated_deltanet.seq" + std::to_string(seq);
                ed.suite = "context";
                ed.name = "GatedDeltaNet step seq=" + std::to_string(seq);
                ed.backend = BackendKind::Cuda;
                ed.device_index = dev_idx;
                ed.dtype = "fp32";
                ed.shape = {{"seq_len", seq}, {"heads", gdn_heads}, {"head_dim", head_dim}};
                ed.timing = ts_gdn;
                record_context_metrics(eg, gqa_bytes, 4.0 * n_q_heads * seq * head_dim,
                                       ed, gdn_bytes, 6.0 * gdn_heads * head_dim * head_dim);
                report.benchmarks.push_back(std::move(eg));
                report.benchmarks.push_back(std::move(ed));
            }

            if (dQ) cudaFree(dQ);
            if (dK) cudaFree(dK);
            if (dV) cudaFree(dV);
            if (dO) cudaFree(dO);
            if (dS) cudaFree(dS);
            if (dQKV) cudaFree(dQKV);
            if (dGO) cudaFree(dGO);
        }

        if (d_flush_src) cudaFree(d_flush_src);
        if (d_flush_dst) cudaFree(d_flush_dst);
        destroy_timers();
    }
}

} // namespace inferpeak
