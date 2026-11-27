#include "inferpeak/backend.hpp"
#include "inferpeak/report.hpp"
#include "inferpeak/stats.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#else
#include <unistd.h>
#endif

#if defined(__AVX2__) || (defined(_MSC_VER) && defined(__AVX2__))
#include <immintrin.h>
#define INFERPEAK_CPU_AVX2 1
#endif

namespace inferpeak {
namespace {

using Clock = std::chrono::steady_clock;

class ThreadPool {
public:
    explicit ThreadPool(unsigned int n_threads) {
        if (n_threads == 0) n_threads = 1;
        n_threads_ = n_threads;
        workers_.reserve(n_threads > 0 ? n_threads - 1 : 0);
        for (unsigned int i = 1; i < n_threads; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_work_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    unsigned int size() const { return n_threads_; }

    template <typename Fn>
    void parallel_for(Fn&& fn) {
        if (n_threads_ <= 1) {
            fn(0U, 1U);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_ = [&](unsigned int tid) { fn(tid, n_threads_); };
            pending_.store(static_cast<int>(workers_.size()), std::memory_order_release);
            ++epoch_;
        }
        cv_work_.notify_all();
        fn(0U, n_threads_);
        if (pending_.load(std::memory_order_acquire) > 0) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() { return pending_.load(std::memory_order_acquire) == 0; });
        }
    }

    void barrier_ping() {
        parallel_for([](unsigned int, unsigned int) {});
    }

private:
    void worker_loop(unsigned int tid) {
        uint64_t seen_epoch = 0;
        while (true) {
            std::function<void(unsigned int)> local_task;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return stop_ || epoch_ != seen_epoch; });
                if (stop_) return;
                seen_epoch = epoch_;
                local_task = task_;
            }
            local_task(tid);
            if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_done_.notify_one();
            }
        }
    }

    unsigned int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::function<void(unsigned int)> task_;
    std::atomic<int> pending_{0};
    uint64_t epoch_ = 0;
    bool stop_ = false;
};

static inline float fp16_to_fp32(uint16_t h) {
#ifdef INFERPEAK_CPU_AVX2
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h & 0x7C00u) >> 10;
    uint32_t mant = (h & 0x03FFu);
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
#endif
}

static inline uint16_t fp32_to_fp16(float v) {
#ifdef INFERPEAK_CPU_AVX2
    return static_cast<uint16_t>(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(v), _MM_FROUND_TO_NEAREST_INT)));
#else
    uint32_t x;
    std::memcpy(&x, &v, sizeof(x));
    uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    int exp = static_cast<int>((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = (x & 0x7FFFFFu);
    if (exp <= 0) return sign;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (exp << 10) | (mant >> 13));
#endif
}

void parallel_memcpy(ThreadPool& pool, uint8_t* dst, const uint8_t* src, size_t bytes) {
    pool.parallel_for([&](unsigned int tid, unsigned int nt) {
        const size_t chunk = (bytes / nt) & ~size_t{63};
        const size_t offset = tid * chunk;
        const size_t length = (tid + 1 == nt) ? bytes - offset : chunk;
        if (length) std::memcpy(dst + offset, src + offset, length);
    });
}

struct Q4Block {
    uint16_t scale;
    uint8_t quants[16];
};
static_assert(sizeof(Q4Block) == 18);

float q4_dot(const Q4Block* weights, const int8_t* input, size_t blocks) {
#ifdef INFERPEAK_CPU_AVX2
    const auto mask = _mm_set1_epi8(15);
    const auto offset = _mm_set1_epi8(8);
    const auto ones = _mm256_set1_epi16(1);
    auto sum = _mm256_setzero_ps();
    for (size_t b = 0; b < blocks; ++b) {
        const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(weights[b].quants));
        const auto lo = _mm_sub_epi8(_mm_and_si128(packed, mask), offset);
        const auto hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask), offset);
        const auto q = _mm256_set_m128i(hi, lo);
        const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + b * 32));
        const auto pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(q), _mm256_sign_epi8(x, q));
        const auto dot = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, ones));
        sum = _mm256_fmadd_ps(dot, _mm256_set1_ps(fp16_to_fp32(weights[b].scale)), sum);
    }
    float lanes[8];
    _mm256_storeu_ps(lanes, sum);
    float result = 0.0f;
    for (const auto lane : lanes) result += lane;
    return result;
#else
    float result = 0.0f;
    for (size_t b = 0; b < blocks; ++b) {
        int dot = 0;
        const auto* x = input + b * 32;
        for (size_t i = 0; i < 16; ++i) {
            const int q = weights[b].quants[i];
            dot += ((q & 15) - 8) * x[i] + ((q >> 4) - 8) * x[i + 16];
        }
        result += fp16_to_fp32(weights[b].scale) * dot;
    }
    return result;
#endif
}

std::string format_bytes_label(uint64_t b) {
    if (b >= 1024ULL * 1024ULL) return std::to_string(b / (1024ULL * 1024ULL)) + "MB";
    return std::to_string(b / 1024ULL) + "KB";
}

} // namespace

HostInfo probe_host_info() {
    HostInfo h;
#ifdef _WIN32
    h.os = "Windows";
#else
    h.os = "Linux";
#endif
    h.arch = "x86_64";
    unsigned int tc = std::thread::hardware_concurrency();
    h.cpu_cores = tc > 0 ? static_cast<int>(tc) : 1;

#ifdef _WIN32
    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    if (GlobalMemoryStatusEx(&mem)) {
        h.ram_mb = static_cast<double>(mem.ullTotalPhys) / (1024.0 * 1024.0);
    }

    int info[4] = {};
    __cpuid(info, 0);
    int max_leaf = info[0];

    char brand[64] = {};
    __cpuid(info, 0x80000000);
    if (static_cast<unsigned int>(info[0]) >= 0x80000004u) {
        __cpuid(reinterpret_cast<int*>(brand), 0x80000002);
        __cpuid(reinterpret_cast<int*>(brand + 16), 0x80000003);
        __cpuid(reinterpret_cast<int*>(brand + 32), 0x80000004);
        std::string s(brand);
        auto pos = s.find_first_not_of(' ');
        if (pos != std::string::npos) s = s.substr(pos);
        while (!s.empty() && s.back() == ' ') s.pop_back();
        h.cpu_model = s;
    } else {
        h.cpu_model = "x86_64 CPU";
    }

    if (max_leaf >= 7) {
        int info1[4] = {};
        __cpuid(info1, 1);
        bool osxsave = (info1[2] & (1 << 27)) != 0;
        bool avx = (info1[2] & (1 << 28)) != 0;
        bool fma = (info1[2] & (1 << 12)) != 0;
        int info7[4] = {};
        __cpuidex(info7, 7, 0);
        if (osxsave && avx) {
            unsigned long long xcr0 = _xgetbv(0);
            if ((xcr0 & 0x6ULL) == 0x6ULL) {
                h.avx2 = (info7[1] & (1 << 5)) != 0;
                h.fma = fma;
                if ((xcr0 & 0xE0ULL) == 0xE0ULL) {
                    h.avx512 = (info7[1] & (1 << 16)) != 0;
                }
            }
        }
    }
#else
    h.cpu_model = "x86_64 CPU";
    const auto pages = sysconf(_SC_PHYS_PAGES);
    const auto page_size = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0) h.ram_mb = static_cast<double>(pages) * page_size / (1024.0 * 1024.0);
#endif
    return h;
}

std::vector<DeviceInfo> discover_cpu_devices(const HostInfo& host) {
    DeviceInfo d;
    d.index = 0;
    d.name = host.cpu_model;
    d.backend = BackendKind::Cpu;
    d.vendor = "Host";
    d.driver_version = host.os;
    d.runtime_version = "C++20 std::thread";
    d.compute_capability = host.avx512 ? "AVX512" : (host.avx2 ? "AVX2+FMA" : "Scalar");
    d.l2_cache_bytes = 16ULL * 1024ULL * 1024ULL; // L3/LLC conservative probe baseline
    d.vram_total_mb = host.ram_mb;
    d.sm_count = host.cpu_cores;
    d.subgroup_size = host.avx2 ? 8 : 1;
    // Rough theoretical: cores * 2 FMA units * 8 FP32 * 4 GHz
    d.peak_tflops_fp32 = static_cast<double>(host.cpu_cores) * (host.avx2 ? 0.064 : 0.008);
    d.peak_tflops_fp16 = d.peak_tflops_fp32;
    d.peak_bandwidth_gbps = 50.0;
    return {d};
}

static void run_cpu_benchmarks_impl(const RunOptions& opts, const HostInfo& host, RunReport& report, bool calibration) {
    unsigned int threads = static_cast<unsigned int>(std::max(1, host.cpu_cores));
    // Keep CPU worker count capped slightly below system saturation if quick, or use up to 16/32 threads cleanly
    ThreadPool pool(threads);
    const int warmup = opts.warmup_iters;
    const int iters = opts.measured_iters;

    RooflineDiagnostic roof;
    roof.backend = BackendKind::Cpu;
    roof.device_index = 0;
    roof.device_name = host.cpu_model;

    double measured_peak_bw = 0.0;
    double measured_peak_fp32 = 0.0;
    double measured_peak_fp16 = 0.0;

    // Allocate reusable 64 MB cache flush buffer
    const size_t flush_bytes = 64ULL * 1024ULL * 1024ULL;
    std::vector<uint8_t> flush_buf(calibration ? 0 : flush_bytes, 1);
    volatile uint64_t sink_acc = 0;
    auto flush_cpu_cache = [&]() {
        uint64_t sum = 0;
        for (size_t i = 0; i < flush_buf.size(); i += 64) {
            sum += flush_buf[i];
        }
        sink_acc = sum;
    };

    // (a) Transfer ladder (4KB -> 512MB, multi-threaded memcpy)
    if (opts.suite_transfer) {
        const std::vector<uint64_t> sizes = {
            4ULL * 1024, 16ULL * 1024, 64ULL * 1024, 256ULL * 1024,
            1024ULL * 1024, 4ULL * 1024 * 1024, 16ULL * 1024 * 1024,
            64ULL * 1024 * 1024, 256ULL * 1024 * 1024,
            opts.quick ? 256ULL * 1024 * 1024 : 512ULL * 1024 * 1024
        };
        uint64_t max_sz = sizes.back();
        std::vector<uint8_t> src(max_sz, 0x5A);
        std::vector<uint8_t> dst(max_sz, 0x00);

        std::vector<std::pair<uint64_t, double>> fit_pts;
        for (size_t si = 0; si < sizes.size(); ++si) {
            if (si > 0 && sizes[si] == sizes[si - 1]) continue;
            uint64_t sz = sizes[si];
            int rep = (sz <= 256ULL * 1024) ? 64 : (sz <= 16ULL * 1024 * 1024 ? 8 : 1);
            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(iters));
            for (int it = -warmup; it < iters; ++it) {
                auto t0 = Clock::now();
                for (int r = 0; r < rep; ++r) {
                    if (sz < 256ULL * 1024) {
                        std::memcpy(dst.data(), src.data(), sz);
                    } else {
                        parallel_memcpy(pool, dst.data(), src.data(), sz);
                    }
                }
                auto t1 = Clock::now();
                double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / rep;
                if (it >= 0) samples.push_back(us);
            }
            auto ts = compute_timing_stats(samples, "us");
            // memcpy reads src + writes dst => 2 * sz DRAM traffic (with write-allocate ~2-3x, report logical payload copy BW and DRAM traffic)
            double bw_gbps = static_cast<double>(sz) / (ts.median * 1000.0);
            if (sz >= 64ULL * 1024 * 1024) {
                measured_peak_bw = std::max(measured_peak_bw, bw_gbps * 2.0);
            }
            fit_pts.push_back({sz, ts.median});

            BenchmarkEntry e;
            e.id = "cpu0.transfer.memcpy." + format_bytes_label(sz);
            e.suite = "transfer";
            e.name = "MT memcpy " + format_bytes_label(sz);
            e.backend = BackendKind::Cpu;
            e.device_index = 0;
            e.dtype = "bytes";
            e.shape["bytes"] = static_cast<int64_t>(sz);
            e.timing = ts;
            e.metrics.achieved_bandwidth_gbps = bw_gbps;
            e.metrics.bottleneck = (sz < 64ULL * 1024) ? BottleneckKind::LaunchBound : BottleneckKind::BandwidthBound;
            report.benchmarks.push_back(std::move(e));
        }
        auto [t0_us, asymp_bw] = fit_transfer_model(fit_pts);
        roof.dma_startup_latency_us = t0_us;
        roof.dma_asymp_bw_gbps = asymp_bw;
    }

    // (b) Cache & memory hierarchy ladder (4KB -> 256MB)
    if (opts.suite_cache) {
        const std::vector<uint64_t> ws_sizes = {
            4ULL * 1024, 16ULL * 1024, 32ULL * 1024, 64ULL * 1024,
            256ULL * 1024, 1024ULL * 1024, 4ULL * 1024 * 1024,
            16ULL * 1024 * 1024, 64ULL * 1024 * 1024, 256ULL * 1024 * 1024
        };
        std::vector<float> buf(ws_sizes.back() / sizeof(float), 1.0f);
        volatile float fp_sink = 0.0f;

        for (uint64_t ws : ws_sizes) {
            size_t elems = ws / sizeof(float);
            uint64_t target_pass_bytes = std::max<uint64_t>(ws, 128ULL * 1024 * 1024);
            int pass_reps = static_cast<int>(std::max<uint64_t>(1, target_pass_bytes / ws));
            if (ws <= 64ULL * 1024) pass_reps = 4096;

            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(iters));
            for (int it = -warmup; it < iters; ++it) {
                auto t0 = Clock::now();
                pool.parallel_for([&](unsigned int tid, unsigned int nt) {
                    size_t per = (elems / nt) & ~7ULL;
                    size_t beg = static_cast<size_t>(tid) * per;
                    size_t end = (tid + 1 == nt) ? elems : (beg + per);
                    float local_sum = 0.0f;
                    for (int r = 0; r < pass_reps; ++r) {
#ifdef INFERPEAK_CPU_AVX2
                        __m256 v0 = _mm256_setzero_ps();
                        __m256 v1 = _mm256_setzero_ps();
                        size_t i = beg;
                        for (; i + 16 <= end; i += 16) {
                            v0 = _mm256_add_ps(v0, _mm256_loadu_ps(buf.data() + i));
                            v1 = _mm256_add_ps(v1, _mm256_loadu_ps(buf.data() + i + 8));
                        }
                        v0 = _mm256_add_ps(v0, v1);
                        float tmp[8];
                        _mm256_storeu_ps(tmp, v0);
                        for (int k = 0; k < 8; ++k) local_sum += tmp[k];
                        for (; i < end; ++i) local_sum += buf[i];
#else
                        for (size_t i = beg; i < end; ++i) local_sum += buf[i];
#endif
                    }
                    if (local_sum > 1e30f) fp_sink = local_sum;
                });
                auto t1 = Clock::now();
                double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                if (it >= 0) samples.push_back(us);
            }
            auto ts = compute_timing_stats(samples, "us");
            uint64_t total_bytes = ws * static_cast<uint64_t>(pass_reps);
            double bw_gbps = static_cast<double>(total_bytes) / (ts.median * 1000.0);
            if (ws >= 128ULL * 1024 * 1024) {
                measured_peak_bw = std::max(measured_peak_bw, bw_gbps);
            }

            BenchmarkEntry e;
            e.id = "cpu0.cache.read." + format_bytes_label(ws);
            e.suite = "cache";
            e.name = "Cache ladder " + format_bytes_label(ws);
            e.backend = BackendKind::Cpu;
            e.device_index = 0;
            e.dtype = "fp32";
            e.shape["working_set_bytes"] = static_cast<int64_t>(ws);
            e.timing = ts;
            e.metrics.achieved_bandwidth_gbps = bw_gbps;
            e.metrics.bottleneck = BottleneckKind::BandwidthBound;
            report.benchmarks.push_back(std::move(e));
        }
        (void)fp_sink;
    }

    // (c) Launch & submission floor (thread pool barrier wakeup)
    if (opts.suite_launch) {
        std::vector<double> single_samples;
        std::vector<double> batch_samples;
        for (int it = -warmup; it < iters; ++it) {
            auto t0 = Clock::now();
            pool.barrier_ping();
            auto t1 = Clock::now();
            if (it >= 0) single_samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

            auto b0 = Clock::now();
            for (int k = 0; k < 200; ++k) pool.barrier_ping();
            auto b1 = Clock::now();
            if (it >= 0) batch_samples.push_back(std::chrono::duration<double, std::micro>(b1 - b0).count() / 200.0);
        }
        auto ts_single = compute_timing_stats(single_samples, "us");
        auto ts_batch = compute_timing_stats(batch_samples, "us");
        roof.launch_floor_us = ts_batch.median;

        BenchmarkEntry e1;
        e1.id = "cpu0.launch.barrier_single";
        e1.suite = "launch";
        e1.name = "ThreadPool barrier (1x)";
        e1.backend = BackendKind::Cpu;
        e1.dtype = "none";
        e1.timing = ts_single;
        e1.metrics.bottleneck = BottleneckKind::LaunchBound;
        report.benchmarks.push_back(std::move(e1));

        BenchmarkEntry e2;
        e2.id = "cpu0.launch.barrier_200x_amort";
        e2.suite = "launch";
        e2.name = "ThreadPool barrier (200x amort)";
        e2.backend = BackendKind::Cpu;
        e2.dtype = "none";
        e2.timing = ts_batch;
        e2.metrics.bottleneck = BottleneckKind::LaunchBound;
        report.benchmarks.push_back(std::move(e2));
    }

    if (measured_peak_bw <= 0.0) measured_peak_bw = 45.0;

    // (d) LLM/DiT Matrix suite: Prefill GEMM + Decode GEMV
    if (opts.suite_gemm) {
        // Prefill GEMM (FP32 AVX2+FMA blocked microkernel)
        struct GemmCfg { int M, N, K; const char* tag; };
        auto gemms = calibration ? std::vector<GemmCfg>{{128, 512, 512, "128x512x512"}} : std::vector<GemmCfg>{
            {128, 2048, 2048, "128x2048x2048"},
            {512, 2048, 2048, "512x2048x2048"},
            {128, 4096, 4096, "128x4096x4096"}
        };
        if (!opts.quick) {
            gemms.push_back({512, 4096, 4096, "512x4096x4096"});
        }

        for (const auto& cfg : gemms) {
            std::vector<float> A(static_cast<size_t>(cfg.M) * cfg.K, 0.01f);
            std::vector<float> B(static_cast<size_t>(cfg.K) * cfg.N, 0.02f);
            std::vector<float> C(static_cast<size_t>(cfg.M) * cfg.N, 0.0f);

            std::vector<double> samples;
            const int n_it = opts.probe_iters(7, 11);
            for (int it = -warmup; it < n_it; ++it) {
                if (it >= 0) flush_cpu_cache();
                auto t0 = Clock::now();
                // Tile M by 4, N by 16 (AVX2 2x8 registers)
                pool.parallel_for([&](unsigned int tid, unsigned int nt) {
                    int m_blocks = (cfg.M + 3) / 4;
                    int b_per = (m_blocks + static_cast<int>(nt) - 1) / static_cast<int>(nt);
                    int mb0 = static_cast<int>(tid) * b_per;
                    int mb1 = std::min(m_blocks, mb0 + b_per);
                    for (int mb = mb0; mb < mb1; ++mb) {
                        int m0 = mb * 4;
                        int m_lim = std::min(4, cfg.M - m0);
                        for (int n0 = 0; n0 < cfg.N; n0 += 16) {
#ifdef INFERPEAK_CPU_AVX2
                            if (m_lim == 4 && n0 + 16 <= cfg.N) {
                                __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                                __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                                __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
                                __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
                                const float* a0 = A.data() + static_cast<size_t>(m0) * cfg.K;
                                const float* a1 = a0 + cfg.K;
                                const float* a2 = a1 + cfg.K;
                                const float* a3 = a2 + cfg.K;
                                for (int k = 0; k < cfg.K; ++k) {
                                    const float* bp = B.data() + static_cast<size_t>(k) * cfg.N + n0;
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
                                _mm256_storeu_ps(C.data() + static_cast<size_t>(m0) * cfg.N + n0, c00);
                                _mm256_storeu_ps(C.data() + static_cast<size_t>(m0) * cfg.N + n0 + 8, c01);
                                _mm256_storeu_ps(C.data() + static_cast<size_t>(m0 + 1) * cfg.N + n0, c10);
                                _mm256_storeu_ps(C.data() + static_cast<size_t>(m0 + 1) * cfg.N + n0 + 8, c11);
                                _mm256_storeu_ps(C.data() + static_cast<size_t>(m0 + 2) * cfg.N + n0, c20);
                                _mm256_storeu_ps(C.data() + static_cast<size_t>(m0 + 2) * cfg.N + n0 + 8, c21);
                                _mm256_storeu_ps(C.data() + static_cast<size_t>(m0 + 3) * cfg.N + n0, c30);
                                _mm256_storeu_ps(C.data() + static_cast<size_t>(m0 + 3) * cfg.N + n0 + 8, c31);
                                continue;
                            }
#endif
                            for (int m = m0; m < m0 + m_lim; ++m) {
                                for (int n = n0; n < std::min(cfg.N, n0 + 16); ++n) {
                                    float acc = 0.0f;
                                    for (int k = 0; k < cfg.K; ++k) {
                                        acc += A[static_cast<size_t>(m) * cfg.K + k] * B[static_cast<size_t>(k) * cfg.N + n];
                                    }
                                    C[static_cast<size_t>(m) * cfg.N + n] = acc;
                                }
                            }
                        }
                    }
                });
                auto t1 = Clock::now();
                double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                if (it >= 0) samples.push_back(us);
            }
            auto ts = compute_timing_stats(samples, "us");
            double flops = 2.0 * cfg.M * cfg.N * cfg.K;
            double bytes = 4.0 * (static_cast<double>(cfg.M) * cfg.K + static_cast<double>(cfg.K) * cfg.N + static_cast<double>(cfg.M) * cfg.N);
            double tflops = flops / (ts.median * 1e6);
            double ai = flops / bytes;
            measured_peak_fp32 = std::max(measured_peak_fp32, tflops);
            measured_peak_fp16 = std::max(measured_peak_fp16, tflops);

            BenchmarkEntry e;
            e.id = std::string("cpu0.gemm.fp32.") + cfg.tag;
            e.suite = "gemm";
            e.name = std::string("GEMM FP32 ") + cfg.tag;
            e.backend = BackendKind::Cpu;
            e.dtype = "fp32";
            e.shape = {{"M", cfg.M}, {"N", cfg.N}, {"K", cfg.K}};
            e.timing = ts;
            e.metrics.achieved_tflops = tflops;
            e.metrics.arithmetic_intensity_flops_per_byte = ai;
            e.metrics.bottleneck = BottleneckKind::ComputeBound;
            report.benchmarks.push_back(std::move(e));
        }

    }
    if (opts.suite_gemm && !calibration) {
        // Decode GEMV (M=1,4 across Qwen3/Llama dims in FP16, Q8_0, Q4_0) with interleaved timing
        struct GemvCfg { int N, K; const char* label; };
        std::vector<GemvCfg> gemvs = {
            {4096, 4096, "4096x4096"},
            {12288, 4096, "12288x4096"}
        };
        std::vector<int> m_list = opts.quick ? std::vector<int>{1, 4} : std::vector<int>{1, 2, 4, 8};

        for (const auto& g : gemvs) {
            int blocks_k = g.K / 32;
            std::vector<uint16_t> W_fp16(static_cast<size_t>(g.N) * g.K, fp32_to_fp16(0.01f));
            std::vector<uint16_t> scales(static_cast<size_t>(g.N) * blocks_k, fp32_to_fp16(0.02f));
            std::vector<int8_t> W_q8(static_cast<size_t>(g.N) * g.K, 3);
            std::vector<uint8_t> W_q4(static_cast<size_t>(g.N) * (g.K / 2), 0x35);

            for (int M : m_list) {
                std::vector<float> X(static_cast<size_t>(M) * g.K, 0.5f);
                std::vector<float> Y_fp16(static_cast<size_t>(M) * g.N, 0.0f);
                std::vector<float> Y_q8(static_cast<size_t>(M) * g.N, 0.0f);
                std::vector<float> Y_q4(static_cast<size_t>(M) * g.N, 0.0f);

                std::vector<double> s_fp16, s_q8, s_q4;
                const int n_it = opts.probe_iters(7, 13);
                for (int it = -warmup; it < n_it; ++it) {
                    // Interleaved A-B-C timing with cache flush
                    if (it >= 0) flush_cpu_cache();
                    auto a0 = Clock::now();
                    pool.parallel_for([&](unsigned int tid, unsigned int nt) {
                        int r_per = (g.N + static_cast<int>(nt) - 1) / static_cast<int>(nt);
                        int r0 = static_cast<int>(tid) * r_per;
                        int r1 = std::min(g.N, r0 + r_per);
                        for (int n = r0; n < r1; ++n) {
                            const uint16_t* wp = W_fp16.data() + static_cast<size_t>(n) * g.K;
                            for (int m = 0; m < M; ++m) {
                                const float* xp = X.data() + static_cast<size_t>(m) * g.K;
                                float acc = 0.0f;
#ifdef INFERPEAK_CPU_AVX2
                                __m256 vacc = _mm256_setzero_ps();
                                for (int k = 0; k < g.K; k += 8) {
                                    __m128i wh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + k));
                                    __m256 wf = _mm256_cvtph_ps(wh);
                                    __m256 xf = _mm256_loadu_ps(xp + k);
                                    vacc = _mm256_fmadd_ps(wf, xf, vacc);
                                }
                                float tmp[8];
                                _mm256_storeu_ps(tmp, vacc);
                                for (int i = 0; i < 8; ++i) acc += tmp[i];
#else
                                for (int k = 0; k < g.K; ++k) acc += fp16_to_fp32(wp[k]) * xp[k];
#endif
                                Y_fp16[static_cast<size_t>(m) * g.N + n] = acc;
                            }
                        }
                    });
                    auto a1 = Clock::now();
                    if (it >= 0) s_fp16.push_back(std::chrono::duration<double, std::micro>(a1 - a0).count());

                    if (it >= 0) flush_cpu_cache();
                    auto b0 = Clock::now();
                    pool.parallel_for([&](unsigned int tid, unsigned int nt) {
                        int r_per = (g.N + static_cast<int>(nt) - 1) / static_cast<int>(nt);
                        int r0 = static_cast<int>(tid) * r_per;
                        int r1 = std::min(g.N, r0 + r_per);
                        for (int n = r0; n < r1; ++n) {
                            const int8_t* qp = W_q8.data() + static_cast<size_t>(n) * g.K;
                            const uint16_t* sp = scales.data() + static_cast<size_t>(n) * blocks_k;
                            for (int m = 0; m < M; ++m) {
                                const float* xp = X.data() + static_cast<size_t>(m) * g.K;
                                float acc = 0.0f;
                                for (int b = 0; b < blocks_k; ++b) {
                                    float d = fp16_to_fp32(sp[b]);
                                    float bsum = 0.0f;
                                    const int8_t* qblk = qp + b * 32;
                                    const float* xblk = xp + b * 32;
#ifdef INFERPEAK_CPU_AVX2
                                    __m256 vacc = _mm256_setzero_ps();
                                    for (int k = 0; k < 32; k += 8) {
                                        __m128i qi8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qblk + k));
                                        __m256i qi32 = _mm256_cvtepi8_epi32(qi8);
                                        __m256 qf = _mm256_cvtepi32_ps(qi32);
                                        vacc = _mm256_fmadd_ps(qf, _mm256_loadu_ps(xblk + k), vacc);
                                    }
                                    float tmp[8];
                                    _mm256_storeu_ps(tmp, vacc);
                                    for (int i = 0; i < 8; ++i) bsum += tmp[i];
#else
                                    for (int k = 0; k < 32; ++k) bsum += static_cast<float>(qblk[k]) * xblk[k];
#endif
                                    acc += d * bsum;
                                }
                                Y_q8[static_cast<size_t>(m) * g.N + n] = acc;
                            }
                        }
                    });
                    auto b1 = Clock::now();
                    if (it >= 0) s_q8.push_back(std::chrono::duration<double, std::micro>(b1 - b0).count());

                    if (it >= 0) flush_cpu_cache();
                    auto c0 = Clock::now();
                    pool.parallel_for([&](unsigned int tid, unsigned int nt) {
                        int r_per = (g.N + static_cast<int>(nt) - 1) / static_cast<int>(nt);
                        int r0 = static_cast<int>(tid) * r_per;
                        int r1 = std::min(g.N, r0 + r_per);
                        for (int n = r0; n < r1; ++n) {
                            const uint8_t* qp = W_q4.data() + static_cast<size_t>(n) * (g.K / 2);
                            const uint16_t* sp = scales.data() + static_cast<size_t>(n) * blocks_k;
                            for (int m = 0; m < M; ++m) {
                                const float* xp = X.data() + static_cast<size_t>(m) * g.K;
                                float acc = 0.0f;
                                for (int b = 0; b < blocks_k; ++b) {
                                    float d = fp16_to_fp32(sp[b]);
                                    float bsum = 0.0f;
                                    const uint8_t* qblk = qp + b * 16;
                                    const float* xblk = xp + b * 32;
#ifdef INFERPEAK_CPU_AVX2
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
                                    float tmp[8];
                                    _mm256_storeu_ps(tmp, vacc);
                                    for (int i = 0; i < 8; ++i) bsum += tmp[i];
#else
                                    for (int k = 0; k < 16; ++k) {
                                        uint8_t byte = qblk[k];
                                        int v0 = static_cast<int>(byte & 0x0Fu) - 8;
                                        int v1 = static_cast<int>((byte >> 4) & 0x0Fu) - 8;
                                        bsum += static_cast<float>(v0) * xblk[k] + static_cast<float>(v1) * xblk[k + 16];
                                    }
#endif
                                    acc += d * bsum;
                                }
                                Y_q4[static_cast<size_t>(m) * g.N + n] = acc;
                            }
                        }
                    });
                    auto c1 = Clock::now();
                    if (it >= 0) s_q4.push_back(std::chrono::duration<double, std::micro>(c1 - c0).count());
                }

                auto emit_gemv = [&](const char* dtype_name, const std::vector<double>& smp, double bytes_per_weight, double model_gb_8b) {
                    auto ts = compute_timing_stats(smp, "us");
                    double bytes = static_cast<double>(g.N) * g.K * bytes_per_weight + 4.0 * (static_cast<double>(M) * g.K + static_cast<double>(M) * g.N);
                    double flops = 2.0 * M * g.N * g.K;
                    double bw_gbps = bytes / (ts.median * 1000.0);
                    double tflops = flops / (ts.median * 1e6);
                    double ai = flops / bytes;
                    double tok_s = (bw_gbps / model_gb_8b) * M;

                    BenchmarkEntry e;
                    e.id = std::string("cpu0.gemv.") + dtype_name + ".m" + std::to_string(M) + "." + g.label;
                    e.suite = "gemv";
                    e.name = std::string("GEMV ") + dtype_name + " M=" + std::to_string(M) + " " + g.label;
                    e.backend = BackendKind::Cpu;
                    e.dtype = dtype_name;
                    e.shape = {{"M", M}, {"N", g.N}, {"K", g.K}};
                    e.timing = ts;
                    e.metrics.achieved_bandwidth_gbps = bw_gbps;
                    e.metrics.achieved_tflops = tflops;
                    e.metrics.theoretical_ceiling_pct = 100.0 * bw_gbps / std::max(1.0, measured_peak_bw);
                    e.metrics.arithmetic_intensity_flops_per_byte = ai;
                    e.metrics.decode_tok_per_s = tok_s;
                    e.metrics.bottleneck = BottleneckKind::BandwidthBound;
                    report.benchmarks.push_back(std::move(e));
                };

                emit_gemv("fp16", s_fp16, 2.0, 16.0);
                emit_gemv("q8_0", s_q8, 34.0 / 32.0, 8.5);
                emit_gemv("q4_0", s_q4, 18.0 / 32.0, 4.5);
            }
        }
    }

    // (e) Context-scaling probe (512 -> 64K): GQA KV scan vs GatedDeltaNet recurrent update
    if (opts.suite_context) {
        const std::vector<int> seq_lens = opts.quick
            ? std::vector<int>{512, 2048, 8192, 32768, 65536}
            : std::vector<int>{512, 1024, 2048, 4096, 8192, 16384, 32768, 65536};
        const int n_q_heads = 32;
        const int n_kv_heads = 8;
        const int head_dim = 128;
        const int gdn_heads = 16;

        std::vector<uint16_t> kv_k(static_cast<size_t>(n_kv_heads) * 65536 * head_dim, fp32_to_fp16(0.01f));
        std::vector<uint16_t> kv_v(static_cast<size_t>(n_kv_heads) * 65536 * head_dim, fp32_to_fp16(0.01f));
        std::vector<float> q_vec(static_cast<size_t>(n_q_heads) * head_dim, 0.02f);
        std::vector<float> out_gqa(static_cast<size_t>(n_q_heads) * head_dim, 0.0f);

        std::vector<float> gdn_state(static_cast<size_t>(gdn_heads) * head_dim * head_dim, 0.001f);
        std::vector<float> gdn_k(static_cast<size_t>(gdn_heads) * head_dim, 0.01f);
        std::vector<float> gdn_v(static_cast<size_t>(gdn_heads) * head_dim, 0.02f);
        std::vector<float> gdn_q(static_cast<size_t>(gdn_heads) * head_dim, 0.02f);
        std::vector<float> gdn_out(static_cast<size_t>(gdn_heads) * head_dim, 0.0f);

        for (int seq : seq_lens) {
            std::vector<double> s_gqa, s_gdn;
            const int n_it = opts.probe_iters(7, 13);
            for (int it = -warmup; it < n_it; ++it) {
                if (it >= 0) flush_cpu_cache();
                auto t0 = Clock::now();
                pool.parallel_for([&](unsigned int tid, unsigned int nt) {
                    int h_per = (n_q_heads + static_cast<int>(nt) - 1) / static_cast<int>(nt);
                    int h0 = static_cast<int>(tid) * h_per;
                    int h1 = std::min(n_q_heads, h0 + h_per);
                    for (int h = h0; h < h1; ++h) {
                        int kvh = h / (n_q_heads / n_kv_heads);
                        const uint16_t* k_base = kv_k.data() + static_cast<size_t>(kvh) * seq * head_dim;
                        const uint16_t* v_base = kv_v.data() + static_cast<size_t>(kvh) * seq * head_dim;
                        const float* qh = q_vec.data() + static_cast<size_t>(h) * head_dim;
                        float acc_out[128] = {};
                        float m_max = -1e30f;
                        float l_sum = 0.0f;
                        for (int s = 0; s < seq; ++s) {
                            const uint16_t* ks = k_base + static_cast<size_t>(s) * head_dim;
                            const uint16_t* vs = v_base + static_cast<size_t>(s) * head_dim;
                            float score = 0.0f;
                            for (int d = 0; d < head_dim; ++d) score += qh[d] * fp16_to_fp32(ks[d]);
                            float new_m = std::max(m_max, score);
                            float alpha = std::exp(m_max - new_m);
                            float p = std::exp(score - new_m);
                            l_sum = l_sum * alpha + p;
                            for (int d = 0; d < head_dim; ++d) {
                                acc_out[d] = acc_out[d] * alpha + p * fp16_to_fp32(vs[d]);
                            }
                            m_max = new_m;
                        }
                        float inv = 1.0f / std::max(l_sum, 1e-6f);
                        for (int d = 0; d < head_dim; ++d) out_gqa[static_cast<size_t>(h) * head_dim + d] = acc_out[d] * inv;
                    }
                });
                auto t1 = Clock::now();
                if (it >= 0) s_gqa.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

                if (it >= 0) flush_cpu_cache();
                auto g0 = Clock::now();
                pool.parallel_for([&](unsigned int tid, unsigned int nt) {
                    int h_per = (gdn_heads + static_cast<int>(nt) - 1) / static_cast<int>(nt);
                    int h0 = static_cast<int>(tid) * h_per;
                    int h1 = std::min(gdn_heads, h0 + h_per);
                    for (int h = h0; h < h1; ++h) {
                        float* S = gdn_state.data() + static_cast<size_t>(h) * head_dim * head_dim;
                        const float* k = gdn_k.data() + static_cast<size_t>(h) * head_dim;
                        const float* v = gdn_v.data() + static_cast<size_t>(h) * head_dim;
                        const float* q = gdn_q.data() + static_cast<size_t>(h) * head_dim;
                        float decay = 0.98f;
                        float beta = 0.15f;
                        for (int j = 0; j < head_dim; ++j) {
                            float sk = 0.0f;
                            for (int i = 0; i < head_dim; ++i) sk += S[i * head_dim + j] * k[i];
                            float delta = beta * (v[j] - decay * sk);
                            float oq = 0.0f;
                            for (int i = 0; i < head_dim; ++i) {
                                float s_new = decay * S[i * head_dim + j] + k[i] * delta;
                                S[i * head_dim + j] = s_new;
                                oq += s_new * q[i];
                            }
                            gdn_out[static_cast<size_t>(h) * head_dim + j] = oq;
                        }
                    }
                });
                auto g1 = Clock::now();
                if (it >= 0) s_gdn.push_back(std::chrono::duration<double, std::micro>(g1 - g0).count());
            }

            auto ts_gqa = compute_timing_stats(s_gqa, "us");
            auto ts_gdn = compute_timing_stats(s_gdn, "us");

            uint64_t gqa_bytes = 2ULL * n_kv_heads * seq * head_dim * 2ULL;
            double gqa_bw = static_cast<double>(gqa_bytes) / (ts_gqa.median * 1000.0);
            double gqa_flops = 4.0 * n_q_heads * seq * head_dim;

            BenchmarkEntry egqa;
            egqa.id = "cpu0.context.gqa_kv.seq" + std::to_string(seq);
            egqa.suite = "context";
            egqa.name = "GQA KV scan seq=" + std::to_string(seq);
            egqa.backend = BackendKind::Cpu;
            egqa.dtype = "fp16";
            egqa.shape = {{"seq_len", seq}, {"kv_heads", n_kv_heads}, {"q_heads", n_q_heads}, {"head_dim", head_dim}};
            egqa.timing = ts_gqa;
            egqa.metrics.achieved_bandwidth_gbps = gqa_bw;
            egqa.metrics.arithmetic_intensity_flops_per_byte = gqa_flops / static_cast<double>(gqa_bytes);
            egqa.metrics.bottleneck = BottleneckKind::BandwidthBound;
            report.benchmarks.push_back(std::move(egqa));

            uint64_t gdn_bytes = 2ULL * gdn_heads * head_dim * head_dim * sizeof(float);
            double gdn_bw = static_cast<double>(gdn_bytes) / (ts_gdn.median * 1000.0);
            double gdn_flops = 6.0 * gdn_heads * head_dim * head_dim;

            BenchmarkEntry egdn;
            egdn.id = "cpu0.context.gated_deltanet.seq" + std::to_string(seq);
            egdn.suite = "context";
            egdn.name = "GatedDeltaNet step seq=" + std::to_string(seq);
            egdn.backend = BackendKind::Cpu;
            egdn.dtype = "fp32";
            egdn.shape = {{"seq_len", seq}, {"heads", gdn_heads}, {"head_dim", head_dim}};
            egdn.timing = ts_gdn;
            egdn.metrics.achieved_bandwidth_gbps = gdn_bw;
            egdn.metrics.arithmetic_intensity_flops_per_byte = gdn_flops / static_cast<double>(gdn_bytes);
            egdn.metrics.speedup_vs_baseline = ts_gqa.median / std::max(1e-6, ts_gdn.median);
            egdn.metrics.baseline_id = "cpu0.context.gqa_kv.seq" + std::to_string(seq);
            egdn.metrics.bottleneck = BottleneckKind::BandwidthBound;
            report.benchmarks.push_back(std::move(egdn));
        }
    }

    (void)sink_acc;
    roof.measured_peak_bw_gbps = measured_peak_bw;
    roof.measured_peak_tflops_fp32 = measured_peak_fp32;
    roof.measured_peak_tflops_fp16 = measured_peak_fp16;
    if (measured_peak_bw > 0.0) {
        roof.ridge_point_fp32 = (measured_peak_fp32 * 1000.0) / measured_peak_bw;
        roof.ridge_point_fp16 = (measured_peak_fp16 * 1000.0) / measured_peak_bw;
    }
    report.rooflines.push_back(std::move(roof));
    for (auto& d : report.devices) {
        if (d.backend == BackendKind::Cpu && d.index == 0) {
            d.peak_bandwidth_gbps = measured_peak_bw;
            d.peak_tflops_fp32 = measured_peak_fp32;
            d.peak_tflops_fp16 = measured_peak_fp16;
        }
    }
}

void run_cpu_benchmarks(const RunOptions& opts, const HostInfo& host, RunReport& report) {
    run_cpu_benchmarks_impl(opts, host, report, false);
}

void probe_cpu_ceilings(const HostInfo& host, DeviceProfile& profile) {
    profile.host_ram_mb = host.ram_mb;
    ThreadPool pool(static_cast<unsigned int>(std::clamp(host.cpu_cores, 1, 32)));
    auto measure = [](auto&& run) {
        run();
        std::vector<double> samples;
        for (int i = 0; i < 3; ++i) {
            const auto start = Clock::now();
            run();
            samples.push_back(std::chrono::duration<double>(Clock::now() - start).count());
        }
        std::sort(samples.begin(), samples.end());
        return samples[1];
    };
    {
        constexpr size_t bytes = 256ULL * 1024 * 1024;
        const std::vector<uint8_t> src(bytes, 0x5a);
        std::vector<uint8_t> dst(bytes);
        const double seconds = measure([&]() { parallel_memcpy(pool, dst.data(), src.data(), bytes); });
        if (seconds > 0.0) profile.cpu_ddr_bw_gbps = 2.0 * bytes / (seconds * 1e9);
    }

    // Keep the weight set larger than LLC and the input vector small enough to stay hot.
    constexpr size_t rows = 65536, columns = 4096, blocks_per_row = columns / 32;
    Q4Block block{fp32_to_fp16(0.02f), {}};
    std::fill_n(block.quants, 16, 0x35);
    const std::vector<Q4Block> weights(rows * blocks_per_row, block);
    std::vector<int8_t> input(columns);
    for (size_t i = 0; i < columns; ++i) input[i] = static_cast<int8_t>(static_cast<int>(i % 127) - 62);
    std::vector<float> output(rows);
    const double seconds = measure([&]() {
        pool.parallel_for([&](unsigned int tid, unsigned int nt) {
            for (size_t row = rows * tid / nt; row < rows * (tid + 1) / nt; ++row) {
                output[row] = q4_dot(weights.data() + row * blocks_per_row, input.data(), blocks_per_row);
            }
        });
    });
    if (seconds > 0.0) profile.cpu_q4_gemv_gbps = weights.size() * sizeof(Q4Block) / (seconds * 1e9);
}

DeviceProfile probe_cpu_profile(const HostInfo& host) {
    RunOptions opts;
    opts.quick = true;
    opts.warmup_iters = 1;
    opts.measured_iters = 3;
    opts.suite_transfer = false;
    opts.suite_cache = opts.suite_launch = opts.suite_context = false;
    RunReport report;
    report.generated_at = utc_now_iso8601();
    report.host = host;
    run_cpu_benchmarks_impl(opts, host, report, true);
    auto profile = make_device_profile(report, discover_cpu_devices(host).front());
    probe_cpu_ceilings(host, profile);
    profile.measured_hbm_bw_gbps = profile.cpu_ddr_bw_gbps;
    return profile;
}

} // namespace inferpeak
