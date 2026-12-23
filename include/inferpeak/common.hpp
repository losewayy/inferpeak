#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace inferpeak {

inline constexpr const char* kVersion = "0.2.0";

inline std::string format_device_uuid(const void* data) {
    static constexpr char hex[] = "0123456789abcdef";
    const auto* bytes = static_cast<const unsigned char*>(data);
    std::string uuid;
    for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) uuid += '-';
        uuid += hex[bytes[i] >> 4];
        uuid += hex[bytes[i] & 15];
    }
    return uuid;
}

enum class BackendKind {
    Cuda,
    Vulkan,
    Cpu,
    Pytorch,
    Triton,
};

inline const char* to_string(BackendKind b) {
    switch (b) {
        case BackendKind::Cuda: return "cuda";
        case BackendKind::Vulkan: return "vulkan";
        case BackendKind::Cpu: return "cpu";
        case BackendKind::Pytorch: return "pytorch";
        case BackendKind::Triton: return "triton";
    }
    return "cpu";
}

enum class SuiteKind {
    Transfer,
    Cache,
    Launch,
    Gemm,
    Gemv,
    Context,
    Llm,
};

inline const char* to_string(SuiteKind s) {
    switch (s) {
        case SuiteKind::Transfer: return "transfer";
        case SuiteKind::Cache: return "cache";
        case SuiteKind::Launch: return "launch";
        case SuiteKind::Gemm: return "gemm";
        case SuiteKind::Gemv: return "gemv";
        case SuiteKind::Context: return "context";
        case SuiteKind::Llm: return "llm";
    }
    return "transfer";
}

enum class BottleneckKind {
    ComputeBound,
    BandwidthBound,
    LaunchBound,
    Balanced,
};

inline const char* to_string(BottleneckKind b) {
    switch (b) {
        case BottleneckKind::ComputeBound: return "compute_bound";
        case BottleneckKind::BandwidthBound: return "bandwidth_bound";
        case BottleneckKind::LaunchBound: return "launch_bound";
        case BottleneckKind::Balanced: return "balanced";
    }
    return "balanced";
}

inline const char* to_display(BottleneckKind b) {
    switch (b) {
        case BottleneckKind::ComputeBound: return "Compute-bound";
        case BottleneckKind::BandwidthBound: return "Bandwidth-bound";
        case BottleneckKind::LaunchBound: return "Launch-bound";
        case BottleneckKind::Balanced: return "Balanced";
    }
    return "Balanced";
}

struct ClockTempSample {
    double timestamp_ms = 0.0;
    std::optional<double> sm_clock_mhz;
    std::optional<double> mem_clock_mhz;
    std::optional<double> temp_c;
    std::optional<double> power_w;
    std::optional<std::string> pstate;
};

struct BootstrapCI {
    double level = 0.95;
    double low = 0.0;
    double high = 0.0;
    int resamples = 1000;
};

struct GraphSplitStats {
    double host_launch_overhead_us = 0.0;
    double pure_kernel_us = 0.0;
    double end_to_end_us = 0.0;
    std::optional<double> speedup_factor;
};

struct TimingStats {
    std::string unit = "us";
    int samples_count = 0;
    double median = 0.0;
    double iqr = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double mean = 0.0;
    double min = 0.0;
    double max = 0.0;
    double std = 0.0;
    BootstrapCI bootstrap_ci;
    std::optional<GraphSplitStats> graph_split;
    std::vector<ClockTempSample> clock_temp_samples;
};

struct BenchmarkMetrics {
    std::optional<double> achieved_tflops;
    std::optional<double> achieved_bandwidth_gbps;
    std::optional<double> theoretical_ceiling_pct;
    std::optional<double> arithmetic_intensity_flops_per_byte;
    std::optional<BottleneckKind> bottleneck;
    std::optional<double> decode_tok_per_s;
    std::optional<double> speedup_vs_baseline;
    std::optional<std::string> baseline_id;
    std::map<std::string, double> extra_numbers;
    std::map<std::string, std::string> extra_strings;
};

struct BenchmarkEntry {
    std::string id;
    std::string suite;
    std::string name;
    BackendKind backend = BackendKind::Cpu;
    int device_index = 0;
    std::string dtype;
    std::map<std::string, int64_t> shape;
    std::optional<std::vector<int64_t>> shape_dimensions;
    std::string device_uuid;
    std::optional<TimingStats> timing;
    BenchmarkMetrics metrics;
    std::string status = "pass"; // pass | fail | skip
    std::string notes;
    bool expected_skip = false;
    std::string skip_reason;
};

struct HostInfo {
    std::string os;
    std::string arch;
    std::string cpu_model;
    int cpu_cores = 1;
    double ram_mb = 0.0;
    bool avx2 = false;
    bool fma = false;
    bool f16c = false;
    bool avx512 = false;
};

struct DeviceInfo {
    int index = 0;
    std::string name;
    BackendKind backend = BackendKind::Cpu;
    std::string vendor;
    std::string pci_bus_id;
    std::string device_uuid;
    std::string driver_version;
    std::string runtime_version;
    std::string compute_capability;
    uint64_t l2_cache_bytes = 0;
    uint64_t shared_mem_per_sm_bytes = 0;
    bool l2_size_heuristic = false;
    double vram_total_mb = 0.0;
    int sm_count = 0;
    int subgroup_size = 0;
    bool cooperative_matrix = false;
    bool vk_supports_int_dot = false;
    double peak_tflops_fp16 = 0.0;
    double peak_tflops_fp32 = 0.0;
    double peak_bandwidth_gbps = 0.0;
    // Extended diagnostics
    bool fp16_storage = false;
    bool int8_storage = false;
    bool timestamp_supported = false;
    bool rebar_host_visible_vram = false;
    std::string coop_matrix_summary;
    std::string notes;
};

struct NvmlTelemetrySummary {
    bool available = false;
    std::string gpu_name;
    std::string driver_version;
    std::optional<double> temp_c_start;
    std::optional<double> temp_c_end;
    std::optional<double> sm_clock_mhz_start;
    std::optional<double> sm_clock_mhz_end;
    std::optional<double> mem_clock_mhz_start;
    std::optional<double> mem_clock_mhz_end;
    std::optional<double> power_w_avg;
    std::vector<std::string> throttle_reasons;
};

struct MethodologyInfo {
    bool l2_flush_enabled = true;
    uint64_t l2_flush_buffer_bytes = 0;
    uint64_t device_l2_bytes = 0;
    bool interleaved_ab_enabled = true;
    std::string interleaved_pattern = "ABAB";
    int warmup_iters = 5;
    int measured_iters = 25;
    std::string timer_backend = "hybrid";
};

struct MmqMeasurement {
    std::string dtype;
    int m = 0, n = 0, k = 0;
    int candidate_id = -1, shared_bytes = 0;
    bool l2_resident = false;
    double median_us = 0.0;
    std::string stable_candidate_id;

    bool operator==(const MmqMeasurement&) const = default;
};

struct StorageProfile {
    std::optional<double> rand4k_read_us;
    std::optional<double> concurrent_read_64k_gbps;
    std::optional<double> concurrent_read_256k_gbps;
    uint64_t probe_bytes = 0;
    bool direct_io = false;
};

struct DeviceProfile {
    std::string generated_at;
    std::string device_name;
    BackendKind backend = BackendKind::Cpu;
    int device_index = 0;
    std::string device_uuid;
    std::string compute_capability;
    int sm_count = 0;
    double vram_total_mb = 0.0; // MiB, like DeviceInfo
    double measured_hbm_bw_gbps = 0.0;
    double measured_vram_copy_bw_gbps = 0.0;
    double measured_l2_bw_gbps = 0.0;
    uint64_t empirical_l1_kb = 0;
    uint64_t empirical_l2_bytes = 0;
    uint64_t reported_l2_bytes = 0;
    uint64_t heuristic_l2_bytes = 0;

    uint64_t l2_size_bytes() const {
        return empirical_l2_bytes ? empirical_l2_bytes : reported_l2_bytes ? reported_l2_bytes : heuristic_l2_bytes;
    }

    const char* l2_size_source() const {
        if (empirical_l2_bytes) return "empirical";
        if (reported_l2_bytes) return "reported";
        return heuristic_l2_bytes ? "heuristic" : "unavailable";
    }

    double measured_fp16_tc_tflops = 0.0;
    double measured_int8_tc_tflops = 0.0;
    double measured_fp32_tflops = 0.0;
    double measured_bf16_tc_tflops = 0.0;
    double measured_fp8_tc_tflops = 0.0;
    double measured_fp4_tc_tflops = 0.0;
    double measured_dp4a_tops = 0.0;
    double measured_dp4a_gemv_gbps = 0.0;
    double launch_floor_us = 0.0;
    double graph_replay_us = 0.0;
    bool recommend_cuda_graph = false;
    int mmq_crossover_m = 0;
    int preferred_gemv_warps = 0;
    int preferred_gemv_rows_per_warp = 0;
    int preferred_mmq_tile_m = 0;
    int preferred_mmq_tile_n = 0;
    int preferred_vk_gemv_rows = 0;
    bool vk_supports_int_dot = false;
    bool calibrated = false;
    std::string mmq_implementation;
    std::vector<MmqMeasurement> mmq_measurements;
    double host_ram_mb = 0.0; // MiB, like HostInfo::ram_mb
    double cpu_ddr_bw_gbps = 0.0;
    double cpu_q4_gemv_gbps = 0.0;
    double pcie_h2d_gbps = 0.0;
    double pcie_d2h_gbps = 0.0;
    double pcie_latency_us = 0.0;
    double pcie_h2d_latency_us = 0.0;
    double pcie_d2h_latency_us = 0.0;
    std::string pcie_latency_source;
    std::optional<StorageProfile> storage;
};

struct RunReport {
    std::string generated_at;
    std::string command_line;
    HostInfo host;
    std::vector<DeviceInfo> devices;
    NvmlTelemetrySummary nvml;
    MethodologyInfo methodology;
    std::vector<DeviceProfile> device_profiles;
    std::vector<BenchmarkEntry> benchmarks;
    std::optional<StorageProfile> storage;
};

struct RunOptions {
    bool run_cuda = true;
    bool run_vulkan = true;
    bool run_cpu = true;
    int device_index = -1; // CUDA ordinal, or Vulkan ordinal for a Vulkan-only run
    int vulkan_device_filter = -1; // -1 = all Vulkan devices
    bool suite_transfer = true;
    bool suite_cache = true;
    bool suite_launch = true;
    bool suite_gemm = true;
    bool suite_context = true;
    bool suite_llm = true;
    bool quick = false;
    bool calibration_only = false;
    std::string mmq_measurements_file;
    bool list_devices = false;
    int warmup_iters = 5;
    int measured_iters = 25;
    bool explicit_iters = false;

    int probe_iters(int quick_default, int full_default) const {
        return explicit_iters ? measured_iters : std::min(measured_iters, quick ? quick_default : full_default);
    }
    std::string out_json;
    std::string out_md;
    std::string out_html;
    std::string out_profile;
    std::string profile_dir;
    std::string compare_base_json;
    std::string diff_base_json;
    std::string diff_target_json;
    std::string command_line;
    bool run_storage_probe = false;
    std::string storage_probe_dir;
};

// NVML dynamic loader
class NvmlSession {
public:
    explicit NvmlSession(const std::string& pci_bus_id);
    ~NvmlSession();
    NvmlSession(const NvmlSession&) = delete;
    NvmlSession& operator=(const NvmlSession&) = delete;

    bool is_available() const { return available_; }
    bool matches_pci_bus_id(std::string_view pci_bus_id) const;
    ClockTempSample sample(double timestamp_ms) const;
    std::string gpu_name() const { return gpu_name_; }
    std::string driver_version() const { return driver_version_; }

private:
    bool available_ = false;
    std::string pci_bus_id_;
    void* lib_ = nullptr;
    void* dev_ = nullptr;
    std::string gpu_name_;
    std::string driver_version_;
};

} // namespace inferpeak
