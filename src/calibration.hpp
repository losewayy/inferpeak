#pragma once

#include "inferpeak/stats.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <tuple>

namespace inferpeak {

inline constexpr int kCalibrationWarmups = 2;
inline constexpr int kCalibrationSamples = 7;
inline constexpr int kCalibrationWidth = 4096;
inline constexpr int kCrossoverRows[] = {2, 4, 8, 12, 16};
inline constexpr std::string_view kCudaGemvLayoutProbe = "gemv_layout_cold";
inline constexpr std::string_view kLegacyMmqImplementation = "fusionrt.codec-mmq-int8.v1";
inline constexpr std::string_view kMmqImplementation = "fusionrt.codec-mmq-int8.v2";

inline bool positive_finite(double value) {
    return std::isfinite(value) && value > 0.0;
}

inline constexpr uint64_t cache_multiple(uint64_t bytes, uint64_t factor) {
    constexpr auto limit = std::numeric_limits<uint64_t>::max();
    return bytes > limit / factor ? limit : bytes * factor;
}

inline constexpr uint64_t cold_read_bytes(BackendKind backend, uint64_t reported_l2_bytes) {
    const uint64_t floor = (backend == BackendKind::Cuda ? 128 : 64) * 1024 * 1024;
    return std::max(floor, cache_multiple(reported_l2_bytes, 4));
}

enum class ProbeAllocation { Ready, MemoryLimit, Failed };

struct ProbeCapacity {
    uint64_t bytes = 0;
    bool memory_limited = true;
};

template <typename Size, typename Allocate>
ProbeCapacity allocate_probe_ladder(const std::vector<Size>& rungs, Allocate allocate) {
    for (auto it = rungs.rbegin(); it != rungs.rend(); ++it) {
        const auto result = allocate(*it);
        if (result == ProbeAllocation::Ready) return {*it, true};
        if (result == ProbeAllocation::Failed) return {0, false};
    }
    return {};
}

struct CeilingField {
    const char* name;
    double DeviceProfile::*member;
};

inline constexpr CeilingField kRooflineCeilings[] = {
    {"hbm_bw_gbs", &DeviceProfile::measured_hbm_bw_gbps},
    {"l2_bw_gbs", &DeviceProfile::measured_l2_bw_gbps},
    {"fp16_tflops", &DeviceProfile::measured_fp16_tc_tflops},
    {"fp32_tflops", &DeviceProfile::measured_fp32_tflops},
    {"int8_tops", &DeviceProfile::measured_int8_tc_tflops},
    {"bf16_tflops", &DeviceProfile::measured_bf16_tc_tflops},
    {"fp8_tflops", &DeviceProfile::measured_fp8_tc_tflops},
    {"fp4_tflops", &DeviceProfile::measured_fp4_tc_tflops},
    {"dp4a_tops", &DeviceProfile::measured_dp4a_tops},
    {"dp4a_gemv_gbs", &DeviceProfile::measured_dp4a_gemv_gbps},
    {"vram_copy_bw_gbs", &DeviceProfile::measured_vram_copy_bw_gbps},
    {"launch_floor_us", &DeviceProfile::launch_floor_us},
};

inline std::optional<double> timing_us(double value, std::string_view unit) {
    if (unit == "ns") value /= 1000;
    else if (unit == "ms") value *= 1000;
    else if (unit != "us") return std::nullopt;
    if (!std::isfinite(value) || value < 0.0) return std::nullopt;
    return value;
}

inline std::optional<double> median_us(const TimingStats& timing) {
    const auto value = timing_us(timing.median, timing.unit);
    if (!value || *value == 0.0) return std::nullopt;
    return value;
}

inline bool is_mmq_key(std::string_view name) {
    return name == "candidate_id" || name == "stable_candidate_id" || name == "candidate_key";
}

// v2 keeps the original IDs and adds the expanded tile. Stable IDs identify exported candidates.
inline constexpr std::string_view kMmqCandidateKeys[] = {
    "m16n32k256-w1x1-s2",       "m32n32k256-w2x1-s2",      "m32n64k128-w2x2-s2",
    "m64n32k128-w4x1-s2",       "m64n64k128-w2x2-s2",      "m64n64k256-w2x2-s2",
    "m64n64k128-w4x1-s2",       "m64n128k128-w4x2-s2",     "m128n64k128-w2x2-s2",
    "m128n96k128-w4x2-s2",      "m128n128k128-w4x2-s2",    "m128n96k128-w4x3-s2",
    "m128n128k128-w4x4-s2",     "m64n128k128-w4x2-s1",     "m128n64k128-w4x2-s1",
    "m128n96k128-w4x2-s1",      "m128n128k128-w8x2-s1",    "m128n128k128-w4x2-s1",
    "m128n128k128-w4x4-s1-expanded",
};

inline constexpr size_t mmq_candidate_count(std::string_view implementation) {
    if (implementation == kLegacyMmqImplementation) return 18;
    if (implementation == kMmqImplementation) return std::size(kMmqCandidateKeys);
    return 0;
}

inline bool normalize_mmq_measurement(MmqMeasurement& sample, std::string_view implementation) {
    const auto count = mmq_candidate_count(implementation);
    if (!count) return false;
    const auto candidate_end = std::begin(kMmqCandidateKeys) + count;
    constexpr std::string_view formats[] = {"Q4_A", "Q4_K", "Q4_KA", "Q5_K", "Q5_KA", "Q6_K", "Q6_A", "Q8_A"};
    for (auto& c : sample.dtype) {
        if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    }
    if (std::find(std::begin(formats), std::end(formats), sample.dtype) == std::end(formats) ||
        (implementation == kLegacyMmqImplementation && sample.dtype == "Q5_KA") ||
        sample.m <= 0 || sample.n <= 0 || sample.k <= 0 || sample.k % 256 ||
        sample.shared_bytes <= 0 || !positive_finite(sample.median_us)) return false;
    if (!sample.stable_candidate_id.empty()) {
        const auto key = std::find(std::begin(kMmqCandidateKeys), candidate_end, sample.stable_candidate_id);
        if (key == candidate_end) return false;
        const auto id = static_cast<int>(key - std::begin(kMmqCandidateKeys));
        if (sample.candidate_id != -1 && sample.candidate_id != id) return false;
        sample.candidate_id = id;
    }
    if (sample.candidate_id < 0 || static_cast<size_t>(sample.candidate_id) >= count) return false;
    sample.stable_candidate_id = kMmqCandidateKeys[sample.candidate_id];
    return true;
}

std::optional<MmqMeasurement> mmq_measurement(const BenchmarkEntry& entry);

inline auto mmq_candidate_identity(const MmqMeasurement& sample) {
    return std::tie(sample.dtype, sample.m, sample.n, sample.k, sample.l2_resident, sample.candidate_id);
}

// A failed context dispatch has no usable throughput or paired speedup.
inline void record_context_metrics(BenchmarkEntry& gqa, uint64_t gqa_bytes, double gqa_flops,
                                   BenchmarkEntry& gdn, uint64_t gdn_bytes, double gdn_flops) {
    const auto record = [](BenchmarkEntry& entry, uint64_t bytes, double flops) -> std::optional<double> {
        if (!entry.timing || entry.timing->samples_count <= 0 || entry.status != "pass") return std::nullopt;
        const auto us = median_us(*entry.timing);
        if (!us) return std::nullopt;
        const double bandwidth = (bytes / 1000.0) / *us;
        if (!positive_finite(bandwidth)) return std::nullopt;
        entry.metrics.achieved_bandwidth_gbps = bandwidth;
        entry.metrics.arithmetic_intensity_flops_per_byte = flops / bytes;
        entry.metrics.bottleneck = BottleneckKind::BandwidthBound;
        return us;
    };
    const auto gqa_us = record(gqa, gqa_bytes, gqa_flops);
    const auto gdn_us = record(gdn, gdn_bytes, gdn_flops);
    if (gqa_us && gdn_us) {
        const double speedup = *gqa_us / *gdn_us;
        if (positive_finite(speedup)) {
            gdn.metrics.speedup_vs_baseline = speedup;
            gdn.metrics.baseline_id = gqa.id;
        }
    }
}

inline void mark_probe_unavailable(BenchmarkEntry& entry, bool optional, std::string reason) {
    entry.status = optional ? "skip" : "fail";
    entry.notes = std::move(reason);
    entry.expected_skip = optional;
    if (optional) entry.skip_reason = "memory_budget";
}

void remove_conflicting_mmq_measurements(std::vector<MmqMeasurement>& samples);

inline BenchmarkEntry calibration_entry(const DeviceInfo& device, std::string_view probe,
                                        std::string suffix, std::string name, std::string dtype, int m) {
    BenchmarkEntry e;
    e.id = std::string(to_string(device.backend)) + std::to_string(device.index) +
           ".calibration." + std::string(probe) + "." + suffix;
    e.suite = "calibration";
    e.name = std::move(name);
    e.backend = device.backend;
    e.device_index = device.index;
    e.dtype = std::move(dtype);
    e.shape = {{"M", m}, {"N", kCalibrationWidth}, {"K", kCalibrationWidth}};
    e.metrics.extra_strings["probe"] = probe;
    return e;
}

// Rotate the starting candidate each round so clock changes affect the whole race.
template <typename Time>
void measure_race(std::span<BenchmarkEntry> entries, Time time_us) {
    std::vector<std::vector<double>> samples(entries.size());
    for (int round = 0; round < kCalibrationWarmups + kCalibrationSamples; ++round) {
        for (size_t offset = 0; offset < entries.size(); ++offset) {
            const auto i = (round + offset) % entries.size();
            if (entries[i].status != "pass") continue;
            const double us = time_us(i);
            if (!std::isfinite(us) || us <= 0.0) {
                entries[i].status = "fail";
                entries[i].notes = "Calibration dispatch or timing failed";
            } else if (round >= kCalibrationWarmups) {
                samples[i].push_back(us);
            }
        }
    }
    for (size_t i = 0; i < entries.size(); ++i) {
        if (entries[i].status == "pass") entries[i].timing = compute_timing_stats(samples[i], "us");
    }
}

} // namespace inferpeak
