#pragma once

#include "inferpeak/common.hpp"
#include <cstdint>
#include <utility>
#include <vector>

namespace inferpeak {

// Compute median, IQR, P95, P99, mean, min, max, std, and deterministic 95% bootstrap CI.
TimingStats compute_timing_stats(
    std::vector<double> samples_us,
    const std::string& unit = "us",
    int bootstrap_resamples = 1000,
    uint64_t seed = 0x517cc1b727220a95ULL);

// Fit t_us(bytes) = t0_us + bytes / (bw_gbps * 1000.0) using robust median-weighted OLS.
// Returns {startup_latency_us, asymptotic_bw_gbps}.
std::pair<double, double> fit_transfer_model(
    const std::vector<std::pair<uint64_t, double>>& size_bytes_and_median_us);

// Classify kernel bottleneck using roofline ridge point and launch floor.
BottleneckKind classify_bottleneck(
    double time_us,
    double launch_floor_us,
    double arithmetic_intensity,
    double ridge_point_flops_per_byte);

// Current UTC ISO-8601 timestamp string.
std::string utc_now_iso8601();

} // namespace inferpeak
