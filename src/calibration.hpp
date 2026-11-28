#pragma once

#include "inferpeak/stats.hpp"
#include <cmath>
#include <span>

namespace inferpeak {

inline constexpr int kCalibrationWarmups = 2;
inline constexpr int kCalibrationSamples = 7;
inline constexpr int kCalibrationWidth = 4096;
inline constexpr int kCrossoverRows[] = {2, 4, 8, 12, 16};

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
