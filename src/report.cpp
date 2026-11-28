#include "inferpeak/report.hpp"
#include "inferpeak/gguf_meta.hpp"
#include "calibration.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>

namespace inferpeak {
namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

std::string fmt_num(double v, int prec = 3) {
    if (!std::isfinite(v)) return "0";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

std::string fmt_opt_num(const std::optional<double>& v, int prec = 2, const std::string& dash = "-") {
    if (!v.has_value() || !std::isfinite(*v)) return dash;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << *v;
    return oss.str();
}

void write_json_num(std::ostringstream& oss, double v, int precision = 6) {
    if (!std::isfinite(v)) {
        oss << "0";
    } else {
        oss << std::setprecision(precision) << v;
    }
}

struct DevicePeaks {
    double bandwidth_gbps = 0.0;
    double fp16_tflops = 0.0;
    double int8_tops = 0.0;
};

DevicePeaks measure_device_peaks(const RunReport& report, const DeviceInfo& device) {
    DevicePeaks peaks;
    bool has_roofline = false;
    for (const auto& roof : report.rooflines) {
        if (roof.backend != device.backend || roof.device_index != device.index) continue;
        has_roofline = true;
        peaks.bandwidth_gbps = std::max(peaks.bandwidth_gbps, roof.measured_peak_bw_gbps);
        peaks.fp16_tflops = std::max(peaks.fp16_tflops, roof.measured_peak_tflops_fp16);
    }
    if (!has_roofline) {
        peaks.bandwidth_gbps = device.peak_bandwidth_gbps;
        peaks.fp16_tflops = device.peak_tflops_fp16;
    }

    const auto hbm_working_set = std::max<uint64_t>(128 * 1024 * 1024, 4 * device.l2_cache_bytes);
    for (const auto& e : report.benchmarks) {
        if (e.backend != device.backend || e.device_index != device.index || !has_valid_measurement(e)) continue;
        const double bw = e.metrics.achieved_bandwidth_gbps.value_or(0.0);
        if (e.suite == "cache" && e.id.find(".cache.l1.") == std::string::npos) {
            const auto ws = e.shape.find("working_set_bytes");
            if (ws != e.shape.end() && ws->second > 0 && static_cast<uint64_t>(ws->second) >= hbm_working_set) {
                peaks.bandwidth_gbps = std::max(peaks.bandwidth_gbps, bw);
            }
        } else if (e.suite == "transfer") {
            const auto bytes = e.shape.find("bytes");
            if (bytes != e.shape.end() && bytes->second >= 64 * 1024 * 1024 &&
                static_cast<uint64_t>(bytes->second) >= 2 * device.l2_cache_bytes) {
                if (e.id.find(".transfer.vram_d2d.") != std::string::npos) {
                    peaks.bandwidth_gbps = std::max(peaks.bandwidth_gbps, bw);
                } else if (e.id == "cpu0.transfer.profile_ddr") {
                    peaks.bandwidth_gbps = std::max(peaks.bandwidth_gbps, bw);
                } else if (e.id.find(".transfer.memcpy.") != std::string::npos) {
                    peaks.bandwidth_gbps = std::max(peaks.bandwidth_gbps, 2 * bw);
                }
            }
        }
        const double tf = e.metrics.achieved_tflops.value_or(0.0);
        const auto compute_path = e.metrics.extra_strings.find("compute_path");
        if (compute_path == e.metrics.extra_strings.end() || compute_path->second != "tensor_core") continue;
        if ((e.suite == "gemm" && e.dtype == "fp16") || (e.suite == "llm" && e.dtype == "fp16_tc")) {
            peaks.fp16_tflops = std::max(peaks.fp16_tflops, tf);
        } else if ((e.suite == "gemm" && e.dtype == "int8") || (e.suite == "llm" && e.dtype == "int8_tc")) {
            peaks.int8_tops = std::max(peaks.int8_tops, tf);
        }
    }
    return peaks;
}

std::string pad_right(const std::string& s, size_t width) {
    if (s.size() >= width) return s.substr(0, width);
    return s + std::string(width - s.size(), ' ');
}

std::string pad_left(const std::string& s, size_t width) {
    if (s.size() >= width) return s.substr(0, width);
    return std::string(width - s.size(), ' ') + s;
}

void draw_ascii_roofline(const RooflineDiagnostic& r, std::ostream& out) {
    out << "\n  [" << to_string(r.backend) << ":" << r.device_index << "] " << r.device_name << "\n";
    out << "    Measured Peak BW: " << fmt_num(r.measured_peak_bw_gbps, 1) << " GB/s"
        << " | Peak FP16: " << fmt_num(r.measured_peak_tflops_fp16, 2) << " TFLOP/s"
        << " | Peak FP32: " << fmt_num(r.measured_peak_tflops_fp32, 2) << " TFLOP/s\n";
    out << "    Roofline Ridge AI: " << fmt_num(r.ridge_point_fp16, 1) << " FLOP/B (FP16)"
        << " / " << fmt_num(r.ridge_point_fp32, 1) << " FLOP/B (FP32)\n";
    out << "    DMA Startup: " << fmt_num(r.dma_startup_latency_us, 2) << " us"
        << " | H2D BW: " << fmt_num(r.dma_asymp_bw_gbps, 2) << " GB/s"
        << " | Launch Floor: " << fmt_num(r.launch_floor_us, 2) << " us";
    if (r.graph_replay_us > 0.0) {
        out << " | Graph/Batch: " << fmt_num(r.graph_replay_us, 2) << " us";
    }
    out << "\n";

    if (r.measured_peak_bw_gbps <= 0.0 || std::max(r.measured_peak_tflops_fp16, r.measured_peak_tflops_fp32) <= 0.0) {
        return;
    }

    double peak_tflops = std::max(r.measured_peak_tflops_fp16, r.measured_peak_tflops_fp32);
    double ridge = (r.measured_peak_tflops_fp16 > 0.0) ? r.ridge_point_fp16 : r.ridge_point_fp32;
    const int rows = 7;
    const int cols = 44;
    // Log2 AI from 0.25 to 1024 FLOP/B
    double min_log_ai = -2.0;
    double max_log_ai = 10.0;
    double max_log_perf = std::log2(std::max(1e-3, peak_tflops * 1.25));
    double min_log_perf = max_log_perf - 7.0;

    std::vector<std::string> grid(rows, std::string(cols, ' '));
    for (int c = 0; c < cols; ++c) {
        double log_ai = min_log_ai + (max_log_ai - min_log_ai) * (static_cast<double>(c) / (cols - 1));
        double ai = std::pow(2.0, log_ai);
        double perf_tflops = std::min(peak_tflops, (ai * r.measured_peak_bw_gbps) / 1000.0);
        double log_p = std::log2(std::max(1e-6, perf_tflops));
        int row = rows - 1 - static_cast<int>(std::round((log_p - min_log_perf) / (max_log_perf - min_log_perf) * (rows - 1)));
        row = std::clamp(row, 0, rows - 1);
        char ch = (ai < ridge * 0.9) ? '/' : (ai > ridge * 1.1 ? '-' : '*');
        grid[row][c] = ch;
    }

    for (int r_idx = 0; r_idx < rows; ++r_idx) {
        double p = std::pow(2.0, max_log_perf - (max_log_perf - min_log_perf) * (static_cast<double>(r_idx) / (rows - 1)));
        std::ostringstream lbl;
        lbl << std::fixed << std::setprecision(p >= 10.0 ? 0 : 2) << p;
        out << "    " << pad_left(lbl.str(), 6) << " T | " << grid[r_idx] << "\n";
    }
    out << "           +" << std::string(cols, '-') << "\n";
    out << "            0.25         4          64         1024 AI (FLOP/B)\n";
}

} // namespace

bool has_valid_measurement(const BenchmarkEntry& entry) {
    return entry.status == "pass" && entry.timing && entry.timing->samples_count > 0 &&
           std::isfinite(entry.timing->median) && entry.timing->median > 0.0;
}

bool is_expected_skip(const BenchmarkEntry& entry) {
    return entry.status == "skip" && entry.expected_skip && !entry.notes.empty();
}

bool benchmark_run_succeeded(const RunReport& report) {
    return std::any_of(report.benchmarks.begin(), report.benchmarks.end(), has_valid_measurement) &&
           std::all_of(report.benchmarks.begin(), report.benchmarks.end(), [](const auto& entry) {
               return has_valid_measurement(entry) || is_expected_skip(entry);
           });
}

RooflineDiagnostic reduce_vulkan_roofline(const RunReport& report, const DeviceInfo& device) {
    RooflineDiagnostic roof;
    roof.backend = device.backend;
    roof.device_index = device.index;
    roof.device_name = device.name;
    const auto hbm_working_set = std::max<uint64_t>(kVulkanBulkTransferBytes, 4 * device.l2_cache_bytes);
    struct StagedTransfer {
        uint64_t bulk_size = 0;
        double bandwidth = 0.0;
        double small_us = 0.0;
    } h2d, d2h;
    for (const auto& e : report.benchmarks) {
        if (e.backend != device.backend || e.device_index != device.index || !has_valid_measurement(e)) continue;
        const double bw = e.metrics.achieved_bandwidth_gbps.value_or(0.0);
        if (e.suite == "transfer") {
            const auto size = e.shape.find("bytes");
            if (size == e.shape.end() || size->second <= 0) continue;
            const auto bytes = static_cast<uint64_t>(size->second);
            StagedTransfer* staged = nullptr;
            if (e.id.find(".transfer.h2d_stage.") != std::string::npos) staged = &h2d;
            if (e.id.find(".transfer.d2h_stage.") != std::string::npos) staged = &d2h;
            if (staged) {
                if (bytes == kVulkanSmallTransferBytes) staged->small_us = e.timing->median;
                if (bytes > kVulkanSmallTransferBytes && bytes <= kVulkanBulkTransferBytes &&
                    bytes > staged->bulk_size && std::isfinite(bw) && bw > 0.0) {
                    staged->bulk_size = bytes;
                    staged->bandwidth = bw;
                }
            } else if (e.id.find(".transfer.vram_d2d.") != std::string::npos && bytes >= kVulkanBulkTransferBytes &&
                       bytes >= 2 * device.l2_cache_bytes && std::isfinite(bw)) {
                roof.measured_peak_bw_gbps = std::max(roof.measured_peak_bw_gbps, bw);
            }
        } else if (e.suite == "cache") {
            const auto ws = e.shape.find("working_set_bytes");
            if (ws != e.shape.end() && ws->second > 0 && static_cast<uint64_t>(ws->second) >= hbm_working_set &&
                std::isfinite(bw)) {
                roof.measured_peak_bw_gbps = std::max(roof.measured_peak_bw_gbps, bw);
            }
        } else if (e.suite == "gemm") {
            const double throughput = e.metrics.achieved_tflops.value_or(0.0);
            if (!std::isfinite(throughput)) continue;
            const auto path = e.metrics.extra_strings.find("compute_path");
            const bool coop = path != e.metrics.extra_strings.end() && path->second == "tensor_core";
            if (e.dtype == "fp32") {
                roof.measured_peak_tflops_fp32 = std::max(roof.measured_peak_tflops_fp32, throughput);
            } else if (coop && e.dtype == "fp16") {
                roof.measured_peak_tflops_fp16 = std::max(roof.measured_peak_tflops_fp16, throughput);
            } else if (coop && e.dtype == "int8") {
                roof.measured_peak_tops_int8 = std::max(roof.measured_peak_tops_int8, throughput);
            }
        } else if (e.suite == "launch") {
            if (e.id.ends_with(".launch.single_submit")) roof.launch_floor_us = e.timing->median;
            if (e.id.ends_with(".launch.cmdbuf_500_barrier")) roof.graph_replay_us = e.timing->median;
        }
    }
    roof.dma_asymp_bw_gbps = h2d.bandwidth;
    roof.dma_d2h_bw_gbps = d2h.bandwidth;
    if (h2d.small_us > 0.0 && d2h.small_us > 0.0) {
        roof.dma_startup_latency_us = (h2d.small_us + d2h.small_us) / 2.0;
    }
    if (roof.measured_peak_bw_gbps > 0.0) {
        roof.ridge_point_fp16 = roof.measured_peak_tflops_fp16 * 1000.0 / roof.measured_peak_bw_gbps;
        roof.ridge_point_fp32 = roof.measured_peak_tflops_fp32 * 1000.0 / roof.measured_peak_bw_gbps;
    }
    return roof;
}

const BenchmarkEntry* select_calibration_winner(const RunReport& report, const DeviceInfo& device,
                                                std::string_view probe) {
    const BenchmarkEntry* best = nullptr;
    for (const auto& e : report.benchmarks) {
        if (e.backend != device.backend || e.device_index != device.index ||
            e.suite != "calibration" || !has_valid_measurement(e)) continue;
        const auto tag = e.metrics.extra_strings.find("probe");
        if (tag == e.metrics.extra_strings.end() || tag->second != probe) continue;
        if (!best || e.timing->median < best->timing->median ||
            (e.timing->median == best->timing->median && e.id < best->id)) best = &e;
    }
    return best;
}

DeviceProfile make_device_profile(const RunReport& report, const DeviceInfo& device) {
    DeviceProfile profile;
    profile.generated_at = report.generated_at;
    profile.device_name = device.name;
    profile.backend = device.backend;
    profile.device_index = device.index;
    profile.device_uuid = device.device_uuid;
    profile.compute_capability = device.compute_capability;
    profile.sm_count = device.sm_count;
    profile.vram_total_mb = device.vram_total_mb;
    profile.host_ram_mb = report.host.ram_mb;
    profile.reported_l2_bytes = device.l2_cache_bytes;
    profile.vk_supports_int_dot = device.backend == BackendKind::Vulkan && device.vk_supports_int_dot;
    if (device.backend == BackendKind::Vulkan) {
        const auto roof = reduce_vulkan_roofline(report, device);
        profile.measured_hbm_bw_gbps = roof.measured_peak_bw_gbps;
        profile.measured_fp16_tc_tflops = roof.measured_peak_tflops_fp16;
        profile.measured_int8_tc_tflops = roof.measured_peak_tops_int8;
        profile.pcie_h2d_gbps = roof.dma_asymp_bw_gbps;
        profile.pcie_d2h_gbps = roof.dma_d2h_bw_gbps;
        profile.pcie_latency_us = roof.dma_startup_latency_us;
        profile.launch_floor_us = roof.launch_floor_us;
        profile.graph_replay_us = roof.graph_replay_us;
    } else {
        const auto peaks = measure_device_peaks(report, device);
        profile.measured_hbm_bw_gbps = peaks.bandwidth_gbps;
        profile.measured_fp16_tc_tflops = peaks.fp16_tflops;
        profile.measured_int8_tc_tflops = peaks.int8_tops;
    }

    std::map<uint64_t, double> l1, l2;
    std::map<int64_t, double> gemv_latency, gemm_latency;
    double cuda_eager_us = 0.0, small_h2d_us = 0.0, small_d2h_us = 0.0;
    for (const auto& e : report.benchmarks) {
        if (!has_valid_measurement(e)) continue;
        const double bw = e.metrics.achieved_bandwidth_gbps.value_or(0.0);
        const double us = e.timing->median;
        if (e.backend == BackendKind::Cpu && e.device_index == 0) {
            if (e.id == "cpu0.transfer.profile_ddr") profile.cpu_ddr_bw_gbps = bw;
            if (e.id == "cpu0.gemv.profile_q4") profile.cpu_q4_gemv_gbps = bw;
        }
        if (e.backend != device.backend || e.device_index != device.index) continue;
        if (device.backend == BackendKind::Cuda) {
            if (e.id.ends_with(".launch.single")) profile.launch_floor_us = us;
            if (e.id.ends_with(".launch.async_1000")) cuda_eager_us = us;
            if (e.id.ends_with(".launch.cuda_graph_1000")) profile.graph_replay_us = us;
            if (e.id.ends_with(".transfer.pinned_h2d.64MB")) profile.pcie_h2d_gbps = bw;
            if (e.id.ends_with(".transfer.pinned_d2h.64MB")) profile.pcie_d2h_gbps = bw;
            if (e.id.ends_with(".transfer.pinned_h2d.4KB")) small_h2d_us = us;
            if (e.id.ends_with(".transfer.pinned_d2h.4KB")) small_d2h_us = us;
        } else if (device.backend == BackendKind::Cpu) {
            if (e.id == "cpu0.launch.barrier_200x_amort") profile.launch_floor_us = us;
            if (e.suite == "gemm" && e.dtype == "fp32") {
                profile.measured_fp32_tflops = std::max(profile.measured_fp32_tflops, e.metrics.achieved_tflops.value_or(0.0));
            }
        }
        const auto working_set = e.shape.find("working_set_bytes");
        if (e.suite == "cache" && working_set != e.shape.end() && working_set->second > 0 && bw > 0.0) {
            auto& ladder = e.id.find(".cache.l1.") != std::string::npos ? l1 : l2;
            ladder[static_cast<uint64_t>(working_set->second)] = bw;
        }
        if (e.suite != "calibration") continue;
        const auto probe = e.metrics.extra_strings.find("probe");
        const auto m = e.shape.find("M");
        if (probe == e.metrics.extra_strings.end() || m == e.shape.end()) continue;
        if (probe->second != "crossover_gemv" && probe->second != "crossover_gemm") continue;
        auto& times = probe->second == "crossover_gemv" ? gemv_latency : gemm_latency;
        auto [it, inserted] = times.emplace(m->second, us);
        if (!inserted) it->second = std::min(it->second, us);
    }
    if (small_h2d_us > 0.0 && small_d2h_us > 0.0) profile.pcie_latency_us = (small_h2d_us + small_d2h_us) / 2.0;
    profile.recommend_cuda_graph = device.backend == BackendKind::Cuda && profile.graph_replay_us > 0.0 &&
                                   cuda_eager_us > 1.5 * profile.graph_replay_us;
    const auto shape_int = [](const BenchmarkEntry& e, const char* key) {
        const auto it = e.shape.find(key);
        return it != e.shape.end() && it->second > 0 && it->second <= std::numeric_limits<int>::max()
            ? static_cast<int>(it->second) : 0;
    };
    if (const auto* best = select_calibration_winner(report, device, "gemv_layout")) {
        if (device.backend == BackendKind::Cuda) {
            profile.preferred_gemv_warps = shape_int(*best, "warps");
            profile.preferred_gemv_rows_per_warp = shape_int(*best, "rows_per_warp");
        } else if (device.backend == BackendKind::Vulkan) {
            profile.preferred_vk_gemv_rows = shape_int(*best, "rows_per_wg");
        }
        if (best->dtype == "q4_0_dp4a" || best->dtype == "q4_0_int_dot")
            profile.measured_dp4a_gemv_gbps = best->metrics.achieved_bandwidth_gbps.value_or(0.0);
    }
    if (const auto* best = select_calibration_winner(report, device, "prefill_tile")) {
        profile.preferred_mmq_tile_m = shape_int(*best, "tile_m");
        profile.preferred_mmq_tile_n = shape_int(*best, "tile_n");
    }
    profile.calibrated = (profile.preferred_gemv_warps && profile.preferred_gemv_rows_per_warp &&
                          profile.preferred_mmq_tile_m && profile.preferred_mmq_tile_n) ||
                         profile.preferred_vk_gemv_rows > 0;
    if (profile.calibrated && (device.backend == BackendKind::Cuda || device.cooperative_matrix)) {
        for (const int m : kCrossoverRows) {
            const auto gemv = gemv_latency.find(m);
            const auto gemm = gemm_latency.find(m);
            if (gemm != gemm_latency.end() && gemv != gemv_latency.end() && gemm->second < gemv->second) {
                profile.mmq_crossover_m = m;
                break;
            }
        }
    }

    // Start at the measured plateau and stop at the first sub-threshold point.
    auto cache_cliff = [](const auto& ladder, uint64_t min_ws, uint64_t max_ws) {
        uint64_t plateau_ws = 0;
        double plateau_bw = 0.0;
        for (const auto& [ws, bw] : ladder) {
            if (ws >= min_ws && ws <= max_ws && bw > plateau_bw) {
                plateau_ws = ws;
                plateau_bw = bw;
            }
        }
        auto it = ladder.upper_bound(plateau_ws);
        while (plateau_ws && it != ladder.end()) {
            if (it->second < 0.70 * plateau_bw) return std::make_pair(plateau_ws, plateau_bw);
            plateau_ws = it++->first;
        }
        return std::make_pair(uint64_t{0}, plateau_bw);
    };
    profile.empirical_l1_kb = cache_cliff(l1, 0, 128 * 1024).first / 1024;
    const auto [l2_bytes, l2_bw] = cache_cliff(l2, 256 * 1024, device.l2_cache_bytes);
    profile.empirical_l2_bytes = l2_bytes;
    profile.measured_l2_bw_gbps = l2_bw;
    return profile;
}

std::string render_device_profile_v1_json(const DeviceProfile& p) {
    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<double>::max_digits10)
        << "{\n  \"schema_version\": \"device_profile.v1\",\n"
        << "  \"generated_at\": \"" << json_escape(p.generated_at) << "\",\n"
        << "  \"device_name\": \"" << json_escape(p.device_name) << "\",\n"
        << "  \"device_index\": " << p.device_index << ",\n"
        << "  \"device_uuid\": \"" << json_escape(p.device_uuid) << "\",\n"
        << "  \"backend\": \"" << to_string(p.backend) << "\",\n"
        << "  \"compute_capability\": \"" << json_escape(p.compute_capability) << "\",\n"
        << "  \"sm_count\": " << p.sm_count << ",\n"
        << "  \"vram_total_mb\": " << p.vram_total_mb << ",\n"
        << "  \"measured_hbm_bw_gbps\": " << p.measured_hbm_bw_gbps << ",\n"
        << "  \"measured_l2_bw_gbps\": " << p.measured_l2_bw_gbps << ",\n"
        << "  \"empirical_l1_kb\": " << p.empirical_l1_kb << ",\n"
        << "  \"empirical_l2_bytes\": " << p.empirical_l2_bytes << ",\n"
        << "  \"reported_l2_bytes\": " << p.reported_l2_bytes << ",\n"
        << "  \"measured_fp16_tc_tflops\": " << p.measured_fp16_tc_tflops << ",\n"
        << "  \"measured_int8_tc_tflops\": " << p.measured_int8_tc_tflops << ",\n"
        << "  \"measured_dp4a_gemv_gbps\": " << p.measured_dp4a_gemv_gbps << ",\n"
        << "  \"launch_floor_us\": " << p.launch_floor_us << ",\n"
        << "  \"graph_replay_us\": " << p.graph_replay_us << ",\n"
        << "  \"recommend_cuda_graph\": " << (p.recommend_cuda_graph ? "true" : "false") << ",\n"
        << "  \"mmq_crossover_m\": " << p.mmq_crossover_m << ",\n"
        << "  \"preferred_gemv_warps\": " << p.preferred_gemv_warps << ",\n"
        << "  \"preferred_gemv_rows_per_warp\": " << p.preferred_gemv_rows_per_warp << ",\n"
        << "  \"preferred_mmq_tile_m\": " << p.preferred_mmq_tile_m << ",\n"
        << "  \"preferred_mmq_tile_n\": " << p.preferred_mmq_tile_n << ",\n"
        << "  \"preferred_vk_gemv_rows\": " << p.preferred_vk_gemv_rows << ",\n"
        << "  \"vk_supports_int_dot\": " << (p.vk_supports_int_dot ? "true" : "false") << ",\n"
        << "  \"calibrated\": " << (p.calibrated ? "true" : "false");
    // The kernprobe workbench reads these display fields.
    if (p.empirical_l2_bytes) out << ",\n  \"empirical_l2_cliff_bytes\": " << p.empirical_l2_bytes;
    if (p.preferred_gemv_warps && p.preferred_gemv_rows_per_warp) {
        out << ",\n  \"optimal_gemv_geometry\": {\"warps\": " << p.preferred_gemv_warps
            << ", \"rows_per_warp\": " << p.preferred_gemv_rows_per_warp << '}';
    }
    if (p.measured_fp32_tflops > 0.0) out << ",\n  \"measured_fp32_tflops\": " << p.measured_fp32_tflops;
    if (p.host_ram_mb > 0.0) out << ",\n  \"host_ram_mb\": " << p.host_ram_mb;
    if (p.cpu_ddr_bw_gbps > 0.0) out << ",\n  \"cpu_ddr_bw_gbps\": " << p.cpu_ddr_bw_gbps;
    if (p.cpu_q4_gemv_gbps > 0.0) out << ",\n  \"cpu_q4_gemv_gbps\": " << p.cpu_q4_gemv_gbps;
    if (p.pcie_h2d_gbps > 0.0) out << ",\n  \"pcie_h2d_gbps\": " << p.pcie_h2d_gbps;
    if (p.pcie_d2h_gbps > 0.0) out << ",\n  \"pcie_d2h_gbps\": " << p.pcie_d2h_gbps;
    if (p.pcie_latency_us > 0.0) out << ",\n  \"pcie_latency_us\": " << p.pcie_latency_us;
    out << "\n}\n";
    return out.str();
}

void print_model_estimate(const GgufMeta& model, const DeviceProfile& profile,
                          const ModelEstimate& e, std::ostream& out) {
    constexpr double mib = 1024.0 * 1024.0;
    out << model.architecture << " on " << profile.device_name << " (" << to_string(profile.backend) << ")\n"
        << "Weights        " << fmt_num(model.weight_bytes / mib, 2) << " MiB total, "
        << fmt_num(e.active_weight_bytes / mib, 2) << " MiB active per token\n";
    for (const auto& [type, bytes] : model.bytes_by_type) {
        out << "  " << pad_right(type, 12) << fmt_num(bytes / mib, 2) << " MiB\n";
    }
    out << "KV cache       " << fmt_num(e.kv_cache_bytes / mib, 2) << " MiB at " << e.context
        << " tokens (" << to_string(e.kv_type) << ")\n";
    if (e.ssm_cache_bytes) out << "SSM cache      " << fmt_num(e.ssm_cache_bytes / mib, 2) << " MiB\n";
    out << "Mandatory      " << fmt_num(e.mandatory_resident_bytes / mib, 2) << " MiB (includes "
        << fmt_num(e.session_overhead_bytes / mib, 2) << " MiB session overhead)\n";
    out << "Residency      " << fmt_num(e.total_bytes / mib, 2) << " / " << fmt_num(profile.vram_total_mb, 2)
        << " MiB " << (profile.backend == BackendKind::Cpu ? "RAM" : "VRAM")
        << " (" << e.placement << ")\n";
    if (e.recommended_cold_expert_path) out << "Cold weights   " << *e.recommended_cold_expert_path << '\n';
    out << "  Decode       " << (e.decode_tok_per_s > 0.0 ? fmt_num(e.decode_tok_per_s, 2) + " tok/s" : "unavailable") << '\n';
    auto prefill = [&](uint64_t tokens, const std::optional<double>& rate) {
        out << "  Prefill " << tokens << "  " << fmt_opt_num(rate, 2, "unavailable") << (rate ? " tok/s\n" : "\n");
    };
    prefill(128, e.prefill_pp128_tok_per_s);
    prefill(512, e.prefill_pp512_tok_per_s);
    if (e.context != 128 && e.context != 512) prefill(e.context, e.prefill_context_tok_per_s);
}

std::string render_model_estimate_json(const GgufMeta& model, const DeviceProfile& profile, const ModelEstimate& e) {
    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<double>::max_digits10)
        << "{\n  \"schema_version\": \"model_estimate.v1\",\n"
        << "  \"architecture\": \"" << json_escape(model.architecture) << "\",\n"
        << "  \"device_name\": \"" << json_escape(profile.device_name) << "\",\n"
        << "  \"backend\": \"" << to_string(profile.backend) << "\",\n"
        << "  \"context\": " << e.context << ",\n"
        << "  \"kv_type\": \"" << to_string(e.kv_type) << "\",\n"
        << "  \"weight_bytes\": " << model.weight_bytes << ",\n"
        << "  \"active_weight_bytes\": " << e.active_weight_bytes << ",\n"
        << "  \"active_linear_flops_per_token\": " << e.active_linear_flops_per_token << ",\n"
        << "  \"weight_bytes_by_type\": {";
    bool first = true;
    for (const auto& [type, bytes] : model.bytes_by_type) {
        if (!first) out << ", ";
        first = false;
        out << '"' << json_escape(type) << "\": " << bytes;
    }
    out << "},\n  \"kv_cache_bytes\": " << e.kv_cache_bytes << ",\n"
        << "  \"kv_reserved_bytes\": " << e.kv_reserved_bytes << ",\n"
        << "  \"ssm_cache_bytes\": " << e.ssm_cache_bytes << ",\n"
        << "  \"trunk_layers\": " << e.trunk_layers << ",\n"
        << "  \"kv_owner_layers\": " << e.kv_owner_layers << ",\n"
        << "  \"trunk_weight_bytes\": " << e.trunk_weight_bytes << ",\n"
        << "  \"session_overhead_bytes\": " << e.session_overhead_bytes << ",\n"
        << "  \"mandatory_resident_bytes\": " << e.mandatory_resident_bytes << ",\n"
        << "  \"total_bytes\": " << e.total_bytes << ",\n"
        << "  \"vram_total_mb\": " << profile.vram_total_mb << ",\n"
        << "  \"fits_vram\": " << (e.fits_vram ? "true" : "false") << ",\n"
        << "  \"placement\": \"" << e.placement << "\",\n"
        << "  \"decode_tok_per_s\": " << e.decode_tok_per_s << ",\n"
        << "  \"hybrid_decode_tok_per_s\": " << fmt_opt_num(e.hybrid_decode_tok_per_s, 6, "null") << ",\n"
        << "  \"recommended_cold_expert_path\": ";
    if (e.recommended_cold_expert_path) out << '"' << *e.recommended_cold_expert_path << '"';
    else out << "null";
    out << ",\n"
        << "  \"prefill_pp128_tok_per_s\": " << fmt_opt_num(e.prefill_pp128_tok_per_s, 6, "null") << ",\n"
        << "  \"prefill_pp512_tok_per_s\": " << fmt_opt_num(e.prefill_pp512_tok_per_s, 6, "null") << ",\n"
        << "  \"prefill_context_tok_per_s\": " << fmt_opt_num(e.prefill_context_tok_per_s, 6, "null") << "\n}\n";
    return out.str();
}

void print_terminal_report(const RunReport& report, std::ostream& out) {
    out << "================================================================================\n";
    out << "inferpeak v" << kVersion << " | Cross-Backend LLM/DiT Roofline & Microarchitecture Diagnostic\n";
    out << "================================================================================\n";
    out << "Host: " << report.host.cpu_model << " (" << report.host.cpu_cores << " threads, "
        << fmt_num(report.host.ram_mb / 1024.0, 1) << " GB RAM, "
        << (report.host.avx2 ? "AVX2" : "Scalar") << (report.host.fma ? "+FMA" : "")
        << (report.host.avx512 ? "+AVX512" : "") << ")\n";

    out << "\nDiscovered Devices:\n";
    for (const auto& d : report.devices) {
        out << "  - [" << to_string(d.backend) << ":" << d.index << "] " << d.name
            << " (" << d.vendor << ", driver " << d.driver_version << ")";
        if (d.vram_total_mb > 0.0) {
            out << " | Mem: " << fmt_num(d.vram_total_mb, 0) << " MB";
        }
        if (d.l2_cache_bytes > 0) {
            out << " | L2: " << fmt_num(static_cast<double>(d.l2_cache_bytes) / (1024.0 * 1024.0), 1) << " MB";
        }
        if (d.backend == BackendKind::Vulkan) {
            out << " | Subgroup: " << d.subgroup_size
                << " | CoopMat: " << (d.cooperative_matrix ? "YES" : "no")
                << " | ReBAR: " << (d.rebar_host_visible_vram ? "YES" : "no");
        } else if (d.backend == BackendKind::Cuda) {
            out << " | CC: " << d.compute_capability << " | SMs: " << d.sm_count;
        }
        out << "\n";
        if (!d.coop_matrix_summary.empty()) {
            out << "      CoopMatrix: " << d.coop_matrix_summary << "\n";
        }
    }

    if (report.nvml.available) {
        out << "\nNVML Telemetry: " << report.nvml.gpu_name << " | Temp: "
            << fmt_opt_num(report.nvml.temp_c_start, 0) << "C -> " << fmt_opt_num(report.nvml.temp_c_end, 0) << "C"
            << " | SM Clock: " << fmt_opt_num(report.nvml.sm_clock_mhz_start, 0) << " -> "
            << fmt_opt_num(report.nvml.sm_clock_mhz_end, 0) << " MHz\n";
    }

    if (!report.rooflines.empty()) {
        out << "\n--- ASCII Roofline & Hardware Ceilings ---";
        for (const auto& r : report.rooflines) {
            draw_ascii_roofline(r, out);
        }
    }

    if (report.benchmarks.empty()) {
        return;
    }

    out << "\n--- Benchmark & Bottleneck Diagnosis Summary ---\n";
    out << pad_right("Backend", 9) << " "
        << pad_right("Suite", 9) << " "
        << pad_right("Case", 34) << " "
        << pad_left("Med(us)", 10) << " "
        << pad_left("IQR(us)", 9) << " "
        << pad_left("BW(GB/s)", 9) << " "
        << pad_left("TFLOP/s", 8) << " "
        << pad_left("AI", 7) << " "
        << pad_right("Diagnosis", 16) << "\n";
    out << std::string(118, '-') << "\n";

    for (const auto& b : report.benchmarks) {
        std::string dev_tag = std::string(to_string(b.backend)) + ":" + std::to_string(b.device_index);
        std::string med_s = b.timing ? fmt_num(b.timing->median, 2) : "-";
        std::string iqr_s = b.timing ? fmt_num(b.timing->iqr, 2) : "-";
        std::string bw_s = fmt_opt_num(b.metrics.achieved_bandwidth_gbps, 2);
        std::string tf_s = fmt_opt_num(b.metrics.achieved_tflops, 3);
        std::string ai_s = fmt_opt_num(b.metrics.arithmetic_intensity_flops_per_byte, 1);
        std::string diag = b.status == "pass" && b.metrics.bottleneck ? to_display(*b.metrics.bottleneck) : b.status;

        out << pad_right(dev_tag, 9) << " "
            << pad_right(b.suite, 9) << " "
            << pad_right(b.name, 34) << " "
            << pad_left(med_s, 10) << " "
            << pad_left(iqr_s, 9) << " "
            << pad_left(bw_s, 9) << " "
            << pad_left(tf_s, 8) << " "
            << pad_left(ai_s, 7) << " "
            << pad_right(diag, 16);
        if (b.status != "pass") out << " (" << b.notes << ")";
        out << "\n";
    }
    out << "\nTotal cases: " << report.benchmarks.size() << "\n";
}

std::string render_markdown_report(const RunReport& report) {
    std::ostringstream oss;
    oss << "# inferpeak Roofline & Microarchitecture Report\n\n";
    oss << "- Generated: `" << report.generated_at << "`\n";
    oss << "- Host: `" << report.host.cpu_model << "` (" << report.host.cpu_cores << " threads, "
        << fmt_num(report.host.ram_mb / 1024.0, 1) << " GB RAM)\n\n";

    oss << "## Discovered Devices\n\n";
    oss << "| Backend | Index | Device | Driver | Mem (MB) | L2 (MB) | Peak BW (GB/s) | Peak FP16 (TF) | Features |\n";
    oss << "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |\n";
    for (const auto& d : report.devices) {
        std::string feat;
        if (d.backend == BackendKind::Cuda) {
            feat = "CC " + d.compute_capability + ", " + std::to_string(d.sm_count) + " SMs";
        } else if (d.backend == BackendKind::Vulkan) {
            feat = "subgroup=" + std::to_string(d.subgroup_size) +
                   ", coopMat=" + (d.cooperative_matrix ? "yes" : "no") +
                   ", ReBAR=" + (d.rebar_host_visible_vram ? "yes" : "no");
        } else {
            feat = std::string(report.host.avx2 ? "AVX2" : "Scalar") + (report.host.fma ? "+FMA" : "");
        }
        oss << "| " << to_string(d.backend) << " | " << d.index << " | " << d.name << " | "
            << d.driver_version << " | " << fmt_num(d.vram_total_mb, 0) << " | "
            << fmt_num(static_cast<double>(d.l2_cache_bytes) / (1024.0 * 1024.0), 1) << " | "
            << fmt_num(d.peak_bandwidth_gbps, 1) << " | " << fmt_num(d.peak_tflops_fp16, 2) << " | "
            << feat << " |\n";
    }

    if (!report.rooflines.empty()) {
        oss << "\n## Roofline Diagnostics\n\n";
        oss << "| Device | Peak BW (GB/s) | Peak FP16 (TF) | Peak FP32 (TF) | Ridge AI (FP16) | DMA t0 (us) | H2D BW (GB/s) | Launch Floor (us) |\n";
        oss << "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n";
        for (const auto& r : report.rooflines) {
            oss << "| " << to_string(r.backend) << ":" << r.device_index << " " << r.device_name
                << " | " << fmt_num(r.measured_peak_bw_gbps, 1)
                << " | " << fmt_num(r.measured_peak_tflops_fp16, 2)
                << " | " << fmt_num(r.measured_peak_tflops_fp32, 2)
                << " | " << fmt_num(r.ridge_point_fp16, 1)
                << " | " << fmt_num(r.dma_startup_latency_us, 2)
                << " | " << fmt_num(r.dma_asymp_bw_gbps, 2)
                << " | " << fmt_num(r.launch_floor_us, 2) << " |\n";
        }
    }

    oss << "\n## Benchmark Results\n\n";
    oss << "| Device | Suite | Case | Dtype | Median (us) | IQR (us) | P95 (us) | BW (GB/s) | TFLOP/s | Ceiling % | Decode tok/s | Diagnosis |\n";
    oss << "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n";
    for (const auto& b : report.benchmarks) {
        oss << "| " << to_string(b.backend) << ":" << b.device_index
            << " | " << b.suite
            << " | " << b.name
            << " | " << b.dtype
            << " | " << (b.timing ? fmt_num(b.timing->median, 2) : "-")
            << " | " << (b.timing ? fmt_num(b.timing->iqr, 2) : "-")
            << " | " << (b.timing ? fmt_num(b.timing->p95, 2) : "-")
            << " | " << fmt_opt_num(b.metrics.achieved_bandwidth_gbps, 2)
            << " | " << fmt_opt_num(b.metrics.achieved_tflops, 3)
            << " | " << fmt_opt_num(b.metrics.theoretical_ceiling_pct, 1)
            << " | " << fmt_opt_num(b.metrics.decode_tok_per_s, 1)
            << " | " << (b.status == "pass" && b.metrics.bottleneck ? to_display(*b.metrics.bottleneck) : b.status);
        if (b.status != "pass") oss << " (" << b.notes << ")";
        oss << " |\n";
    }
    return oss.str();
}

std::string render_bench_report_v1_json(const RunReport& report) {
    constexpr int full_precision = std::numeric_limits<double>::max_digits10;
    std::ostringstream oss;
    int passed = 0, failed = 0, skipped = 0;
    for (const auto& b : report.benchmarks) {
        if (has_valid_measurement(b)) ++passed;
        else if (is_expected_skip(b)) ++skipped;
        else ++failed;
    }
    const char* overall = passed == 0 || failed ? "fail" : (skipped ? "partial" : "pass");

    oss << "{\n";
    oss << "  \"schema_version\": \"bench_report.v1\",\n";
    oss << "  \"generated_at\": \"" << json_escape(report.generated_at) << "\",\n";
    oss << "  \"tool\": {\n";
    oss << "    \"name\": \"inferpeak\",\n";
    oss << "    \"version\": \"" << kVersion << "\",\n";
    oss << "    \"command\": \"" << json_escape(report.command_line) << "\"\n";
    oss << "  },\n";

    oss << "  \"hardware\": {\n";
    oss << "    \"host\": {\n";
    oss << "      \"os\": \"" << json_escape(report.host.os) << "\",\n";
    oss << "      \"arch\": \"" << json_escape(report.host.arch) << "\",\n";
    oss << "      \"cpu_model\": \"" << json_escape(report.host.cpu_model) << "\",\n";
    oss << "      \"cpu_cores\": " << std::max(1, report.host.cpu_cores) << ",\n";
    oss << "      \"ram_mb\": "; write_json_num(oss, report.host.ram_mb, full_precision); oss << ",\n";
    oss << "      \"avx2\": " << (report.host.avx2 ? "true" : "false") << ",\n";
    oss << "      \"fma\": " << (report.host.fma ? "true" : "false") << ",\n";
    oss << "      \"avx512\": " << (report.host.avx512 ? "true" : "false") << "\n";
    oss << "    },\n";

    oss << "    \"devices\": [\n";
    for (size_t i = 0; i < report.devices.size(); ++i) {
        const auto& d = report.devices[i];
        const auto vulkan = d.backend == BackendKind::Vulkan;
        const auto roof = vulkan ? reduce_vulkan_roofline(report, d) : RooflineDiagnostic{};
        const auto peaks = vulkan ? DevicePeaks{roof.measured_peak_bw_gbps, roof.measured_peak_tflops_fp16,
                                                roof.measured_peak_tops_int8}
                                  : measure_device_peaks(report, d);
        oss << "      {\n";
        oss << "        \"index\": " << d.index << ",\n";
        if (!d.device_uuid.empty()) oss << "        \"device_uuid\": \"" << json_escape(d.device_uuid) << "\",\n";
        oss << "        \"name\": \"" << json_escape(d.name) << "\",\n";
        oss << "        \"backend\": \"" << to_string(d.backend) << "\",\n";
        oss << "        \"vendor\": \"" << json_escape(d.vendor) << "\",\n";
        oss << "        \"driver_version\": \"" << json_escape(d.driver_version) << "\",\n";
        oss << "        \"runtime_version\": \"" << json_escape(d.runtime_version) << "\",\n";
        oss << "        \"compute_capability\": \"" << json_escape(d.compute_capability) << "\",\n";
        oss << "        \"l2_cache_bytes\": " << d.l2_cache_bytes << ",\n";
        oss << "        \"vram_total_mb\": "; write_json_num(oss, d.vram_total_mb, full_precision); oss << ",\n";
        oss << "        \"sm_count\": " << d.sm_count << ",\n";
        oss << "        \"subgroup_size\": " << d.subgroup_size << ",\n";
        oss << "        \"cooperative_matrix\": " << (d.cooperative_matrix ? "true" : "false") << ",\n";
        if (vulkan) oss << "        \"vk_supports_int_dot\": " << (d.vk_supports_int_dot ? "true" : "false") << ",\n";
        oss << "        \"peak_tflops_fp16\": "; write_json_num(oss, peaks.fp16_tflops, full_precision); oss << ",\n";
        oss << "        \"peak_tops_int8\": "; write_json_num(oss, peaks.int8_tops, full_precision); oss << ",\n";
        oss << "        \"peak_bandwidth_gbps\": "; write_json_num(oss, peaks.bandwidth_gbps, full_precision); oss << ",\n";
        if (vulkan) {
            oss << "        \"pcie_h2d_gbps\": "; write_json_num(oss, roof.dma_asymp_bw_gbps, full_precision); oss << ",\n";
            oss << "        \"pcie_d2h_gbps\": "; write_json_num(oss, roof.dma_d2h_bw_gbps, full_precision); oss << ",\n";
            oss << "        \"pcie_latency_us\": "; write_json_num(oss, roof.dma_startup_latency_us, full_precision); oss << ",\n";
            oss << "        \"launch_floor_us\": "; write_json_num(oss, roof.launch_floor_us, full_precision); oss << ",\n";
        }
        oss << "        \"rebar_host_visible_vram\": " << (d.rebar_host_visible_vram ? "true" : "false") << "\n";
        oss << "      }" << (i + 1 < report.devices.size() ? "," : "") << "\n";
    }
    oss << "    ],\n";

    oss << "    \"nvml_telemetry\": {\n";
    oss << "      \"available\": " << (report.nvml.available ? "true" : "false");
    if (report.nvml.available) {
        oss << ",\n      \"gpu_name\": \"" << json_escape(report.nvml.gpu_name) << "\"";
        oss << ",\n      \"driver_version\": \"" << json_escape(report.nvml.driver_version) << "\"";
        if (report.nvml.temp_c_start) { oss << ",\n      \"temp_c_start\": "; write_json_num(oss, *report.nvml.temp_c_start); }
        if (report.nvml.temp_c_end) { oss << ",\n      \"temp_c_end\": "; write_json_num(oss, *report.nvml.temp_c_end); }
        if (report.nvml.sm_clock_mhz_start) { oss << ",\n      \"sm_clock_mhz_start\": "; write_json_num(oss, *report.nvml.sm_clock_mhz_start); }
        if (report.nvml.sm_clock_mhz_end) { oss << ",\n      \"sm_clock_mhz_end\": "; write_json_num(oss, *report.nvml.sm_clock_mhz_end); }
        if (report.nvml.mem_clock_mhz_start) { oss << ",\n      \"mem_clock_mhz_start\": "; write_json_num(oss, *report.nvml.mem_clock_mhz_start); }
        if (report.nvml.mem_clock_mhz_end) { oss << ",\n      \"mem_clock_mhz_end\": "; write_json_num(oss, *report.nvml.mem_clock_mhz_end); }
        if (report.nvml.power_w_avg) { oss << ",\n      \"power_w_avg\": "; write_json_num(oss, *report.nvml.power_w_avg); }
    }
    oss << "\n    }\n";
    oss << "  },\n";

    oss << "  \"methodology\": {\n";
    oss << "    \"l2_flush\": {\n";
    oss << "      \"enabled\": " << (report.methodology.l2_flush_enabled ? "true" : "false") << ",\n";
    oss << "      \"buffer_bytes\": " << report.methodology.l2_flush_buffer_bytes << ",\n";
    oss << "      \"device_l2_bytes\": " << report.methodology.device_l2_bytes << "\n";
    oss << "    },\n";
    oss << "    \"interleaved_ab\": {\n";
    oss << "      \"enabled\": " << (report.methodology.interleaved_ab_enabled ? "true" : "false") << ",\n";
    oss << "      \"pattern\": \"" << json_escape(report.methodology.interleaved_pattern) << "\",\n";
    oss << "      \"warmup_iters\": " << report.methodology.warmup_iters << ",\n";
    oss << "      \"measured_iters\": " << report.methodology.measured_iters << "\n";
    oss << "    },\n";
    oss << "    \"timer_backend\": \"" << json_escape(report.methodology.timer_backend) << "\"\n";
    oss << "  },\n";

    oss << "  \"benchmarks\": [\n";
    for (size_t i = 0; i < report.benchmarks.size(); ++i) {
        const auto& b = report.benchmarks[i];
        oss << "    {\n";
        oss << "      \"id\": \"" << json_escape(b.id) << "\",\n";
        oss << "      \"suite\": \"" << json_escape(b.suite) << "\",\n";
        oss << "      \"name\": \"" << json_escape(b.name) << "\",\n";
        oss << "      \"backend\": \"" << to_string(b.backend) << "\",\n";
        oss << "      \"device_index\": " << b.device_index << ",\n";
        oss << "      \"dtype\": \"" << json_escape(b.dtype) << "\",\n";
        oss << "      \"shape\": {";
        size_t sc = 0;
        for (const auto& [k, v] : b.shape) {
            if (sc++ > 0) oss << ", ";
            oss << "\"" << json_escape(k) << "\": " << v;
        }
        oss << "},\n";

        const bool invalid_timing = b.status == "pass" && !has_valid_measurement(b);
        const bool failed_entry = !has_valid_measurement(b) && !is_expected_skip(b);
        if (b.timing.has_value() && !failed_entry) {
            const auto& t = *b.timing;
            oss << "      \"timing\": {\n";
            oss << "        \"unit\": \"" << json_escape(t.unit) << "\",\n";
            oss << "        \"samples_count\": " << t.samples_count << ",\n";
            oss << "        \"median\": ";
            write_json_num(oss, t.median, full_precision);
            oss << ",\n";
            oss << "        \"iqr\": "; write_json_num(oss, t.iqr); oss << ",\n";
            oss << "        \"p95\": "; write_json_num(oss, t.p95); oss << ",\n";
            oss << "        \"p99\": "; write_json_num(oss, t.p99); oss << ",\n";
            oss << "        \"mean\": "; write_json_num(oss, t.mean); oss << ",\n";
            oss << "        \"min\": "; write_json_num(oss, t.min); oss << ",\n";
            oss << "        \"max\": "; write_json_num(oss, t.max); oss << ",\n";
            oss << "        \"std\": "; write_json_num(oss, t.std); oss << ",\n";
            oss << "        \"bootstrap_ci\": {\n";
            oss << "          \"level\": "; write_json_num(oss, t.bootstrap_ci.level); oss << ",\n";
            oss << "          \"low\": "; write_json_num(oss, t.bootstrap_ci.low); oss << ",\n";
            oss << "          \"high\": "; write_json_num(oss, t.bootstrap_ci.high); oss << ",\n";
            oss << "          \"resamples\": " << std::max(1, t.bootstrap_ci.resamples) << "\n";
            oss << "        },\n";
            if (t.graph_split.has_value()) {
                oss << "        \"graph_split\": {\n";
                oss << "          \"host_launch_overhead_us\": "; write_json_num(oss, t.graph_split->host_launch_overhead_us); oss << ",\n";
                oss << "          \"pure_kernel_us\": "; write_json_num(oss, t.graph_split->pure_kernel_us); oss << ",\n";
                oss << "          \"end_to_end_us\": "; write_json_num(oss, t.graph_split->end_to_end_us);
                if (t.graph_split->speedup_factor.has_value()) {
                    oss << ",\n          \"speedup_factor\": "; write_json_num(oss, *t.graph_split->speedup_factor);
                }
                oss << "\n        },\n";
            }
            oss << "        \"clock_temp_samples\": [";
            for (size_t ci = 0; ci < t.clock_temp_samples.size(); ++ci) {
                const auto& cs = t.clock_temp_samples[ci];
                oss << "{\"timestamp_ms\": "; write_json_num(oss, cs.timestamp_ms);
                if (cs.sm_clock_mhz) { oss << ", \"sm_clock_mhz\": "; write_json_num(oss, *cs.sm_clock_mhz); }
                if (cs.mem_clock_mhz) { oss << ", \"mem_clock_mhz\": "; write_json_num(oss, *cs.mem_clock_mhz); }
                if (cs.temp_c) { oss << ", \"temp_c\": "; write_json_num(oss, *cs.temp_c); }
                if (cs.power_w) { oss << ", \"power_w\": "; write_json_num(oss, *cs.power_w); }
                oss << "}";
                if (ci + 1 < t.clock_temp_samples.size()) oss << ", ";
            }
            oss << "]\n";
            oss << "      },\n";
        }

        oss << "      \"metrics\": {\n";
        bool first_m = true;
        auto emit_key = [&](const std::string& k) {
            if (!first_m) oss << ",\n";
            first_m = false;
            oss << "        \"" << json_escape(k) << "\": ";
        };
        if (b.metrics.achieved_tflops) { emit_key("achieved_tflops"); write_json_num(oss, *b.metrics.achieved_tflops, full_precision); }
        if (b.metrics.achieved_bandwidth_gbps) { emit_key("achieved_bandwidth_gbps"); write_json_num(oss, *b.metrics.achieved_bandwidth_gbps, full_precision); }
        if (b.metrics.theoretical_ceiling_pct) { emit_key("theoretical_ceiling_pct"); write_json_num(oss, *b.metrics.theoretical_ceiling_pct); }
        if (b.metrics.arithmetic_intensity_flops_per_byte) { emit_key("arithmetic_intensity_flops_per_byte"); write_json_num(oss, *b.metrics.arithmetic_intensity_flops_per_byte); }
        if (b.metrics.bottleneck) { emit_key("bottleneck"); oss << "\"" << to_string(*b.metrics.bottleneck) << "\""; }
        if (b.metrics.decode_tok_per_s) { emit_key("decode_tok_per_s"); write_json_num(oss, *b.metrics.decode_tok_per_s); }
        if (b.metrics.speedup_vs_baseline) { emit_key("speedup_vs_baseline"); write_json_num(oss, *b.metrics.speedup_vs_baseline); }
        if (b.metrics.baseline_id) { emit_key("baseline_id"); oss << "\"" << json_escape(*b.metrics.baseline_id) << "\""; }
        for (const auto& [k, v] : b.metrics.extra_numbers) {
            emit_key(k);
            write_json_num(oss, v);
        }
        for (const auto& [k, v] : b.metrics.extra_strings) {
            emit_key(k);
            oss << "\"" << json_escape(v) << "\"";
        }
        oss << "\n      },\n";
        oss << "      \"status\": \"" << (failed_entry ? "fail" : json_escape(b.status)) << "\"";
        if (invalid_timing) {
            oss << ",\n      \"notes\": \"Probe did not produce valid timing samples\"";
        } else if (!b.notes.empty()) {
            oss << ",\n      \"notes\": \"" << json_escape(b.notes) << "\"";
        }
        if (is_expected_skip(b)) {
            oss << ",\n      \"expected_skip\": true";
            if (!b.skip_reason.empty()) oss << ",\n      \"skip_reason\": \"" << json_escape(b.skip_reason) << "\"";
        }
        oss << "\n    }" << (i + 1 < report.benchmarks.size() ? "," : "") << "\n";
    }
    oss << "  ],\n";

    oss << "  \"summary\": {\n";
    oss << "    \"total_cases\": " << report.benchmarks.size() << ",\n";
    oss << "    \"passed\": " << passed << ",\n";
    oss << "    \"failed\": " << failed << ",\n";
    oss << "    \"skipped\": " << skipped << ",\n";
    oss << "    \"overall_status\": \"" << overall << "\"\n";
    oss << "  }\n";
    oss << "}\n";
    return oss.str();
}

} // namespace inferpeak
