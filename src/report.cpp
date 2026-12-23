#include "inferpeak/report.hpp"
#include "inferpeak/gguf_meta.hpp"
#include "calibration.hpp"
#include "report_format.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <tuple>

namespace inferpeak {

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

namespace {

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

std::string storage_json_object(const StorageProfile& s, const std::string& key_indent) {
    std::ostringstream o;
    o << std::setprecision(std::numeric_limits<double>::max_digits10);
    const auto opt = [&](const std::optional<double>& v) {
        if (v.has_value() && std::isfinite(*v)) o << *v;
        else o << "null";
    };
    o << "{\n"
      << key_indent << "  \"rand4k_read_us\": "; opt(s.rand4k_read_us); o << ",\n"
      << key_indent << "  \"concurrent_read_64k_gbps\": "; opt(s.concurrent_read_64k_gbps); o << ",\n"
      << key_indent << "  \"concurrent_read_256k_gbps\": "; opt(s.concurrent_read_256k_gbps); o << ",\n"
      << key_indent << "  \"probe_bytes\": " << s.probe_bytes << ",\n"
      << key_indent << "  \"direct_io\": " << (s.direct_io ? "true" : "false") << "\n"
      << key_indent << "}";
    return o.str();
}

int shape_int(const BenchmarkEntry& e, const char* key, int minimum = 1) {
    const auto it = e.shape.find(key);
    return it != e.shape.end() && it->second >= minimum && it->second <= std::numeric_limits<int>::max()
        ? static_cast<int>(it->second) : -1;
}

std::string pad_right(const std::string& s, size_t width) {
    if (s.size() >= width) return s.substr(0, width);
    return s + std::string(width - s.size(), ' ');
}

std::string pad_left(const std::string& s, size_t width) {
    if (s.size() >= width) return s.substr(0, width);
    return std::string(width - s.size(), ' ') + s;
}

double ridge_point(double rate, double bandwidth) {
    return positive_finite(bandwidth) ? (rate / bandwidth) * 1000 : 0.0;
}

void draw_ascii_roofline(const DeviceProfile& r, std::ostream& out) {
    out << "\n  [" << to_string(r.backend) << ":" << r.device_index << "] " << r.device_name << "\n";
    out << "    Measured Peak BW: " << fmt_num(r.measured_hbm_bw_gbps, 1) << " GB/s"
        << " | Peak FP16: " << fmt_num(r.measured_fp16_tc_tflops, 2) << " TFLOP/s"
        << " | Peak FP32: " << fmt_num(r.measured_fp32_tflops, 2) << " TFLOP/s\n";
    out << "    Roofline Ridge AI: " << fmt_num(ridge_point(r.measured_fp16_tc_tflops, r.measured_hbm_bw_gbps), 1) << " FLOP/B (FP16)"
        << " / " << fmt_num(ridge_point(r.measured_fp32_tflops, r.measured_hbm_bw_gbps), 1) << " FLOP/B (FP32)\n";
    out << "    4 KiB H2D/D2H median avg: " << fmt_num(r.pcie_latency_us, 2) << " us"
        << " | H2D BW: " << fmt_num(r.pcie_h2d_gbps, 2) << " GB/s"
        << " | Launch Floor: " << fmt_num(r.launch_floor_us, 2) << " us";
    if (r.graph_replay_us > 0.0) {
        out << " | Graph/Batch: " << fmt_num(r.graph_replay_us, 2) << " us";
    }
    out << "\n";

    if (r.measured_hbm_bw_gbps <= 0.0 || std::max(r.measured_fp16_tc_tflops, r.measured_fp32_tflops) <= 0.0) {
        return;
    }

    double peak_tflops = std::max(r.measured_fp16_tc_tflops, r.measured_fp32_tflops);
    double ridge = (r.measured_fp16_tc_tflops > 0.0) ? ridge_point(r.measured_fp16_tc_tflops, r.measured_hbm_bw_gbps) : ridge_point(r.measured_fp32_tflops, r.measured_hbm_bw_gbps);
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
        double perf_tflops = std::min(peak_tflops, (ai * r.measured_hbm_bw_gbps) / 1000.0);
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

std::optional<MmqMeasurement> mmq_measurement(const BenchmarkEntry& e) {
    if (e.suite != "mmq" || !has_valid_measurement(e)) return std::nullopt;
    const auto& tags = e.metrics.extra_strings;
    const auto path = tags.find("compute_path");
    const auto implementation = tags.find("implementation");
    if (path == tags.end() || path->second != "mma.sync.int8" ||
        implementation == tags.end()) return std::nullopt;

    const int resident = shape_int(e, "l2_resident", 0);
    if (resident != 0 && resident != 1) return std::nullopt;
    const int numeric_id = shape_int(e, "candidate_id", 0);
    if (numeric_id < 0 && e.shape.contains("candidate_id")) return std::nullopt;
    std::string key;
    for (const auto* alias : {"stable_candidate_id", "candidate_id", "candidate_key"}) {
        const auto entry = tags.find(alias);
        if (entry == tags.end()) continue;
        if (entry->second.empty() || (!key.empty() && key != entry->second)) return std::nullopt;
        key = entry->second;
    }
    MmqMeasurement sample{e.dtype, shape_int(e, "M"), shape_int(e, "N"), shape_int(e, "K"),
                          numeric_id, shape_int(e, "shared_bytes"), resident == 1, *median_us(*e.timing),
                          std::move(key)};
    if (!normalize_mmq_measurement(sample, implementation->second)) return std::nullopt;
    return sample;
}

void remove_conflicting_mmq_measurements(std::vector<MmqMeasurement>& samples) {
    const auto record = [](const MmqMeasurement& s) {
        return std::tuple_cat(mmq_candidate_identity(s), std::tie(s.shared_bytes, s.median_us));
    };
    std::sort(samples.begin(), samples.end(), [&](const auto& a, const auto& b) { return record(a) < record(b); });
    samples.erase(std::unique(samples.begin(), samples.end()), samples.end());

    // Resource metadata must agree across observations of the same candidate in a race.
    auto output = samples.begin();
    for (auto first = samples.begin(); first != samples.end();) {
        const auto next = std::find_if(first + 1, samples.end(), [&](const auto& row) {
            return mmq_candidate_identity(row) != mmq_candidate_identity(*first);
        });
        if (next == first + 1) {
            if (output != first) *output = std::move(*first);
            ++output;
        }
        first = next;
    }
    samples.erase(output, samples.end());
}

bool has_valid_measurement(const BenchmarkEntry& entry) {
    return entry.status == "pass" && entry.timing && entry.timing->samples_count > 0 &&
           median_us(*entry.timing).has_value();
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

const BenchmarkEntry* select_calibration_winner(const RunReport& report, const DeviceInfo& device,
                                                std::string_view probe) {
    const BenchmarkEntry* best = nullptr;
    const BenchmarkEntry* best_four_warps = nullptr;
    const bool cold_cuda_gemv = device.backend == BackendKind::Cuda && probe == kCudaGemvLayoutProbe;
    const auto faster = [](const BenchmarkEntry& e, const BenchmarkEntry* current) {
        if (!current) return true;
        const auto a = *median_us(*e.timing), b = *median_us(*current->timing);
        return a < b || (a == b && e.id < current->id);
    };
    for (const auto& e : report.benchmarks) {
        if (e.backend != device.backend || e.device_index != device.index ||
            (!e.device_uuid.empty() && e.device_uuid != device.device_uuid) ||
            e.suite != "calibration" || !has_valid_measurement(e)) continue;
        const auto tag = e.metrics.extra_strings.find("probe");
        if (tag == e.metrics.extra_strings.end() || tag->second != probe) continue;
        if (faster(e, best)) best = &e;
        if (cold_cuda_gemv) {
            const auto warps = e.shape.find("warps");
            if (warps != e.shape.end() && warps->second == 4 && faster(e, best_four_warps))
                best_four_warps = &e;
        }
    }
    // The Q4_0 proxy supplies a shared hint. Keep the smaller CTA when its
    // cold timing is within 3% of the winner across the supported geometries.
    if (best_four_warps && *median_us(*best_four_warps->timing) / *median_us(*best->timing) <= 1.03)
        return best_four_warps;
    return best;
}

const DeviceInfo* select_profile_device(const RunReport& report, const RunOptions& options) {
    const auto backend = options.run_cuda ? BackendKind::Cuda :
                         options.run_vulkan ? BackendKind::Vulkan : BackendKind::Cpu;
    const bool single_backend = options.run_cuda + options.run_vulkan + options.run_cpu == 1;
    const auto device = std::find_if(report.devices.begin(), report.devices.end(), [&](const auto& dev) {
        if ((single_backend || options.device_index >= 0) && dev.backend != backend) return false;
        if (options.device_index >= 0 && dev.index != options.device_index) return false;
        if (dev.backend == BackendKind::Vulkan && options.vulkan_device_filter >= 0 &&
            dev.index != options.vulkan_device_filter) return false;
        const auto matches = [&](const auto& row) {
            return row.backend == dev.backend && row.device_index == dev.index;
        };
        return std::any_of(report.benchmarks.begin(), report.benchmarks.end(), [&](const auto& entry) {
                   return matches(entry) && has_valid_measurement(entry);
               });
    });
    return device == report.devices.end() ? nullptr : &*device;
}

bool import_mmq_measurements(RunReport& report, const DeviceInfo& target, const RunReport& offline) {
    if (target.backend != BackendKind::Cuda || target.device_uuid.empty()) return false;
    const auto same_slot = [&](const auto& device) {
        return device.backend == target.backend && device.index == target.index;
    };
    const auto slot = std::find_if(report.devices.begin(), report.devices.end(), same_slot);
    if (slot == report.devices.end() || slot->device_uuid != target.device_uuid ||
        std::count_if(slot + 1, report.devices.end(), same_slot)) return false;
    const auto matches = [&](const DeviceInfo& device) {
        return device.backend == target.backend && device.device_uuid == target.device_uuid;
    };
    if (std::count_if(offline.devices.begin(), offline.devices.end(), matches) != 1) return false;
    const auto source = std::find_if(offline.devices.begin(), offline.devices.end(), matches);
    if (std::count_if(offline.devices.begin(), offline.devices.end(), [&](const auto& device) {
            return device.backend == source->backend && device.index == source->index;
        }) != 1) return false;

    std::vector<MmqMeasurement> samples;
    std::vector<std::pair<MmqMeasurement, const BenchmarkEntry*>> entries;
    for (const auto& row : offline.benchmarks) {
        if (row.backend != source->backend || row.device_index != source->index ||
            (!row.device_uuid.empty() && row.device_uuid != source->device_uuid)) continue;
        if (auto sample = mmq_measurement(row)) {
            samples.push_back(*sample);
            entries.emplace_back(std::move(*sample), &row);
        }
    }
    remove_conflicting_mmq_measurements(samples);
    if (samples.empty()) return false;
    std::vector<MmqMeasurement> existing;
    for (const auto& row : report.benchmarks) {
        if (row.backend != target.backend || row.device_index != target.index ||
            (!row.device_uuid.empty() && row.device_uuid != target.device_uuid)) continue;
        if (auto sample = mmq_measurement(row)) existing.push_back(std::move(*sample));
    }
    // Reimporting an identical race is idempotent. Keep an existing race intact
    // if another file disagrees on a candidate already present in the report.
    for (const auto& sample : samples) {
        if (std::any_of(existing.begin(), existing.end(), [&](const auto& previous) {
                return mmq_candidate_identity(previous) == mmq_candidate_identity(sample) && previous != sample;
            })) return false;
    }
    for (const auto& sample : samples) {
        if (std::find(existing.begin(), existing.end(), sample) != existing.end()) continue;
        const auto match = std::find_if(entries.begin(), entries.end(), [&](const auto& entry) {
            return entry.first == sample;
        });
        auto& entry = report.benchmarks.emplace_back(*match->second);
        entry.device_index = target.index;
        entry.device_uuid = target.device_uuid;
        entry.dtype = sample.dtype;
        entry.id = "cuda" + std::to_string(target.index) + ".mmq." + sample.dtype + "." +
                   std::to_string(sample.m) + "." + std::to_string(sample.n) + "." + std::to_string(sample.k) +
                   (sample.l2_resident ? ".l2." : ".cold.") + sample.stable_candidate_id;
        entry.shape["candidate_id"] = sample.candidate_id;
        entry.metrics.extra_strings.erase("candidate_id");
        entry.metrics.extra_strings.erase("candidate_key");
        entry.metrics.extra_strings["stable_candidate_id"] = sample.stable_candidate_id;
        report.device_profiles.clear();
    }
    return true;
}

static DeviceProfile reduce_device_profile(const RunReport& report, const DeviceInfo& device) {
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
    if (device.l2_size_heuristic) profile.heuristic_l2_bytes = device.l2_cache_bytes;
    else profile.reported_l2_bytes = device.l2_cache_bytes;
    profile.vk_supports_int_dot = device.backend == BackendKind::Vulkan && device.vk_supports_int_dot;
    const bool cuda = device.backend == BackendKind::Cuda;
    const bool vulkan = device.backend == BackendKind::Vulkan;
    constexpr int64_t mib = 1024 * 1024;
    const auto cold_read = cold_read_bytes(device.backend, profile.reported_l2_bytes);
    const auto cold_copy = std::max<uint64_t>(64 * mib, cache_multiple(profile.reported_l2_bytes, 2));
    const auto record_peak = [](double& peak, double value) {
        if (positive_finite(value)) peak = std::max(peak, value);
    };
    const auto record_floor = [](double& floor, double value) {
        if (positive_finite(value) && (floor == 0.0 || value < floor)) floor = value;
    };

    struct Transfer {
        int64_t bulk_bytes = 0;
        double bandwidth = 0.0;
        double small_us = 0.0;
        std::string timer_source;
    } h2d, d2h;
    std::map<uint64_t, double> l1, l2;
    std::map<int64_t, double> gemv_latency, gemm_latency;
    double canonical_fp16 = 0.0, canonical_int8 = 0.0, canonical_copy = 0.0;
    double cuda_eager_us = 0.0;
    for (const auto& e : report.benchmarks) {
        if (!has_valid_measurement(e)) continue;
        const double bw = e.metrics.achieved_bandwidth_gbps.value_or(0.0);
        const double us = *median_us(*e.timing);
        if (e.backend == BackendKind::Cpu && e.device_index == 0) {
            if (e.id == "cpu0.transfer.profile_ddr") record_peak(profile.cpu_ddr_bw_gbps, bw);
            if (e.id == "cpu0.gemv.profile_q4") record_peak(profile.cpu_q4_gemv_gbps, bw);
        }
        if (e.backend != device.backend || e.device_index != device.index ||
            (!e.device_uuid.empty() && e.device_uuid != device.device_uuid)) continue;
        if (e.suite == "transfer") {
            const auto size = e.shape.find("bytes");
            const auto bytes = size == e.shape.end() || size->second < 0 ? 0 : size->second;
            const auto kind = [&](std::string_view name) {
                return e.id.find(name) != std::string::npos;
            };
            Transfer* transfer = nullptr;
            if (cuda || vulkan) {
                if (kind(cuda ? ".transfer.pinned_h2d." : ".transfer.h2d_stage.")) transfer = &h2d;
                if (kind(cuda ? ".transfer.pinned_d2h." : ".transfer.d2h_stage.")) transfer = &d2h;
            }
            if (transfer) {
                if (bytes == 4096 && positive_finite(us) && us > transfer->small_us) {
                    transfer->small_us = us;
                    const auto ts = e.metrics.extra_strings.find("timer_source");
                    transfer->timer_source = ts != e.metrics.extra_strings.end() ? ts->second : "";
                }
                if (bytes > 4096 && bytes <= 64 * mib && bytes >= transfer->bulk_bytes && positive_finite(bw)) {
                    if (bytes > transfer->bulk_bytes) transfer->bandwidth = 0.0;
                    transfer->bulk_bytes = bytes;
                    record_peak(transfer->bandwidth, bw);
                }
            } else if ((cuda || vulkan) && static_cast<uint64_t>(bytes) >= cold_copy && kind(".transfer.vram_d2d.")) {
                record_peak(profile.measured_vram_copy_bw_gbps, bw);
                if (kind(".transfer.vram_d2d.profile.")) record_peak(canonical_copy, bw);
                if (vulkan) record_peak(profile.measured_hbm_bw_gbps, bw);
            } else if (!cuda && !vulkan && bytes >= 64 * mib) {
                if (e.id == "cpu0.transfer.profile_ddr") record_peak(profile.measured_hbm_bw_gbps, bw);
                if (kind(".transfer.memcpy.")) record_peak(profile.measured_hbm_bw_gbps, 2 * bw);
            }
        } else if (e.suite == "launch") {
            if (e.id.ends_with(".launch.single") || e.id.ends_with(".launch.single_submit") ||
                e.id == "cpu0.launch.barrier_200x_amort") record_floor(profile.launch_floor_us, us);
            if (e.id.ends_with(".launch.async_1000")) record_peak(cuda_eager_us, us);
            if (e.id.ends_with(".launch.cuda_graph_1000") || e.id.ends_with(".launch.cmdbuf_500_barrier"))
                record_peak(profile.graph_replay_us, us);
        } else if (e.suite == "cache") {
            const auto size = e.shape.find("working_set_bytes");
            if (size == e.shape.end() || size->second <= 0 || !positive_finite(bw)) continue;
            const auto bytes = static_cast<uint64_t>(size->second);
            if (e.id.find(".cache.l1.") != std::string::npos) {
                record_peak(l1[bytes], bw);
            } else if (!cuda || e.id.find(".cache.read.") != std::string::npos) {
                record_peak(l2[bytes], bw);
                if (bytes >= cold_read) record_peak(profile.measured_hbm_bw_gbps, bw);
            }
        }

        const auto path = e.metrics.extra_strings.find("compute_path");
        const auto has_path = [&](std::string_view name) {
            return path != e.metrics.extra_strings.end() && path->second == name;
        };
        const double throughput = e.metrics.achieved_tflops.value_or(0.0);
        if (e.dtype.ends_with("_dp4a") || has_path("dp4a")) record_peak(profile.measured_dp4a_tops, throughput);
        if (e.suite == "gemm" && e.dtype == "fp32") record_peak(profile.measured_fp32_tflops, throughput);
        if ((e.suite == "gemm" || e.suite == "llm") && has_path("tensor_core")) {
            if (e.dtype == "fp16" || e.dtype == "fp16_tc") {
                record_peak(profile.measured_fp16_tc_tflops, throughput);
                if (cuda && e.id.ends_with(".gemm.profile.fp16")) record_peak(canonical_fp16, throughput);
            } else if (e.dtype == "int8" || e.dtype == "int8_tc") {
                record_peak(profile.measured_int8_tc_tflops, throughput);
                if (cuda && e.id.ends_with(".gemm.profile.int8")) record_peak(canonical_int8, throughput);
            } else if (e.dtype == "bf16" || e.dtype == "bf16_tc") {
                record_peak(profile.measured_bf16_tc_tflops, throughput);
            } else if (cuda && e.dtype == "fp8") {
                record_peak(profile.measured_fp8_tc_tflops, throughput);
            } else if (cuda && e.dtype == "fp4") {
                record_peak(profile.measured_fp4_tc_tflops, throughput);
            }
        }
        if (cuda && !device.device_uuid.empty()) {
            if (auto sample = mmq_measurement(e)) {
                const auto& implementation = e.metrics.extra_strings.at("implementation");
                if (profile.mmq_implementation.empty() || implementation == kMmqImplementation)
                    profile.mmq_implementation = implementation;
                profile.mmq_measurements.push_back(std::move(*sample));
            }
        }
        if (e.suite != "calibration" || device.backend == BackendKind::Cuda) continue;
        const auto probe = e.metrics.extra_strings.find("probe");
        const auto m = e.shape.find("M");
        if (probe == e.metrics.extra_strings.end() || m == e.shape.end()) continue;
        if (probe->second != "crossover_gemv" && probe->second != "crossover_gemm") continue;
        auto& times = probe->second == "crossover_gemv" ? gemv_latency : gemm_latency;
        auto [it, inserted] = times.emplace(m->second, us);
        if (!inserted) it->second = std::min(it->second, us);
    }
    if (canonical_copy) profile.measured_vram_copy_bw_gbps = canonical_copy;
    if (canonical_fp16) profile.measured_fp16_tc_tflops = canonical_fp16;
    if (canonical_int8) profile.measured_int8_tc_tflops = canonical_int8;
    profile.pcie_h2d_gbps = h2d.bandwidth;
    profile.pcie_d2h_gbps = d2h.bandwidth;
    profile.pcie_h2d_latency_us = h2d.small_us;
    profile.pcie_d2h_latency_us = d2h.small_us;
    if (h2d.small_us && d2h.small_us) {
        profile.pcie_latency_us = h2d.small_us / 2 + d2h.small_us / 2;
        if (!h2d.timer_source.empty() && !d2h.timer_source.empty()) {
            profile.pcie_latency_source = (h2d.timer_source == d2h.timer_source) ? h2d.timer_source : "mixed";
        }
    } else if (h2d.small_us) {
        profile.pcie_latency_source = h2d.timer_source;
    } else if (d2h.small_us) {
        profile.pcie_latency_source = d2h.timer_source;
    }
    profile.recommend_cuda_graph = device.backend == BackendKind::Cuda && profile.graph_replay_us > 0.0 &&
                                   cuda_eager_us > 1.5 * profile.graph_replay_us;
    const auto gemv_probe = device.backend == BackendKind::Cuda ? kCudaGemvLayoutProbe : "gemv_layout";
    if (const auto* best = select_calibration_winner(report, device, gemv_probe)) {
        if (device.backend == BackendKind::Cuda) {
            profile.preferred_gemv_warps = std::max(0, shape_int(*best, "warps"));
            profile.preferred_gemv_rows_per_warp = std::max(0, shape_int(*best, "rows_per_warp"));
        } else if (device.backend == BackendKind::Vulkan) {
            profile.preferred_vk_gemv_rows = std::max(0, shape_int(*best, "rows_per_wg"));
        }
        if (best->dtype == "q4_0_dp4a" || best->dtype == "q4_0_int_dot")
            record_peak(profile.measured_dp4a_gemv_gbps, best->metrics.achieved_bandwidth_gbps.value_or(0.0));
    }
    profile.calibrated = (profile.preferred_gemv_warps && profile.preferred_gemv_rows_per_warp) ||
                         profile.preferred_vk_gemv_rows > 0;
    if (profile.calibrated && device.cooperative_matrix) {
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
    const uint64_t l2_bound = profile.reported_l2_bytes ? profile.reported_l2_bytes : cold_read / 2;
    // Derive L1 search ceiling from reported unified L1/shared SRAM when known (e.g. 228 KiB on sm_90/100/120).
    uint64_t l1_max_ws = device.shared_mem_per_sm_bytes ? device.shared_mem_per_sm_bytes : uint64_t{256 * 1024};
    if (l2_bound > 0 && l1_max_ws >= l2_bound) l1_max_ws = l2_bound > 1 ? l2_bound - 1 : 0;
    profile.empirical_l1_kb = cache_cliff(l1, 0, l1_max_ws).first / 1024;
    const auto [l2_bytes, l2_bw] = cache_cliff(l2, 256 * 1024, l2_bound);
    profile.empirical_l2_bytes = l2_bytes;
    if (l2_bytes) profile.measured_l2_bw_gbps = l2_bw;
    remove_conflicting_mmq_measurements(profile.mmq_measurements);
    profile.storage = report.storage;
    return profile;
}

DeviceProfile make_device_profile(const RunReport& report, const DeviceInfo& device) {
    const auto profile = std::find_if(report.device_profiles.begin(), report.device_profiles.end(), [&](const auto& p) {
        return p.backend == device.backend && p.device_index == device.index && p.device_uuid == device.device_uuid;
    });
    return profile != report.device_profiles.end() ? *profile : reduce_device_profile(report, device);
}

namespace {

std::vector<DeviceProfile> collect_profiles(const RunReport& report) {
    std::vector<DeviceProfile> profiles;
    profiles.reserve(report.devices.size());
    for (const auto& device : report.devices) profiles.push_back(reduce_device_profile(report, device));
    return profiles;
}

} // namespace

void resolve_calibration(RunReport& report) {
    report.device_profiles = collect_profiles(report);
    for (auto& entry : report.benchmarks) {
        if (entry.suite != "gemv" || !has_valid_measurement(entry)) continue;
        const auto profile = std::find_if(report.device_profiles.begin(), report.device_profiles.end(), [&](const auto& p) {
            return p.backend == entry.backend && p.device_index == entry.device_index;
        });
        const double bw = entry.metrics.achieved_bandwidth_gbps.value_or(0.0);
        entry.metrics.theoretical_ceiling_pct.reset();
        if (profile != report.device_profiles.end() && positive_finite(profile->measured_hbm_bw_gbps) && positive_finite(bw)) {
            const double pct = 100 * (bw / profile->measured_hbm_bw_gbps);
            if (positive_finite(pct)) entry.metrics.theoretical_ceiling_pct = pct;
        }
    }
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
        << "  \"heuristic_l2_bytes\": " << p.heuristic_l2_bytes << ",\n"
        << "  \"l2_size_bytes\": " << p.l2_size_bytes() << ",\n"
        << "  \"l2_size_heuristic\": " << (!p.reported_l2_bytes && !p.empirical_l2_bytes && p.heuristic_l2_bytes ? "true" : "false") << ",\n"
        << "  \"l2_size_empirical\": " << (p.empirical_l2_bytes ? "true" : "false") << ",\n"
        << "  \"l2_size_source\": \"" << p.l2_size_source() << "\",\n"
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
    out << ",\n  \"measured_vram_copy_bw_gbps\": " << p.measured_vram_copy_bw_gbps;
    std::vector<MmqMeasurement> measurements;
    for (auto sample : p.mmq_measurements) {
        if (normalize_mmq_measurement(sample, p.mmq_implementation)) measurements.push_back(std::move(sample));
    }
    remove_conflicting_mmq_measurements(measurements);
    if (!measurements.empty() && p.backend == BackendKind::Cuda && !p.device_uuid.empty()) {
        out << ",\n  \"mmq_implementation\": \"" << p.mmq_implementation << "\",\n  \"mmq_measurements\": [";
        for (size_t i = 0; i < measurements.size(); ++i) {
            const auto& sample = measurements[i];
            if (i) out << ',';
            out << "\n    {\"dtype\": \"" << json_escape(sample.dtype) << "\", \"m\": " << sample.m
                << ", \"n\": " << sample.n << ", \"k\": " << sample.k
                << ", \"candidate_id\": " << sample.candidate_id
                << ", \"stable_candidate_id\": \"" << sample.stable_candidate_id << '"'
                << ", \"shared_bytes\": " << sample.shared_bytes
                << ", \"l2_resident\": " << (sample.l2_resident ? "true" : "false")
                << ", \"median_us\": " << sample.median_us << '}';
        }
        out << "\n  ]";
    }
    // The kernprobe workbench reads these display fields.
    if (p.empirical_l2_bytes) out << ",\n  \"empirical_l2_cliff_bytes\": " << p.empirical_l2_bytes;
    if (p.preferred_gemv_warps && p.preferred_gemv_rows_per_warp) {
        out << ",\n  \"optimal_gemv_geometry\": {\"warps\": " << p.preferred_gemv_warps
            << ", \"rows_per_warp\": " << p.preferred_gemv_rows_per_warp << '}';
    }
    if (p.measured_dp4a_tops > 0.0) out << ",\n  \"measured_dp4a_tops\": " << p.measured_dp4a_tops;
    if (p.measured_fp32_tflops > 0.0) out << ",\n  \"measured_fp32_tflops\": " << p.measured_fp32_tflops;
    if (p.measured_bf16_tc_tflops > 0.0) out << ",\n  \"measured_bf16_tc_tflops\": " << p.measured_bf16_tc_tflops;
    if (p.measured_fp8_tc_tflops > 0.0) out << ",\n  \"measured_fp8_tc_tflops\": " << p.measured_fp8_tc_tflops;
    if (p.measured_fp4_tc_tflops > 0.0) out << ",\n  \"measured_fp4_tc_tflops\": " << p.measured_fp4_tc_tflops;
    if (p.host_ram_mb > 0.0) out << ",\n  \"host_ram_mb\": " << p.host_ram_mb;
    if (p.cpu_ddr_bw_gbps > 0.0) out << ",\n  \"cpu_ddr_bw_gbps\": " << p.cpu_ddr_bw_gbps;
    if (p.cpu_q4_gemv_gbps > 0.0) out << ",\n  \"cpu_q4_gemv_gbps\": " << p.cpu_q4_gemv_gbps;
    if (p.pcie_h2d_gbps > 0.0) out << ",\n  \"pcie_h2d_gbps\": " << p.pcie_h2d_gbps;
    if (p.pcie_d2h_gbps > 0.0) out << ",\n  \"pcie_d2h_gbps\": " << p.pcie_d2h_gbps;
    if (p.pcie_latency_us > 0.0) out << ",\n  \"pcie_latency_us\": " << p.pcie_latency_us;
    if (p.pcie_h2d_latency_us > 0.0) out << ",\n  \"pcie_h2d_latency_us\": " << p.pcie_h2d_latency_us;
    if (p.pcie_d2h_latency_us > 0.0) out << ",\n  \"pcie_d2h_latency_us\": " << p.pcie_d2h_latency_us;
    if (!p.pcie_latency_source.empty()) out << ",\n  \"pcie_latency_source\": \"" << json_escape(p.pcie_latency_source) << '"';
    if (p.storage.has_value()) out << ",\n  \"storage\": " << storage_json_object(*p.storage, "  ");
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
    out << "Residency      " << fmt_num(e.total_bytes / mib, 2) << " / " << fmt_num(e.usable_vram_mb, 2)
        << " MiB " << (profile.backend == BackendKind::Cpu ? "RAM" : "VRAM")
        << " (" << e.placement << ")";
    if (e.vram_reserve_mb > 0.0) {
        out << " [physical " << fmt_num(profile.vram_total_mb, 2) << " MiB - "
            << fmt_num(e.vram_reserve_mb, 2) << " MiB reserve]";
    } else {
        out << " [static physical capacity; excludes OS/WDDM reserve]";
    }
    out << "\n";
    if (profile.backend != BackendKind::Cpu && e.ram_reserve_mb > 0.0) {
        out << "Host RAM       " << fmt_num(e.usable_host_ram_mb, 2) << " MiB usable [physical "
            << fmt_num(profile.host_ram_mb, 2) << " MiB - " << fmt_num(e.ram_reserve_mb, 2) << " MiB reserve]\n";
    }
    if (e.hybrid_decode_timing) {
        out << "Cold experts   CPU on the current token (uniform routing, serial estimate, no cache admissions)\n";
    }
    if (e.cuda_online_prefill) out << "Prefill assumes causal text attention, with FP16 online GQA on eligible CUDA layers from 512 tokens.\n";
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
        << "  \"capacity_basis\": \"static_physical\",\n"
        << "  \"capacity_note\": \"vram_total_mb and host_ram_mb are static physical capacities, not live OS/WDDM usable budgets after desktop/driver reserve\",\n"
        << "  \"vram_reserve_mb\": " << e.vram_reserve_mb << ",\n"
        << "  \"ram_reserve_mb\": " << e.ram_reserve_mb << ",\n"
        << "  \"usable_vram_mb\": " << e.usable_vram_mb << ",\n"
        << "  \"usable_host_ram_mb\": " << e.usable_host_ram_mb << ",\n"
        << "  \"fits_vram\": " << (e.fits_vram ? "true" : "false") << ",\n"
        << "  \"placement\": \"" << e.placement << "\",\n"
        << "  \"decode_tok_per_s\": " << e.decode_tok_per_s << ",\n"
        << "  \"hybrid_decode_tok_per_s\": " << fmt_opt_num(e.hybrid_decode_tok_per_s, 6, "null") << ",\n"
        << "  \"hybrid_decode_model\": ";
    if (e.hybrid_decode_timing) {
        const auto& timing = *e.hybrid_decode_timing;
        out << "{\"cold_expert_path\": \"cpu_in_place\", \"routing\": \"uniform\", \"overlap\": false, "
            << "\"cache_admissions\": false, \"gpu_us\": " << timing.gpu_us
            << ", \"host_input_us\": " << timing.host_input_us
            << ", \"cpu_experts_us\": " << timing.cpu_experts_us
            << ", \"gpu_output_us\": " << timing.gpu_output_us << '}';
    } else out << "null";
    out << ",\n  \"prefill_attention_model\": \""
        << (e.cuda_online_prefill ? "cuda_causal_text_gqa_online_from_512" : "causal_text_fp32") << "\",\n"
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
            out << " | L2: " << fmt_num(static_cast<double>(d.l2_cache_bytes) / (1024.0 * 1024.0), 1)
                << (d.l2_size_heuristic ? " MiB (heuristic)" : " MiB (reported)");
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

    if (!report.device_profiles.empty()) {
        out << "\n--- ASCII Roofline & Hardware Ceilings ---";
        for (const auto& r : report.device_profiles) {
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
        std::string med_s = b.timing ? fmt_opt_num(median_us(*b.timing)) : "-";
        std::string iqr_s = b.timing ? fmt_opt_num(timing_us(b.timing->iqr, b.timing->unit)) : "-";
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

std::string markdown_cell(std::string_view text) {
    std::string escaped;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        switch (c) {
            case '\r':
                if (i + 1 < text.size() && text[i + 1] == '\n') ++i;
                [[fallthrough]];
            case '\n': escaped += ' '; break;
            case '|': escaped += "&#124;"; break;
            case '\\': escaped += "&#92;"; break;
            case '&': escaped += "&amp;"; break;
            case '<': escaped += "&lt;"; break;
            case '>': escaped += "&gt;"; break;
            default:
                if (std::string_view("*_~\x60[]!").find(c) != std::string_view::npos) escaped += '\\';
                escaped += c;
        }
    }
    return escaped;
}

std::string render_markdown_report(const RunReport& report) {
    std::ostringstream oss;
    oss << "# inferpeak Roofline & Microarchitecture Report\n\n";
    oss << "- Generated: " << markdown_cell(report.generated_at) << "\n";
    oss << "- Host: " << markdown_cell(report.host.cpu_model) << " (" << report.host.cpu_cores << " threads, "
        << fmt_num(report.host.ram_mb / 1024.0, 1) << " GB RAM)\n\n";

    oss << "## Discovered Devices\n\n";
    oss << "| Backend | Index | Device | Driver | Mem (MB) | L2 (MB) | Peak BW (GB/s) | Peak FP16 (TF) | Features |\n";
    oss << "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |\n";
    const auto resolved = report.device_profiles.empty() ? collect_profiles(report) : std::vector<DeviceProfile>{};
    const auto& profiles = report.device_profiles.empty() ? resolved : report.device_profiles;
    for (size_t i = 0; i < report.devices.size(); ++i) {
        const auto& d = report.devices[i];
        const auto& profile = profiles.at(i);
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
        oss << "| " << to_string(d.backend) << " | " << d.index << " | " << markdown_cell(d.name) << " | "
            << markdown_cell(d.driver_version) << " | " << fmt_num(d.vram_total_mb, 0) << " | "
            << fmt_num(static_cast<double>(d.l2_cache_bytes) / (1024.0 * 1024.0), 1) << " | "
            << fmt_num(profile.measured_hbm_bw_gbps, 1) << " | " << fmt_num(profile.measured_fp16_tc_tflops, 2) << " | "
            << markdown_cell(feat) << " |\n";
    }

    if (!profiles.empty()) {
        oss << "\n## Roofline Diagnostics\n\n";
        oss << "| Device | Peak BW (GB/s) | Peak FP16 (TF) | Peak FP32 (TF) | Ridge AI (FP16) | 4 KiB H2D/D2H median avg (us) | H2D BW (GB/s) | Launch Floor (us) |\n";
        oss << "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n";
        for (const auto& r : profiles) {
            oss << "| " << to_string(r.backend) << ":" << r.device_index << " " << markdown_cell(r.device_name)
                << " | " << fmt_num(r.measured_hbm_bw_gbps, 1)
                << " | " << fmt_num(r.measured_fp16_tc_tflops, 2)
                << " | " << fmt_num(r.measured_fp32_tflops, 2)
                << " | " << fmt_num(ridge_point(r.measured_fp16_tc_tflops, r.measured_hbm_bw_gbps), 1)
                << " | " << fmt_num(r.pcie_latency_us, 2)
                << " | " << fmt_num(r.pcie_h2d_gbps, 2)
                << " | " << fmt_num(r.launch_floor_us, 2) << " |\n";
        }
    }

    oss << "\n## Benchmark Results\n\n";
    oss << "| Device | Suite | Case | Dtype | Median (us) | IQR (us) | P95 (us) | BW (GB/s) | TFLOP/s | Ceiling % | Decode tok/s | Diagnosis |\n";
    oss << "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n";
    for (const auto& b : report.benchmarks) {
        oss << "| " << to_string(b.backend) << ":" << b.device_index
            << " | " << markdown_cell(b.suite)
            << " | " << markdown_cell(b.name)
            << " | " << markdown_cell(b.dtype)
            << " | " << (b.timing ? fmt_opt_num(median_us(*b.timing)) : "-")
            << " | " << (b.timing ? fmt_opt_num(timing_us(b.timing->iqr, b.timing->unit)) : "-")
            << " | " << (b.timing ? fmt_opt_num(timing_us(b.timing->p95, b.timing->unit)) : "-")
            << " | " << fmt_opt_num(b.metrics.achieved_bandwidth_gbps, 2)
            << " | " << fmt_opt_num(b.metrics.achieved_tflops, 3)
            << " | " << fmt_opt_num(b.metrics.theoretical_ceiling_pct, 1)
            << " | " << fmt_opt_num(b.metrics.decode_tok_per_s, 1)
            << " | " << (b.status == "pass" && b.metrics.bottleneck ? to_display(*b.metrics.bottleneck) : markdown_cell(b.status));
        if (b.status != "pass") oss << " (" << markdown_cell(b.notes) << ")";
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

    const auto write_identity = [&](const DeviceInfo& device) {
        oss << "\"backend\": \"" << to_string(device.backend) << "\", \"device_index\": " << device.index
            << ", \"uuid\": \"" << json_escape(device.device_uuid)
            << "\", \"device_name\": \"" << json_escape(device.name) << '"';
    };
    const auto write_ceiling = [&](double value) {
        if (positive_finite(value)) write_json_num(oss, value, full_precision);
        else oss << "null";
    };
    const auto write_ceilings = [&](const DeviceInfo& device, const DeviceProfile& profile) {
        const auto size = profile.l2_size_bytes();
        const bool has_l2 = positive_finite(profile.measured_l2_bw_gbps);
        const bool has_hbm = positive_finite(profile.measured_hbm_bw_gbps);
        const bool cpu = device.backend == BackendKind::Cpu;
        const auto memory_model = has_l2 ? (has_hbm ? (cpu ? "L2 + RAM" : "L2 + HBM") : "L2 only") :
                                  has_hbm ? (cpu ? "RAM-dominant" : "HBM-dominant") : "unavailable";
        oss << ", \"l2_size_bytes\": " << size
            << ", \"l2_size_heuristic\": " << (std::string_view(profile.l2_size_source()) == "heuristic" ? "true" : "false")
            << ", \"l2_size_empirical\": " << (profile.empirical_l2_bytes ? "true" : "false")
            << ", \"l2_size_source\": \"" << profile.l2_size_source() << '"'
            << ", \"empirical_l2_bytes\": " << profile.empirical_l2_bytes
            << ", \"reported_l2_bytes\": " << profile.reported_l2_bytes
            << ", \"heuristic_l2_bytes\": " << profile.heuristic_l2_bytes
            << ", \"memory_model\": \"" << memory_model << '"';
        for (const auto& [name, member] : kRooflineCeilings) {
            oss << ", \"" << name << "\": ";
            write_ceiling(profile.*member);
        }
    };
    const auto resolved = report.device_profiles.empty() ? collect_profiles(report) : std::vector<DeviceProfile>{};
    const auto& profiles = report.device_profiles.empty() ? resolved : report.device_profiles;
    oss << "  \"roofline_summary_version\": 1,\n";
    oss << "  \"roofline_by_device\": [";
    for (size_t i = 0; i < report.devices.size(); ++i) {
        if (i) oss << ',';
        oss << "\n    {";
        write_identity(report.devices[i]);
        write_ceilings(report.devices[i], profiles.at(i));
        oss << '}';
    }
    if (!profiles.empty()) oss << '\n' << "  ";
    oss << "],\n";

    const auto accelerator = std::find_if(report.devices.begin(), report.devices.end(),
                                          [](const auto& d) { return d.backend != BackendKind::Cpu; });
    if (accelerator != report.devices.end() && accelerator->backend == BackendKind::Cuda &&
        std::none_of(accelerator + 1, report.devices.end(), [](const auto& d) { return d.backend != BackendKind::Cpu; })) {
        const auto& profile = profiles[accelerator - report.devices.begin()];
        oss << "  \"roofline\": {";
        write_identity(*accelerator);
        write_ceilings(*accelerator, profile);
        oss << std::setprecision(full_precision)
            << ",\n    \"measured_hbm_bw_gbps\": " << profile.measured_hbm_bw_gbps << ",\n"
            << "    \"measured_vram_copy_bw_gbps\": " << profile.measured_vram_copy_bw_gbps << ",\n"
            << "    \"measured_l2_bw_gbps\": " << profile.measured_l2_bw_gbps << ",\n"
            << "    \"measured_fp16_tc_tflops\": " << profile.measured_fp16_tc_tflops << ",\n"
            << "    \"measured_fp32_tflops\": " << profile.measured_fp32_tflops << ",\n"
            << "    \"measured_dp4a_tops\": ";
        write_ceiling(profile.measured_dp4a_tops);
        oss << ",\n"
            << "    \"measured_int8_tc_tflops\": " << profile.measured_int8_tc_tflops << "\n"
            << "  },\n";
    }

    if (report.storage.has_value()) {
        oss << "  \"storage\": " << storage_json_object(*report.storage, "  ") << ",\n";
    }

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
        const auto& profile = profiles[i];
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
        if (d.shared_mem_per_sm_bytes > 0) {
            oss << "        \"shared_mem_per_sm_bytes\": " << d.shared_mem_per_sm_bytes << ",\n";
        }
        oss << "        \"l2_size_heuristic\": " << (d.l2_size_heuristic ? "true" : "false") << ",\n";
        oss << "        \"vram_total_mb\": "; write_json_num(oss, d.vram_total_mb, full_precision); oss << ",\n";
        oss << "        \"sm_count\": " << d.sm_count << ",\n";
        oss << "        \"subgroup_size\": " << d.subgroup_size << ",\n";
        oss << "        \"cooperative_matrix\": " << (d.cooperative_matrix ? "true" : "false") << ",\n";
        if (vulkan) oss << "        \"vk_supports_int_dot\": " << (d.vk_supports_int_dot ? "true" : "false") << ",\n";
        oss << "        \"peak_tflops_fp16\": "; write_json_num(oss, profile.measured_fp16_tc_tflops, full_precision); oss << ",\n";
        oss << "        \"peak_tflops_fp32\": "; write_json_num(oss, profile.measured_fp32_tflops, full_precision); oss << ",\n";
        oss << "        \"peak_tops_int8\": "; write_json_num(oss, profile.measured_int8_tc_tflops, full_precision); oss << ",\n";
        oss << "        \"peak_bandwidth_gbps\": "; write_json_num(oss, profile.measured_hbm_bw_gbps, full_precision); oss << ",\n";
        if (vulkan) {
            oss << "        \"pcie_h2d_gbps\": "; write_json_num(oss, profile.pcie_h2d_gbps, full_precision); oss << ",\n";
            oss << "        \"pcie_d2h_gbps\": "; write_json_num(oss, profile.pcie_d2h_gbps, full_precision); oss << ",\n";
            oss << "        \"pcie_latency_us\": "; write_json_num(oss, profile.pcie_latency_us, full_precision); oss << ",\n";
            oss << "        \"launch_floor_us\": "; write_json_num(oss, profile.launch_floor_us, full_precision); oss << ",\n";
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
        if (!b.device_uuid.empty()) oss << "      \"device_uuid\": \"" << json_escape(b.device_uuid) << "\",\n";
        oss << "      \"shape\": ";
        size_t sc = 0;
        if (b.shape_dimensions) {
            oss << '[';
            for (const auto dimension : *b.shape_dimensions) {
                if (sc++ > 0) oss << ", ";
                oss << dimension;
            }
            oss << "],\n";
        } else {
            oss << '{';
            for (const auto& [k, v] : b.shape) {
                if (sc++ > 0) oss << ", ";
                oss << "\"" << json_escape(k) << "\": " << v;
            }
            oss << "},\n";
        }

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
