#include "inferpeak/backend.hpp"
#include "inferpeak/diff.hpp"
#include "inferpeak/gguf_meta.hpp"
#include "inferpeak/report.hpp"
#include "inferpeak/stats.hpp"
#include "cpu/cpu_simd.hpp"
#include "calibration.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

#define CHECK(cond) do { \
    if (!(cond)) throw std::runtime_error("Check failed at line " + std::to_string(__LINE__) + ": " #cond); \
} while (false)

void test_timing_stats_and_bootstrap() {
    std::vector<double> samples = {10.0, 12.0, 11.0, 13.0, 10.5, 11.5, 14.0, 12.5, 11.2, 50.0};
    auto ts1 = inferpeak::compute_timing_stats(samples, "us", 500, 42);
    auto ts2 = inferpeak::compute_timing_stats(samples, "us", 500, 42);
    CHECK(ts1.samples_count == 10);
    CHECK(std::abs(ts1.median - 11.75) < 1e-6);
    CHECK(ts1.iqr > 0.0);
    CHECK(ts1.p95 > ts1.median);
    CHECK(ts1.bootstrap_ci.low <= ts1.median);
    CHECK(ts1.bootstrap_ci.high >= ts1.median);
    CHECK(std::abs(ts1.bootstrap_ci.low - ts2.bootstrap_ci.low) < 1e-9);
    CHECK(std::abs(ts1.bootstrap_ci.high - ts2.bootstrap_ci.high) < 1e-9);
}

void test_report_requires_valid_measurements() {
    inferpeak::RunReport report;
    auto failed = [] (const auto& run) {
        const auto json = inferpeak::render_bench_report_v1_json(run);
        return json.find("\"overall_status\": \"fail\"") != std::string::npos &&
               json.find("\"passed\": 0") != std::string::npos;
    };
    CHECK(failed(report));
    inferpeak::BenchmarkEntry entry;
    entry.timing = inferpeak::compute_timing_stats({}, "us");
    CHECK(entry.timing->samples_count == 0);
    report.benchmarks.push_back(entry);
    CHECK(failed(report));
    report.benchmarks.front().timing = inferpeak::compute_timing_stats({1.0, -1.0, 2.0}, "us");
    CHECK(failed(report));
    report.benchmarks.front().timing = inferpeak::compute_timing_stats({1.0, 2.0}, "us");
    CHECK(inferpeak::render_bench_report_v1_json(report).find("\"overall_status\": \"pass\"") != std::string::npos);
    inferpeak::BenchmarkEntry capped;
    capped.status = "skip";
    capped.notes = "Reduced to a smaller transfer size";
    capped.expected_skip = true;
    capped.skip_reason = "memory_budget";
    report.benchmarks.push_back(capped);
    CHECK(inferpeak::benchmark_run_succeeded(report));
    auto json = inferpeak::render_bench_report_v1_json(report);
    CHECK(json.find("\"overall_status\": \"partial\"") != std::string::npos);
    CHECK(json.find("\"skip_reason\": \"memory_budget\"") != std::string::npos);
    report.benchmarks.back().expected_skip = false;
    CHECK(!inferpeak::benchmark_run_succeeded(report));
    json = inferpeak::render_bench_report_v1_json(report);
    CHECK(json.find("\"overall_status\": \"fail\"") != std::string::npos);
    CHECK(json.find("\"failed\": 1") != std::string::npos);
}

void test_transfer_regression() {
    std::vector<std::pair<uint64_t, double>> pts = {
        {4096ULL, 5.0 + 4096.0 / 25000.0},
        {65536ULL, 5.0 + 65536.0 / 25000.0},
        {1048576ULL, 5.0 + 1048576.0 / 25000.0},
        {67108864ULL, 5.0 + 67108864.0 / 25000.0},
        {268435456ULL, 5.0 + 268435456.0 / 25000.0}
    };
    auto [t0, bw] = inferpeak::fit_transfer_model(pts);
    CHECK(std::abs(t0 - 5.0) < 0.05);
    CHECK(std::abs(bw - 25.0) < 0.1);
}

void test_bottleneck_classification() {
    using namespace inferpeak;
    CHECK(classify_bottleneck(3.0, 2.0, 100.0, 50.0) == BottleneckKind::LaunchBound);
    CHECK(classify_bottleneck(100.0, 2.0, 200.0, 80.0) == BottleneckKind::ComputeBound);
    CHECK(classify_bottleneck(100.0, 2.0, 4.0, 80.0) == BottleneckKind::BandwidthBound);
    CHECK(classify_bottleneck(100.0, 2.0, 80.0, 80.0) == BottleneckKind::Balanced);
}

inferpeak::RunReport make_sample_report(double gemm_us, double gemv_us, inferpeak::BottleneckKind gemv_bn, bool extra_case) {
    inferpeak::RunReport rep;
    rep.generated_at = inferpeak::utc_now_iso8601();
    rep.command_line = "inferpeak --quick";
    rep.host = inferpeak::probe_host_info();
    rep.devices = inferpeak::discover_cpu_devices(rep.host);
    rep.methodology.timer_backend = "cpu_chrono";
    rep.methodology.l2_flush_enabled = true;
    rep.methodology.l2_flush_buffer_bytes = 64ULL * 1024 * 1024;
    rep.methodology.device_l2_bytes = 16ULL * 1024 * 1024;

    inferpeak::RooflineDiagnostic rf;
    rf.backend = inferpeak::BackendKind::Cpu;
    rf.device_index = 0;
    rf.device_name = rep.host.cpu_model;
    rf.measured_peak_bw_gbps = 200.0;
    rf.measured_peak_tflops_fp16 = 0.5;
    rf.measured_peak_tflops_fp32 = 0.5;
    rf.ridge_point_fp16 = 2.5;
    rf.ridge_point_fp32 = 2.5;
    rep.rooflines.push_back(rf);

    inferpeak::BenchmarkEntry e1;
    e1.id = "cpu0.gemm.fp32.128";
    e1.suite = "gemm";
    e1.name = "GEMM FP32 </script> test";
    e1.backend = inferpeak::BackendKind::Cpu;
    e1.dtype = "fp32";
    e1.shape = {{"M", 128}, {"N", 128}, {"K", 128}};
    e1.timing = inferpeak::compute_timing_stats({gemm_us, gemm_us + 1.0, gemm_us + 2.0}, "us");
    e1.metrics.achieved_tflops = 0.4;
    e1.metrics.arithmetic_intensity_flops_per_byte = 42.0;
    e1.metrics.bottleneck = inferpeak::BottleneckKind::ComputeBound;
    rep.benchmarks.push_back(e1);

    inferpeak::BenchmarkEntry e2;
    e2.id = "cpu0.gemv.fp16.m1";
    e2.suite = "gemv";
    e2.name = "GEMV FP16 M=1";
    e2.backend = inferpeak::BackendKind::Cpu;
    e2.dtype = "fp16";
    e2.shape = {{"M", 1}, {"N", 4096}, {"K", 4096}};
    e2.timing = inferpeak::compute_timing_stats({gemv_us, gemv_us + 2.0, gemv_us + 4.0}, "us");
    e2.metrics.achieved_bandwidth_gbps = 45.0;
    e2.metrics.achieved_tflops = 0.045;
    e2.metrics.arithmetic_intensity_flops_per_byte = 1.0;
    e2.metrics.decode_tok_per_s = 2.8;
    e2.metrics.bottleneck = gemv_bn;
    rep.benchmarks.push_back(e2);

    if (extra_case) {
        inferpeak::BenchmarkEntry e3;
        e3.id = "cpu0.context.gdn.512";
        e3.suite = "context";
        e3.name = "GatedDeltaNet seq=512";
        e3.backend = inferpeak::BackendKind::Cpu;
        e3.dtype = "fp32";
        e3.shape = {{"seq_len", 512}};
        e3.timing = inferpeak::compute_timing_stats({150.0, 152.0, 151.0}, "us");
        e3.metrics.achieved_bandwidth_gbps = 12.0;
        e3.metrics.bottleneck = inferpeak::BottleneckKind::BandwidthBound;
        rep.benchmarks.push_back(e3);
    }
    return rep;
}

void test_report_and_html_export() {
    auto rep = make_sample_report(100.0, 500.0, inferpeak::BottleneckKind::BandwidthBound, true);

    std::string json = inferpeak::render_bench_report_v1_json(rep);
    CHECK(json.find("\"schema_version\": \"bench_report.v1\"") != std::string::npos);
    CHECK(json.find("\"bootstrap_ci\"") != std::string::npos);
    CHECK(json.find("\"clock_temp_samples\"") != std::string::npos);
    CHECK(json.find("\"compute_bound\"") != std::string::npos);

    std::string md = inferpeak::render_markdown_report(rep);
    CHECK(md.find("# inferpeak Roofline") != std::string::npos);

    std::string html = inferpeak::render_html_report(rep);
    CHECK(html.find("<!DOCTYPE html>") != std::string::npos);
    CHECK(html.find("<canvas id=\"cRoofline\">") != std::string::npos);
    CHECK(html.find("<canvas id=\"cTransfer\">") != std::string::npos);
    CHECK(html.find("<canvas id=\"cCache\">") != std::string::npos);
    CHECK(html.find("<canvas id=\"cContext\">") != std::string::npos);
    // Offline guarantee: zero external HTTP/HTTPS references
    CHECK(html.find("http://") == std::string::npos);
    CHECK(html.find("https://") == std::string::npos);
    // Script-safe escaping of </script> inside embedded JSON
    CHECK(html.find("GEMM FP32 <\\/script> test") != std::string::npos);
    CHECK(html.find("</script>") == html.rfind("</script>"));
}

void test_json_roundtrip_and_diff() {
    auto base = make_sample_report(200.0, 500.0, inferpeak::BottleneckKind::BandwidthBound, false);
    auto target = make_sample_report(100.0, 600.0, inferpeak::BottleneckKind::ComputeBound, true);

    std::string base_json = inferpeak::render_bench_report_v1_json(base);
    std::string target_json = inferpeak::render_bench_report_v1_json(target);

    inferpeak::RunReport parsed_base, parsed_target;
    std::string err;
    CHECK(inferpeak::load_bench_report_v1_json(base_json, parsed_base, err));
    CHECK(inferpeak::load_bench_report_v1_json(target_json, parsed_target, err));
    CHECK(parsed_base.benchmarks.size() == 2);
    CHECK(parsed_target.benchmarks.size() == 3);

    inferpeak::RunReport bad_rep;
    CHECK(!inferpeak::load_bench_report_v1_json("{bad json", bad_rep, err));
    CHECK(!inferpeak::load_bench_report_v1_json("{\"schema_version\":\"other\"}", bad_rep, err));

    auto diff = inferpeak::compute_report_diff(parsed_base, parsed_target, 2.0);
    CHECK(diff.improved_count == 1);
    CHECK(diff.regressed_count == 1);
    CHECK(diff.added_count == 1);
    CHECK(diff.removed_count == 0);

    bool found_shift = false;
    for (const auto& r : diff.rows) {
        if (r.id == "cpu0.gemm.fp32.128") {
            CHECK(r.status == "improved");
            CHECK(r.speedup && std::abs(*r.speedup - 2.0) < 0.05);
            CHECK(r.delta_pct && *r.delta_pct < -45.0);
        } else if (r.id == "cpu0.gemv.fp16.m1") {
            CHECK(r.status == "regressed");
            CHECK(r.bottleneck_shift == "Bandwidth-bound -> Compute-bound");
            found_shift = true;
        }
    }
    CHECK(found_shift);

    std::ostringstream oss;
    inferpeak::print_diff_terminal(diff, oss);
    CHECK(oss.str().find("Bandwidth-bound -> Compute-bound") != std::string::npos);

    std::string dmd = inferpeak::render_diff_markdown(diff);
    CHECK(dmd.find("Delta Comparison") != std::string::npos);

    std::string html_with_diff = inferpeak::render_html_report(parsed_target, &diff);
    CHECK(html_with_diff.find("\"improved\":1") != std::string::npos);
}

struct TempFile {
    std::filesystem::path path;
    explicit TempFile(const char* suffix)
        : path(std::filesystem::temp_directory_path() /
               ("inferpeak-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + suffix)) {}
    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

void test_device_profile_peaks() {
    using namespace inferpeak;
    RunReport report;
    report.host.ram_mb = 32768.0;
    auto& device = report.devices.emplace_back();
    device.backend = BackendKind::Cuda;
    auto& roof = report.rooflines.emplace_back();
    roof.backend = device.backend;
    roof.measured_peak_bw_gbps = 513.2123456789;
    roof.measured_peak_tflops_fp16 = 50.4;

    BenchmarkEntry gemm;
    gemm.backend = device.backend;
    gemm.suite = "gemm";
    gemm.dtype = "fp16";
    gemm.timing = compute_timing_stats({1.0}, "us");
    gemm.metrics.extra_strings["compute_path"] = "tensor_core";
    gemm.metrics.achieved_tflops = 55.7123456789;
    report.benchmarks.push_back(gemm);
    gemm.metrics.extra_strings.clear();
    gemm.metrics.achieved_tflops = 1000.0;
    report.benchmarks.push_back(gemm);
    gemm.dtype = "int8";
    gemm.metrics.extra_strings["compute_path"] = "tensor_core";
    gemm.metrics.achieved_tflops = 157.4123456789;
    report.benchmarks.push_back(gemm);

    const auto profile = make_device_profile(report, device);
    RunReport exported;
    std::string err;
    CHECK(load_bench_report_v1_json(render_bench_report_v1_json(report), exported, err));
    CHECK(profile.measured_hbm_bw_gbps == roof.measured_peak_bw_gbps &&
          profile.host_ram_mb == report.host.ram_mb &&
          profile.measured_hbm_bw_gbps == exported.devices.at(0).peak_bandwidth_gbps &&
          profile.measured_fp16_tc_tflops == *report.benchmarks.at(0).metrics.achieved_tflops &&
          profile.measured_fp16_tc_tflops == exported.devices.at(0).peak_tflops_fp16 &&
          profile.measured_int8_tc_tflops == exported.benchmarks.at(2).metrics.achieved_tflops);
}

void test_vulkan_profile_reduction() {
    using namespace inferpeak;
    RunReport report;
    report.host.ram_mb = 32768;
    auto& device = report.devices.emplace_back();
    device.backend = BackendKind::Vulkan;
    device.index = 1;
    device.name = "Vulkan calibration GPU";
    device.vram_total_mb = 512;
    device.l2_cache_bytes = 4 * 1024 * 1024;

    const auto add = [&](std::string id, std::string suite, double us) -> BenchmarkEntry& {
        auto& e = report.benchmarks.emplace_back();
        e.id = "vk1." + id;
        e.suite = std::move(suite);
        e.backend = device.backend;
        e.device_index = device.index;
        e.timing = compute_timing_stats({us}, "us");
        return e;
    };
    constexpr int64_t mib = 1024 * 1024;
    const auto transfer = [&](const char* id, int64_t bytes, double us, double bw) -> BenchmarkEntry& {
        auto& e = add(id, "transfer", us);
        e.shape["bytes"] = bytes;
        e.metrics.achieved_bandwidth_gbps = bw;
        return e;
    };
    transfer("transfer.h2d_stage.4KB", 4096, 3.123456789, 1);
    transfer("transfer.d2h_stage.4KB", 4096, 5.123456789, 1);
    transfer("transfer.h2d_stage.64MB", 64 * mib, 2000, 33.5);
    transfer("transfer.d2h_stage.64MB", 64 * mib, 3000, 22.4);
    transfer("transfer.h2d_stage.256MB", 256 * mib, 7000, 38.0);
    transfer("transfer.vram_d2d.4KB", 4096, 1, 1000);
    transfer("transfer.vram_d2d.64MB", 64 * mib, 100, 550.75);
    transfer("transfer.vram_d2d.128MB", 128 * mib, 0, 2000);
    transfer("transfer.vram_d2d.256MB", 256 * mib, 200, 800).device_index = 0;

    auto& fallback = add("gemm.fp16.fallback", "gemm", 100);
    fallback.dtype = "fp16";
    fallback.metrics.achieved_tflops = 19;
    constexpr double launch_us = 56.123456789;
    add("launch.single_submit", "launch", launch_us);
    const auto no_coop = make_device_profile(report, device);
    CHECK(no_coop.measured_fp16_tc_tflops == 0 && no_coop.measured_int8_tc_tflops == 0);

    for (const auto* dtype : {"fp16", "int8"}) {
        auto& e = add(std::string("gemm.") + dtype + ".512", "gemm", 100);
        e.dtype = dtype;
        e.metrics.achieved_tflops = e.dtype == "fp16" ? 12.5 : 25.0;
        e.metrics.extra_strings["compute_path"] = "tensor_core";
    }
    auto profile = make_device_profile(report, device);
    CHECK(profile.measured_hbm_bw_gbps == 550.75);
    CHECK(profile.measured_fp16_tc_tflops == 12.5 && profile.measured_int8_tc_tflops == 25.0);
    CHECK(profile.pcie_h2d_gbps == 33.5 && profile.pcie_d2h_gbps == 22.4);
    CHECK(std::abs(profile.pcie_latency_us - 4.123456789) < 1e-13);
    CHECK(profile.launch_floor_us == launch_us);
    CHECK(profile.host_ram_mb == report.host.ram_mb && profile.vram_total_mb == device.vram_total_mb);

    const auto bench_json = render_bench_report_v1_json(report);
    const auto bench_number = [&](const char* field) {
        const auto pos = bench_json.find(std::string("\"") + field + "\"");
        CHECK(pos != std::string::npos);
        return std::stod(bench_json.substr(bench_json.find(':', pos) + 1));
    };
    CHECK(bench_number("peak_bandwidth_gbps") == profile.measured_hbm_bw_gbps);
    CHECK(bench_number("peak_tflops_fp16") == profile.measured_fp16_tc_tflops);
    CHECK(bench_number("peak_tops_int8") == profile.measured_int8_tc_tflops);
    CHECK(bench_number("pcie_h2d_gbps") == profile.pcie_h2d_gbps);
    CHECK(bench_number("pcie_d2h_gbps") == profile.pcie_d2h_gbps);
    CHECK(bench_number("pcie_latency_us") == profile.pcie_latency_us);
    CHECK(bench_number("launch_floor_us") == profile.launch_floor_us);
    RunReport reloaded;
    std::string err;
    CHECK(load_bench_report_v1_json(bench_json, reloaded, err));
    CHECK(render_device_profile_v1_json(make_device_profile(reloaded, reloaded.devices.at(0))) ==
          render_device_profile_v1_json(profile));

    profile.cpu_q4_gemv_gbps = 24;
    profile.cpu_ddr_bw_gbps = 62;
    const TempFile file(".json");
    std::ofstream(file.path, std::ios::binary) << render_device_profile_v1_json(profile);
    DeviceProfile restored;
    CHECK(load_device_profile_file(file.path.string(), restored, err));
    CHECK(restored.backend == BackendKind::Vulkan && restored.device_index == 1 && restored.device_name == device.name);
    CHECK(render_device_profile_v1_json(restored) == render_device_profile_v1_json(profile));
}

void test_device_profile_roundtrip() {
    inferpeak::DeviceProfile p;
    p.generated_at = "2026-11-26T00:00:00Z";
    p.device_name = "GPU \"calibration\"";
    p.backend = inferpeak::BackendKind::Cuda;
    p.compute_capability = "sm_120";
    p.sm_count = 46;
    p.vram_total_mb = 12287.5;
    p.measured_hbm_bw_gbps = 513.21;
    p.measured_l2_bw_gbps = 2080.12;
    p.empirical_l1_kb = 64;
    p.empirical_l2_bytes = 24 * 1024 * 1024;
    p.reported_l2_bytes = 32 * 1024 * 1024;
    p.measured_fp16_tc_tflops = 123.45;
    p.measured_int8_tc_tflops = 234.56;
    p.measured_dp4a_gemv_gbps = 312.34;
    p.launch_floor_us = 9.1;
    p.graph_replay_us = 2.7;
    p.recommend_cuda_graph = true;
    p.mmq_crossover_m = 8;
    p.preferred_gemv_warps = 4;
    p.preferred_gemv_rows_per_warp = 2;
    p.preferred_mmq_tile_m = 64;
    p.preferred_mmq_tile_n = 128;
    p.calibrated = true;
    p.host_ram_mb = 32736.5;
    p.cpu_ddr_bw_gbps = 63.4;
    p.cpu_q4_gemv_gbps = 38.2;
    p.pcie_h2d_gbps = 24.5;
    p.pcie_d2h_gbps = 23.1;
    p.pcie_latency_us = 8.21;
    const TempFile file(".json");
    const auto json = inferpeak::render_device_profile_v1_json(p);
    std::ofstream(file.path, std::ios::binary) << json;
    inferpeak::DeviceProfile restored;
    std::string err;
    if (!inferpeak::load_device_profile_file(file.path.string(), restored, err)) throw std::runtime_error(err);
    if (inferpeak::render_device_profile_v1_json(restored) != json) {
        throw std::runtime_error("Device profile did not round-trip");
    }
    CHECK(restored.host_ram_mb == p.host_ram_mb);
    CHECK(restored.cpu_ddr_bw_gbps == p.cpu_ddr_bw_gbps);
    CHECK(restored.cpu_q4_gemv_gbps == p.cpu_q4_gemv_gbps);
    CHECK(restored.pcie_h2d_gbps == p.pcie_h2d_gbps);
    CHECK(restored.pcie_d2h_gbps == p.pcie_d2h_gbps);
    CHECK(restored.pcie_latency_us == p.pcie_latency_us);

    p.backend = inferpeak::BackendKind::Vulkan;
    p.preferred_vk_gemv_rows = 8;
    p.vk_supports_int_dot = true;
    const auto vk_json = inferpeak::render_device_profile_v1_json(p);
    std::ofstream(file.path, std::ios::binary) << vk_json;
    CHECK(inferpeak::load_device_profile_file(file.path.string(), restored, err));
    CHECK(inferpeak::render_device_profile_v1_json(restored) == vk_json);

    p.host_ram_mb = p.cpu_ddr_bw_gbps = p.cpu_q4_gemv_gbps = p.pcie_h2d_gbps = p.pcie_d2h_gbps = p.pcie_latency_us = 0;
    auto legacy = inferpeak::render_device_profile_v1_json(p);
    // Remove the optional Tier 2 fields altogether, as in existing v1 files.
    const auto first_new_field = legacy.find(",\n  \"preferred_mmq_tile_m\"");
    const auto last_new_field = legacy.find("\n", legacy.find("\"calibrated\""));
    CHECK(first_new_field != std::string::npos && last_new_field != std::string::npos);
    const auto trailing_comma = legacy[last_new_field - 1] == ',' ? 1 : 0;
    legacy.erase(first_new_field, last_new_field - first_new_field - trailing_comma);
    std::ofstream(file.path, std::ios::binary) << legacy;
    CHECK(inferpeak::load_device_profile_file(file.path.string(), restored, err));
    CHECK(restored.host_ram_mb == 0 && restored.cpu_q4_gemv_gbps == 0 && restored.pcie_h2d_gbps == 0);
    CHECK(restored.preferred_mmq_tile_m == 0 && restored.preferred_mmq_tile_n == 0 &&
          restored.preferred_vk_gemv_rows == 0 && !restored.vk_supports_int_dot && !restored.calibrated);
    CHECK(restored.mmq_crossover_m == p.mmq_crossover_m && restored.preferred_gemv_rows_per_warp == 2);
}

void test_calibration_selection() {
    using namespace inferpeak;
    RunReport report;
    DeviceInfo cuda;
    cuda.backend = BackendKind::Cuda;
    DeviceInfo vk;
    vk.backend = BackendKind::Vulkan;
    vk.index = 1;
    vk.vk_supports_int_dot = true;
    report.devices = {cuda, vk};
    const auto add = [&](const DeviceInfo& device, const char* probe, const char* suffix,
                         const char* dtype, int m, double us) -> BenchmarkEntry& {
        auto e = calibration_entry(device, probe, suffix, suffix, dtype, m);
        e.timing = compute_timing_stats({us}, "us");
        report.benchmarks.push_back(std::move(e));
        return report.benchmarks.back();
    };
    const auto layout = [&](const char* suffix, int warps, int rows, double us, double bw) -> BenchmarkEntry& {
        auto& e = add(cuda, "gemv_layout", suffix, "q4_0_dp4a", 1, us);
        e.shape["warps"] = warps;
        e.shape["rows_per_warp"] = rows;
        e.metrics.achieved_bandwidth_gbps = bw;
        return e;
    };
    layout("w8.r1", 8, 1, 3.1234567891, 602);
    layout("w4.r2", 4, 2, 3.1234567891, 603);
    layout("w2.r1", 2, 1, 3.1234567892, 900);
    layout("w4.r1", 4, 1, 2, 1000).device_index = 1;
    layout("w8.r2", 8, 2, 1, 1000).status = "fail";
    add(cuda, "gemv_layout_q8", "w2.r1", "q8_0_dp4a", 1, 0.5).metrics.achieved_bandwidth_gbps = 2000;
    add(cuda, "prefill_tile", "128x64", "q4_0_wmma", 128, 240).shape.insert({{"tile_m", 128}, {"tile_n", 64}});
    add(cuda, "prefill_tile", "64x128", "q4_0_wmma", 128, 160).shape.insert({{"tile_m", 64}, {"tile_n", 128}});
    add(vk, "gemv_layout", "rows4", "q4_0_int_dot", 1, 8).shape["rows_per_wg"] = 4;
    auto& vk_best = add(vk, "gemv_layout", "rows8", "q4_0_int_dot", 1, 6);
    vk_best.shape["rows_per_wg"] = 8;
    vk_best.metrics.achieved_bandwidth_gbps = 456.12345;
    for (const auto* device : {&cuda, &vk}) {
        add(*device, "crossover_gemm", "m2", "gemm", 2, 3);
        add(*device, "crossover_gemm", "m4", "gemm", 4, 5);
        add(*device, "crossover_gemv", "m4", "gemv", 4, 5);
        add(*device, "crossover_gemv", "m12", "gemv", 12, 8);
        add(*device, "crossover_gemm", "m12", "gemm", 12, 7);
        add(*device, "crossover_gemv", "m16", "gemv", 16, 10);
        add(*device, "crossover_gemm", "m16", "gemm", 16, 6);
    }
    const auto launch = [&](const char* id, double us) -> BenchmarkEntry& {
        auto& e = report.benchmarks.emplace_back();
        e.id = id;
        e.suite = "launch";
        e.backend = BackendKind::Cuda;
        e.timing = compute_timing_stats({us}, "us");
        return e;
    };
    launch("cuda0.launch.single", 87.123456789);
    launch("cuda0.launch.async_1000", 5.25);
    launch("cuda0.launch.cuda_graph_1000", 4.5);
    CHECK(!make_device_profile(report, cuda).recommend_cuda_graph);
    report.benchmarks.back().timing->median = 3.123456789;

    const auto p = make_device_profile(report, cuda);
    CHECK(p.calibrated && p.preferred_gemv_warps == 4 && p.preferred_gemv_rows_per_warp == 2);
    CHECK(p.measured_dp4a_gemv_gbps == 603 && p.preferred_mmq_tile_m == 64 && p.preferred_mmq_tile_n == 128);
    CHECK(p.mmq_crossover_m == 12 && p.launch_floor_us == 87.123456789 &&
          p.graph_replay_us == 3.123456789 && p.recommend_cuda_graph);
    const auto v = make_device_profile(report, vk);
    CHECK(v.calibrated && v.vk_supports_int_dot && v.preferred_vk_gemv_rows == 8);
    CHECK(v.measured_dp4a_gemv_gbps == 456.12345 && v.mmq_crossover_m == 0);
    report.devices.at(1).cooperative_matrix = true;
    CHECK(make_device_profile(report, report.devices.at(1)).mmq_crossover_m == 12);

    std::reverse(report.benchmarks.begin(), report.benchmarks.end());
    RunReport restored;
    std::string err;
    CHECK(load_bench_report_v1_json(render_bench_report_v1_json(report), restored, err));
    CHECK(render_device_profile_v1_json(make_device_profile(restored, restored.devices.at(0))) ==
          render_device_profile_v1_json(p));
    CHECK(render_device_profile_v1_json(make_device_profile(restored, restored.devices.at(1))) ==
          render_device_profile_v1_json(make_device_profile(report, report.devices.at(1))));
}

struct GgufFixture {
    std::ostringstream data;
    void number(uint64_t value, int bytes) {
        for (int i = 0; i < bytes; ++i) data.put(static_cast<char>((value >> (8 * i)) & 0xff));
    }
    void string(std::string_view value) {
        number(value.size(), 8);
        data << value;
    }
    void parameter(const char* name, uint32_t value) {
        string(std::string("test.") + name);
        number(4, 4); // UINT32
        number(value, 4);
    }
    void tensor(std::string_view name, std::initializer_list<uint64_t> dims, uint32_t type, uint64_t offset) {
        string(name);
        number(dims.size(), 4);
        for (auto dim : dims) number(dim, 8);
        number(type, 4);
        number(offset, 8);
    }
    GgufFixture(uint64_t tensors, uint64_t metadata, std::string_view architecture = "test") {
        data << "GGUF";
        number(2, 4);
        number(tensors, 8);
        number(metadata, 8);
        string("general.architecture");
        number(8, 4); // STRING
        string(architecture);
    }
    inferpeak::GgufMeta load(size_t tensor_bytes) const {
        const auto header = data.str();
        const auto padded = (header.size() + 31) / 32 * 32;
        const TempFile file(".gguf");
        std::ofstream(file.path, std::ios::binary) << header << std::string(padded - header.size() + tensor_bytes, '\0');
        return inferpeak::load_gguf_meta(file.path.string());
    }
};

void test_gguf_estimate() {
    GgufFixture fixture(2, 13);
    fixture.string("tokenizer.ggml.tokens");
    fixture.number(9, 4); // ARRAY
    fixture.number(8, 4); // STRING
    fixture.number(2, 8);
    fixture.string("first");
    fixture.string("second");
    fixture.parameter("block_count", 2);
    fixture.parameter("embedding_length", 32);
    fixture.parameter("attention.head_count", 4);
    fixture.parameter("attention.head_count_kv", 2);
    fixture.parameter("attention.key_length", 8);
    fixture.parameter("attention.value_length", 4);
    fixture.parameter("ssm.inner_size", 32);
    fixture.parameter("ssm.state_size", 4);
    fixture.parameter("ssm.group_count", 2);
    fixture.parameter("ssm.conv_kernel", 3);
    fixture.parameter("full_attention_interval", 2);
    fixture.tensor("blk.1.attn_q.weight", {32, 8}, 2, 0); // Q4_0
    fixture.tensor("token_embd.weight", {32, 4}, 1, 160); // F16

    auto model = fixture.load(416);
    if (model.architecture != "test" || model.tensors.size() != 2 || model.weight_bytes != 400 ||
        model.bytes_by_type.at("Q4_0") != 144 || model.bytes_by_type.at("F16") != 256 ||
        model.tensors[0].dimensions != std::vector<uint64_t>{32, 8}) {
        throw std::runtime_error("Unexpected GGUF tensor metadata");
    }

    inferpeak::DeviceProfile profile;
    profile.backend = inferpeak::BackendKind::Cuda;
    profile.vram_total_mb = 1.0;
    profile.measured_hbm_bw_gbps = 1.0;
    profile.measured_fp16_tc_tflops = 0.01;
    auto e = inferpeak::estimate_model(model, 16, profile);
    if (e.kv_cache_bytes != 768 || e.kv_reserved_bytes != 6144 || e.ssm_cache_bytes != 896 ||
        e.session_overhead_bytes != 476 || e.total_bytes != 7916 || !e.fits_vram ||
        std::abs(e.decode_tok_per_s - 1e9 / 2064) >= 1e-6) {
        throw std::runtime_error("Unexpected GGUF residency or decode ceiling");
    }
    if (std::abs(e.prefill_pp128_tok_per_s.value_or(0.0) - 1e10 / 6960) >= 1e-6 ||
        std::abs(e.prefill_pp512_tok_per_s.value_or(0.0) - 1e10 / 25392) >= 1e-6) {
        throw std::runtime_error("Unexpected compute-bound prefill ceiling");
    }
    profile.measured_hbm_bw_gbps = 10.0;
    e = inferpeak::estimate_model(model, 16, profile);
    CHECK(std::abs(e.prefill_context_tok_per_s.value_or(0.0) - 1e10 / 1584) < 1e-6);
    profile.measured_int8_tc_tflops = 0.04;
    e = inferpeak::estimate_model(model, 16, profile);
    CHECK(std::abs(e.prefill_context_tok_per_s.value_or(0.0) - 1e10 / (1072 + 512.0 / 4)) < 1e-6);
    profile.measured_hbm_bw_gbps = 1.0;
    profile.measured_int8_tc_tflops = 0.0;

    profile.measured_fp16_tc_tflops = 10.0;
    profile.vram_total_mb = 0.001;
    e = inferpeak::estimate_model(model, 16, profile);
    const double bytes_per_token = (400.0 + 2 * 896) / 128 + 48;
    if (e.fits_vram || std::abs(e.prefill_pp128_tok_per_s.value_or(0.0) - 1e9 / bytes_per_token) >= 1e-6) {
        throw std::runtime_error("Unexpected VRAM fit or bandwidth-bound prefill ceiling");
    }
    CHECK(e.placement == "oom" && e.decode_tok_per_s == 0.0);

    profile.vram_total_mb = 1024;
    model.parameters["test.attention.key_length"] = {64};
    model.parameters["test.attention.value_length"] = {64};
    constexpr uint64_t context = 256 * 1024;
    const auto f16 = inferpeak::estimate_model(model, context, profile);
    const auto q8 = inferpeak::estimate_model(model, context, profile, inferpeak::KvType::Q8_0);
    CHECK(f16.kv_cache_bytes == context * 512);
    CHECK(q8.kv_cache_bytes == context * 272);
    CHECK(q8.kv_cache_bytes * 32 == f16.kv_cache_bytes * 17);
    CHECK(f16.total_bytes - q8.total_bytes == f16.kv_cache_bytes - q8.kv_cache_bytes);
    model.parameters["test.attention.key_length"] = {33};
    model.parameters["test.attention.value_length"] = {32};
    CHECK(inferpeak::estimate_model(model, 1, profile, inferpeak::KvType::Q8_0).kv_cache_bytes == 2 * 3 * 34);
}

void test_sparse_moe_estimate() {
    using namespace inferpeak;
    constexpr uint64_t experts = 128, top_k = 8, matrix_bytes = 18 * 16, matrix_flops = 2 * 32 * 16;
    constexpr uint64_t routed_bytes = 2 * matrix_bytes * experts;
    constexpr uint64_t full_bytes = matrix_bytes + routed_bytes;
    constexpr uint64_t active_bytes = matrix_bytes * (1 + 2 * top_k);
    GgufFixture fixture(2 + experts, 5);
    fixture.parameter("expert_count", experts);
    fixture.parameter("expert_used_count", top_k);
    fixture.parameter("expert_feed_forward_length", 16);
    fixture.parameter("expert_shared_feed_forward_length", 16);
    fixture.tensor("blk.0.ffn_up_exps.weight", {32, 16, experts}, 2, 0);
    fixture.tensor("blk.0.ffn_gate_shexp.weight", {32, 16}, 2, matrix_bytes * experts);
    for (uint64_t expert = 0; expert < experts; ++expert) {
        fixture.tensor("blk.0.ffn_down." + std::to_string(expert) + ".weight", {32, 16}, 2,
                       matrix_bytes * (experts + 1 + expert));
    }
    auto model = fixture.load(full_bytes);
    CHECK(model.parameters.at("test.expert_feed_forward_length").front() == 16);
    CHECK(model.parameters.at("test.expert_shared_feed_forward_length").front() == 16);

    constexpr double mib = 1024 * 1024;
    DeviceProfile profile;
    profile.backend = BackendKind::Cuda;
    profile.vram_total_mb = full_bytes / mib;
    profile.measured_hbm_bw_gbps = 100;
    const auto sparse = estimate_model(model, 128, profile);
    CHECK(sparse.placement == "gpu_resident");
    CHECK(sparse.total_bytes == full_bytes && sparse.active_weight_bytes == active_bytes);
    CHECK(sparse.active_linear_flops_per_token == matrix_flops * (1 + 2 * top_k));
    model.parameters["test.expert_used_count"] = {experts};
    const auto dense = estimate_model(model, 128, profile);
    CHECK(dense.active_weight_bytes == full_bytes);
    CHECK(std::abs(sparse.decode_tok_per_s / dense.decode_tok_per_s - double(full_bytes) / active_bytes) < 1e-9);
    model.parameters["test.expert_used_count"] = {top_k};

    profile.vram_total_mb = (matrix_bytes + routed_bytes / 2) / mib;
    profile.host_ram_mb = routed_bytes / 2 / mib;
    profile.cpu_q4_gemv_gbps = 20;
    profile.pcie_h2d_gbps = 10;
    const auto cpu = estimate_model(model, 128, profile);
    const double cold_bytes = matrix_bytes * top_k;
    const double hot_seconds = (active_bytes - cold_bytes) / 100e9;
    CHECK(cpu.placement == "hybrid_offload" && !cpu.fits_vram);
    CHECK(cpu.recommended_cold_expert_path == "cpu_in_place");
    CHECK(cpu.hybrid_decode_tok_per_s == cpu.decode_tok_per_s);
    CHECK(std::abs(cpu.decode_tok_per_s * (hot_seconds + cold_bytes / 20e9) - 1.0) < 1e-9);
    profile.pcie_h2d_gbps = 40;
    const auto pcie = estimate_model(model, 128, profile);
    CHECK(pcie.recommended_cold_expert_path == "pcie_stream");
    CHECK(std::abs(pcie.decode_tok_per_s * (hot_seconds + cold_bytes / 40e9) - 1.0) < 1e-9);
    const auto json = render_model_estimate_json(model, profile, pcie);
    CHECK(json.find("\"placement\": \"hybrid_offload\"") != std::string::npos);
    CHECK(json.find("\"recommended_cold_expert_path\": \"pcie_stream\"") != std::string::npos);

    profile.vram_total_mb = (matrix_bytes - 1) / mib;
    profile.host_ram_mb = 100;
    const auto overflow = estimate_model(model, 128, profile);
    CHECK(overflow.mandatory_resident_bytes == matrix_bytes && overflow.placement == "oom");
}

void test_low_bit_and_trunk_estimates() {
    using namespace inferpeak;
    GgufFixture fixture(2, 1, "qwen35moe");
    fixture.tensor("blk.0.ffn_up.weight", {128, 2}, 142, 0);
    fixture.tensor("blk.2.nextn.eh_proj.weight", {128, 2}, 143, 96);
    auto model = fixture.load(152);
    CHECK(model.bytes_by_type.at("PQ2_0") == 68 && model.bytes_by_type.at("PTQ1_0") == 56);
    model.parameters = {{"qwen35moe.block_count", {3}}, {"qwen35moe.nextn_predict_layers", {1}},
        {"qwen35moe.embedding_length", {128}}, {"qwen35moe.attention.head_count", {2}},
        {"qwen35moe.attention.head_count_kv", {1}}};
    DeviceProfile profile;
    profile.backend = BackendKind::Cuda;
    profile.vram_total_mb = 1;
    profile.measured_hbm_bw_gbps = 100;
    auto estimate = estimate_model(model, 128, profile);
    CHECK(estimate.trunk_layers == 2 && estimate.kv_owner_layers == 2);
    CHECK(estimate.trunk_weight_bytes == 68 && estimate.active_linear_flops_per_token == 512);
    CHECK(estimate.kv_cache_bytes == 2 * 128 * 256);

    model.architecture = "gemma4";
    model.parameters = {{"gemma4.block_count", {4}}, {"gemma4.num_kv_shared_layers", {2}},
        {"gemma4.embedding_length", {128}}, {"gemma4.attention.head_count", {2}},
        {"gemma4.attention.head_count_kv", {2, 1, 0, 0}}, {"gemma4.attention.key_length", {64}},
        {"gemma4.attention.sliding_window_pattern", {0, 1, 0, 1}},
        {"gemma4.head_dim_swa", {32}}, {"gemma4.attention.value_length_swa", {16}}};
    estimate = estimate_model(model, 128, profile);
    CHECK(estimate.trunk_layers == 4 && estimate.kv_owner_layers == 2);
    CHECK(estimate.kv_cache_bytes == 128 * (512 + 96));
    CHECK(estimate.mandatory_resident_bytes == model.weight_bytes + estimate.kv_reserved_bytes + estimate.session_overhead_bytes);
}

void test_cpu_dot_dispatch() {
    using namespace inferpeak;
    const cpu::Q4Block weights[] = {{0x3c00, {0x10, 0x4a}}, {0x3800, {0xcf, 0x82}}};
    int8_t input[64];
    for (int i = 0; i < 64; ++i) input[i] = static_cast<int8_t>(i * 4 - 128);
    const auto scalar = cpu::q4_dot_scalar(weights, input, 2);
    CHECK(!cpu::can_use_avx2(HostInfo{}));
    CHECK(scalar != 0);
#ifdef INFERPEAK_HAVE_AVX2
    if (cpu::can_use_avx2(probe_host_info())) CHECK(cpu::q4_dot_avx2(weights, input, 2) == scalar);
#endif
}

} // namespace

int main() try {
    test_timing_stats_and_bootstrap();
    test_report_requires_valid_measurements();
    test_transfer_regression();
    test_bottleneck_classification();
    test_device_profile_peaks();
    test_vulkan_profile_reduction();
    test_report_and_html_export();
    test_json_roundtrip_and_diff();
    test_device_profile_roundtrip();
    test_calibration_selection();
    test_gguf_estimate();
    test_sparse_moe_estimate();
    test_low_bit_and_trunk_estimates();
    test_cpu_dot_dispatch();
    std::cout << "inferpeak_tests: all unit tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
