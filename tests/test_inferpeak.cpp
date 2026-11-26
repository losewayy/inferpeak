#include "inferpeak/backend.hpp"
#include "inferpeak/diff.hpp"
#include "inferpeak/gguf_meta.hpp"
#include "inferpeak/report.hpp"
#include "inferpeak/stats.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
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
    gemm.metrics.achieved_tflops = 55.7123456789;
    report.benchmarks.push_back(gemm);
    gemm.dtype = "int8";
    gemm.metrics.achieved_tflops = 157.4123456789;
    report.benchmarks.push_back(gemm);

    const auto profile = make_device_profile(report, device);
    RunReport exported;
    std::string err;
    CHECK(load_bench_report_v1_json(render_bench_report_v1_json(report), exported, err));
    CHECK(profile.measured_hbm_bw_gbps == roof.measured_peak_bw_gbps &&
          profile.measured_hbm_bw_gbps == exported.devices.at(0).peak_bandwidth_gbps &&
          profile.measured_fp16_tc_tflops == *report.benchmarks.at(0).metrics.achieved_tflops &&
          profile.measured_fp16_tc_tflops == exported.devices.at(0).peak_tflops_fp16 &&
          profile.measured_int8_tc_tflops == exported.benchmarks.at(1).metrics.achieved_tflops);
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
    const TempFile file(".json");
    const auto json = inferpeak::render_device_profile_v1_json(p);
    std::ofstream(file.path, std::ios::binary) << json;
    inferpeak::DeviceProfile restored;
    std::string err;
    if (!inferpeak::load_device_profile_file(file.path.string(), restored, err)) throw std::runtime_error(err);
    if (inferpeak::render_device_profile_v1_json(restored) != json) {
        throw std::runtime_error("Device profile did not round-trip");
    }
}

void test_gguf_estimate() {
    std::ostringstream data;
    auto number = [&](uint64_t value, int bytes) {
        for (int i = 0; i < bytes; ++i) data.put(static_cast<char>((value >> (8 * i)) & 0xff));
    };
    auto string = [&](std::string_view value) {
        number(value.size(), 8);
        data << value;
    };
    auto parameter = [&](const char* name, uint32_t value) {
        string(std::string("test.") + name);
        number(4, 4); // UINT32
        number(value, 4);
    };
    auto tensor = [&](const char* name, uint64_t rows, uint32_t type, uint64_t offset) {
        string(name);
        number(2, 4);
        number(32, 8);
        number(rows, 8);
        number(type, 4);
        number(offset, 8);
    };
    data << "GGUF";
    number(2, 4);
    number(2, 8);
    number(13, 8);
    string("general.architecture");
    number(8, 4); // STRING
    string("test");
    string("tokenizer.ggml.tokens");
    number(9, 4); // ARRAY
    number(8, 4); // STRING
    number(2, 8);
    string("first");
    string("second");
    parameter("block_count", 2);
    parameter("embedding_length", 32);
    parameter("attention.head_count", 4);
    parameter("attention.head_count_kv", 2);
    parameter("attention.key_length", 8);
    parameter("attention.value_length", 4);
    parameter("ssm.inner_size", 32);
    parameter("ssm.state_size", 4);
    parameter("ssm.group_count", 2);
    parameter("ssm.conv_kernel", 3);
    parameter("full_attention_interval", 2);
    tensor("blk.1.attn_q.weight", 8, 2, 0); // Q4_0
    tensor("token_embd.weight", 4, 1, 160); // F16

    const auto header = data.str();
    const auto padded = (header.size() + 31) / 32 * 32;
    const TempFile file(".gguf");
    std::ofstream(file.path, std::ios::binary) << header << std::string(padded - header.size() + 416, '\0');
    const auto model = inferpeak::load_gguf_meta(file.path.string());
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
    if (e.kv_cache_bytes != 768 || e.ssm_cache_bytes != 896 || e.total_bytes != 2064 || !e.fits_vram ||
        std::abs(e.decode_tok_per_s - 1e9 / 2064) >= 1e-6) {
        throw std::runtime_error("Unexpected GGUF residency or decode ceiling");
    }
    if (std::abs(e.prefill_pp128_tok_per_s.value_or(0.0) - 1e10 / 6960) >= 1e-6 ||
        std::abs(e.prefill_pp512_tok_per_s.value_or(0.0) - 1e10 / 25392) >= 1e-6) {
        throw std::runtime_error("Unexpected compute-bound prefill ceiling");
    }

    profile.measured_fp16_tc_tflops = 10.0;
    profile.vram_total_mb = 0.001;
    e = inferpeak::estimate_model(model, 16, profile);
    const double bytes_per_token = (400.0 + 2 * 896) / 128 + 48;
    if (e.fits_vram || std::abs(e.prefill_pp128_tok_per_s.value_or(0.0) - 1e9 / bytes_per_token) >= 1e-6) {
        throw std::runtime_error("Unexpected VRAM fit or bandwidth-bound prefill ceiling");
    }
}

} // namespace

int main() try {
    test_timing_stats_and_bootstrap();
    test_transfer_regression();
    test_bottleneck_classification();
    test_device_profile_peaks();
    test_report_and_html_export();
    test_json_roundtrip_and_diff();
    test_device_profile_roundtrip();
    test_gguf_estimate();
    std::cout << "inferpeak_tests: all unit tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
