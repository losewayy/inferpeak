#include "inferpeak/backend.hpp"
#include "inferpeak/diff.hpp"
#include "inferpeak/gguf_meta.hpp"
#include "inferpeak/report.hpp"
#include "inferpeak/stats.hpp"
#include "cpu/cpu_simd.hpp"
#include "calibration.hpp"
#include "storage_probe.hpp"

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

constexpr std::string_view html_fixture_name = R"(Fixture <mark data-audit="text">& raw</mark> </script><!--<script>)";

std::string make_html_fixture() {
    using namespace inferpeak;
    auto report = make_sample_report(20.0, 40.0, BottleneckKind::BandwidthBound, false);
    report.devices.front().name = html_fixture_name;
    report.benchmarks.front().name = html_fixture_name;
    report.benchmarks.front().timing = compute_timing_stats({0.021}, "ms");
    report.benchmarks.front().metrics.arithmetic_intensity_flops_per_byte = 32768.0;
    report.benchmarks.front().metrics.achieved_tflops = 650.0;

    auto& cache = report.benchmarks.emplace_back();
    cache.suite = "cache";
    cache.id = "cpu0.cache.read.2GB";
    cache.name = "2 GiB cache point";
    cache.shape["working_set_bytes"] = 2LL * 1024 * 1024 * 1024;
    cache.timing = compute_timing_stats({15.0}, "us");
    cache.metrics.achieved_bandwidth_gbps = 10000.0;
    auto& empty_device = report.devices.emplace_back();
    empty_device.backend = BackendKind::Vulkan;
    empty_device.name = "Missing measurements";
    empty_device.l2_size_heuristic = true;
    auto& compute_only = report.devices.emplace_back();
    compute_only.backend = BackendKind::Vulkan;
    compute_only.index = 1;
    compute_only.name = "Compute-only calibration";
    auto& fp16 = report.benchmarks.emplace_back();
    fp16.id = "vk1.gemm.fp16";
    fp16.suite = "gemm";
    fp16.name = "FP16 compute ceiling";
    fp16.backend = BackendKind::Vulkan;
    fp16.device_index = 1;
    fp16.dtype = "fp16";
    fp16.timing = compute_timing_stats({10.0}, "us");
    fp16.metrics.achieved_tflops = 900.0;
    fp16.metrics.extra_strings["compute_path"] = "tensor_core";
    resolve_calibration(report);

    DiffReport diff;
    diff.rows.emplace_back().name = html_fixture_name;
    return render_html_report(report, &diff);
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
    CHECK(html.find("GEMM FP32 \\u003c/script> test") != std::string::npos);
    CHECK(html.find("</script>") == html.rfind("</script>"));

    const auto fixture = make_html_fixture();
    CHECK(fixture.find(html_fixture_name) == std::string::npos);
    CHECK(fixture.find(R"(Fixture \u003cmark data-audit=\"text\">& raw\u003c/mark> \u003c/script>\u003c!--\u003cscript>)") !=
          std::string::npos);
    CHECK(fixture.find("innerHTML") == std::string::npos);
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

void test_strict_json_and_diff_units() {
    using namespace inferpeak;
    const auto parse = [](std::string_view row, RunReport& report, std::string& err) {
        return load_bench_report_v1_json(R"({"schema_version":"bench_report.v1","benchmarks":[)" +
                                        std::string(row) + "]}", report, err);
    };
    RunReport base, target;
    std::string error;
    CHECK(parse(R"({"id":"same","shape":{"signed":-9223372036854775808},"timing":{"unit":"ms","median":0.002}})", base, error));
    CHECK(parse(R"({"id":"same","shape":{"signed":-9223372036854775808},"timing":{"unit":"ns","median":1000}})", target, error));
    auto diff = compute_report_diff(base, target);
    CHECK(diff.rows.front().base_median_us == 2 && diff.rows.front().target_median_us == 1);
    CHECK(diff.rows.front().speedup == 2 && diff.geomean_speedup == 2);
    CHECK(base.benchmarks.front().shape.at("signed") == INT64_MIN);
    CHECK(render_markdown_report(base).find(" | 2.00 | ") != std::string::npos);

    CHECK(!parse(R"({"shape":{"feature":1.5}})", target, error) && error.find("shape.feature") != std::string::npos);
    CHECK(!parse(R"({"shape":{"feature":9223372036854775808}})", target, error) && error.find("shape.feature") != std::string::npos);
    CHECK(!parse(R"({"shape":{"feature":false}})", target, error) && error.find("shape.feature") != std::string::npos);
    CHECK(!parse(R"({"shape":[1,"two"]})", target, error) && error.find("shape[]") != std::string::npos);
    CHECK(!parse(R"({"timing":{"median":"fast"}})", target, error) && error.find("median") != std::string::npos);
    CHECK(!parse(R"({"id":"first","id":"second"})", target, error) && error.find("duplicate JSON key id") != std::string::npos);
    CHECK(!parse(R"({"timing":{"median":1e500}})", target, error) && error.find("out-of-range JSON number") != std::string::npos);
    CHECK(compute_report_diff(base, target).geomean_speedup == 2); // A failed read leaves the previous report usable.

    CHECK(parse(R"({"id":"same","shape":[2,3],"timing":{"unit":"us","median":1e300}})", base, error));
    CHECK(parse(R"({"id":"same","shape":[2,3],"timing":{"unit":"us","median":1e-300}})", target, error));
    diff = compute_report_diff(base, target);
    CHECK(diff.unavailable_count == 1 && !diff.rows.front().delta_pct && !diff.geomean_speedup);
    CHECK(compute_report_diff(target, base).unavailable_count == 1);
    target.benchmarks.front().timing->unit = "ms";
    target.benchmarks.front().timing->median = 1e308;
    CHECK(compute_report_diff(base, target).unavailable_count == 1);
    target.benchmarks.front().timing->unit = "ticks";
    CHECK(compute_report_diff(base, target).unavailable_count == 1);
    target.benchmarks.front().backend = BackendKind::Vulkan;
    diff = compute_report_diff(base, target);
    CHECK(diff.added_count == 1 && diff.removed_count == 1);

    target.benchmarks.front().backend = BackendKind::Cpu;
    target.benchmarks.front().timing->unit = "us";
    target.benchmarks.front().timing->median = 5e299;
    auto extra_base = base.benchmarks.front(), extra_target = target.benchmarks.front();
    extra_base.id = extra_target.id = "extreme";
    extra_target.timing->median = 1e-300;
    base.benchmarks.push_back(extra_base);
    target.benchmarks.push_back(extra_target);
    diff = compute_report_diff(base, target);
    CHECK(diff.improved_count == 1 && diff.unavailable_count == 1 && diff.geomean_speedup == 2);
}

void test_partial_probes_and_context_metrics() {
    using namespace inferpeak;
    constexpr uint64_t mib = 1024 * 1024;
    const std::vector<uint64_t> cache{64 * mib, 128 * mib, 256 * mib, 512 * mib};
    std::vector<uint64_t> tried;
    const auto capacity = allocate_probe_ladder(cache, [&](uint64_t bytes) {
        tried.push_back(bytes);
        return bytes > 128 * mib ? ProbeAllocation::MemoryLimit : ProbeAllocation::Ready;
    });
    CHECK(capacity.bytes == 128 * mib && capacity.memory_limited && tried.size() == 3);
    const auto hard_failure = allocate_probe_ladder(cache, [](uint64_t) { return ProbeAllocation::Failed; });
    CHECK(hard_failure.bytes == 0 && !hard_failure.memory_limited);

    RunReport report;
    auto& device = report.devices.emplace_back();
    device.backend = BackendKind::Cuda;
    const auto append = [&](std::string id, std::string suite, uint64_t bytes) -> BenchmarkEntry& {
        auto& e = report.benchmarks.emplace_back();
        e.id = std::move(id);
        e.backend = BackendKind::Cuda;
        e.suite = std::move(suite);
        e.shape[e.suite == "cache" ? "working_set_bytes" : "bytes"] = bytes;
        return e;
    };
    auto& cold = append("cuda0.cache.read.128MB", "cache", capacity.bytes);
    cold.timing = compute_timing_stats({5}, "us");
    cold.metrics.achieved_bandwidth_gbps = 500;
    mark_probe_unavailable(append("cuda0.cache.read.512MB", "cache", 512 * mib), capacity.memory_limited,
                           "Cache working set allocation failed");
    auto& pinned = append("cuda0.transfer.pinned_h2d.16MB", "transfer", 16 * mib);
    pinned.timing = compute_timing_stats({5}, "us");
    pinned.metrics.achieved_bandwidth_gbps = 25;
    mark_probe_unavailable(append("cuda0.transfer.pinned_h2d.64MB", "transfer", 64 * mib), true,
                           "Pinned host allocation failed");
    mark_probe_unavailable(append("cuda0.transfer.vram_d2d.profile.128MB", "transfer", 128 * mib), true,
                           "Dedicated device copy allocation failed");
    RunOptions options;
    CHECK(benchmark_run_succeeded(report) && select_profile_device(report, options) == &device);
    resolve_calibration(report);
    CHECK(report.device_profiles.front().measured_hbm_bw_gbps == 500);
    CHECK(report.device_profiles.front().pcie_h2d_gbps == 25);
    CHECK(report.device_profiles.front().measured_vram_copy_bw_gbps == 0);
    CHECK(render_bench_report_v1_json(report).find(R"("overall_status": "partial")") != std::string::npos);
    mark_probe_unavailable(report.benchmarks.back(), false, "Execution failed");
    CHECK(!benchmark_run_succeeded(report));

    BenchmarkEntry gqa, gdn;
    gqa.id = "gqa";
    gqa.timing = compute_timing_stats({4.0}, "us");
    gdn.timing = compute_timing_stats({0.0}, "us");
    record_context_metrics(gqa, 4000, 8000, gdn, 2000, 2000);
    CHECK(gqa.metrics.achieved_bandwidth_gbps == 1);
    CHECK(!gdn.metrics.achieved_bandwidth_gbps && !gdn.metrics.speedup_vs_baseline);
    gdn.timing = compute_timing_stats({2.0}, "us");
    record_context_metrics(gqa, 4000, 8000, gdn, 2000, 2000);
    CHECK(gdn.metrics.achieved_bandwidth_gbps == 1 && gdn.metrics.speedup_vs_baseline == 2);
    CHECK(gdn.metrics.baseline_id == gqa.id);
}

void test_hardware_integer_decoding() {
    using namespace inferpeak;
    const auto load = [](const char* number, RunReport& report) {
        std::string error;
        return load_bench_report_v1_json(
            std::string(R"({"schema_version":"bench_report.v1","hardware":{"devices":[{"l2_cache_bytes":)") +
                number + "}]}}", report, error);
    };
    RunReport report;
    CHECK(load("9007199254740993", report));
    CHECK(report.devices.front().l2_cache_bytes == 9007199254740993ULL);
    CHECK(load("18446744073709551615", report));
    CHECK(report.devices.front().l2_cache_bytes == UINT64_MAX);
    for (const auto* invalid : {"-1", "1.5", "18446744073709551616", "1e300", "\"1024\""}) {
        CHECK(!load(invalid, report));
    }
}

void test_markdown_literal_cells() {
    using namespace inferpeak;
    const std::string name = "A|B\\C\r\n*D*\r[E]\n<F>";
    const std::string escaped = "A&#124;B&#92;C \\*D\\* \\[E\\] &lt;F&gt;";
    auto report = make_sample_report(100.0, 200.0, BottleneckKind::ComputeBound, false);
    report.devices.front().name = name;
    report.benchmarks.front().name = name;
    const auto markdown = render_markdown_report(report);
    CHECK(markdown.find("| " + escaped + " |") != std::string::npos);
    CHECK(markdown.find(name) == std::string::npos);
    DiffReport diff;
    diff.rows.emplace_back().name = name;
    CHECK(render_diff_markdown(diff).find("| " + escaped + " |") != std::string::npos);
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
    device.device_uuid = "cuda-fixture-id";
    device.name = "CUDA fixture";
    constexpr double measured_bw = 513.2123456789;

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
    BenchmarkEntry stream;
    stream.id = "cuda0.cache.read.128MB";
    stream.backend = device.backend;
    stream.suite = "cache";
    stream.shape["working_set_bytes"] = 128 * 1024 * 1024;
    stream.timing = compute_timing_stats({1.0}, "us");
    stream.metrics.achieved_bandwidth_gbps = measured_bw;
    report.benchmarks.push_back(stream);
    gemm.id = "cuda0.gemm.profile.fp16";
    gemm.dtype = "fp16";
    gemm.metrics.achieved_tflops = 42.0;
    report.benchmarks.push_back(gemm);
    gemm.id = "cuda0.gemm.fp32";
    gemm.dtype = "fp32";
    gemm.metrics.extra_strings.clear();
    gemm.metrics.achieved_tflops = 7.5;
    report.benchmarks.push_back(gemm);
    gemm.dtype = "bf16";
    gemm.metrics.extra_strings["compute_path"] = "tensor_core";
    gemm.metrics.achieved_tflops = 60.0;
    report.benchmarks.push_back(gemm);
    gemm.dtype = "fp8";
    gemm.metrics.achieved_tflops = 80.0;
    report.benchmarks.push_back(gemm);
    gemm.dtype = "fp4";
    gemm.metrics.achieved_tflops = 160.0;
    report.benchmarks.push_back(gemm);
    gemm.metrics.extra_strings.clear();
    gemm.metrics.achieved_tflops = 999.0;
    report.benchmarks.push_back(gemm);

    const auto profile = make_device_profile(report, device);
    auto& cpu = report.devices.emplace_back();
    cpu.index = 0;
    cpu.name = "CPU fixture";
    gemm.backend = BackendKind::Cpu;
    gemm.dtype = "fp32";
    gemm.metrics.achieved_tflops = 0.75;
    report.benchmarks.push_back(gemm);
    BenchmarkEntry dp4a = gemm;
    dp4a.id = "cuda0.llm.q4_0_dp4a";
    dp4a.backend = BackendKind::Cuda;
    dp4a.suite = "llm";
    dp4a.dtype = "q4_0_dp4a";
    dp4a.metrics.achieved_tflops = 11.125;
    dp4a.metrics.extra_strings["compute_path"] = "dp4a";
    report.benchmarks.push_back(dp4a);
    auto clock = stream;
    clock.id = "cuda0.cache.read.24MB";
    clock.shape["working_set_bytes"] = 24 * 1024 * 1024;
    clock.metrics.achieved_bandwidth_gbps = 2000;
    report.benchmarks.push_back(clock);
    resolve_calibration(report);
    const auto bench_json = render_bench_report_v1_json(report);
    const auto cuda_ceiling = bench_json.find(R"("backend": "cuda", "device_index": 0, "uuid": "cuda-fixture-id", "device_name": "CUDA fixture")");
    const auto cpu_ceiling = bench_json.find(R"("backend": "cpu", "device_index": 0, "uuid": "", "device_name": "CPU fixture")");
    const auto legacy = bench_json.find(R"("roofline":)");
    CHECK(cuda_ceiling < cpu_ceiling && cpu_ceiling < legacy);
    const auto cuda_fields = bench_json.substr(cuda_ceiling, cpu_ceiling - cuda_ceiling);
    const auto cpu_fields = bench_json.substr(cpu_ceiling, legacy - cpu_ceiling);
    CHECK(cuda_fields.find(R"("fp16_tflops": 42)") != std::string::npos);
    CHECK(cuda_fields.find(R"("fp32_tflops": 7.5)") != std::string::npos);
    CHECK(cuda_fields.find(R"("bf16_tflops": 60)") != std::string::npos);
    CHECK(cuda_fields.find(R"("fp8_tflops": 80)") != std::string::npos);
    CHECK(cuda_fields.find(R"("fp4_tflops": 160)") != std::string::npos);
    CHECK(cpu_fields.find(R"("fp4_tflops": null)") != std::string::npos);
    CHECK(cuda_fields.find(R"("dp4a_tops": 11.125)") != std::string::npos);
    CHECK(cuda_fields.find(R"("l2_size_empirical": true)") != std::string::npos);
    CHECK(cuda_fields.find(R"("l2_size_source": "empirical")") != std::string::npos);
    CHECK(cuda_fields.find(R"("memory_model": "L2 + HBM")") != std::string::npos);
    CHECK(cpu_fields.find(R"("dp4a_tops": null)") != std::string::npos);
    CHECK(report.device_profiles.front().measured_dp4a_tops == 11.125);
    CHECK(report.device_profiles.front().measured_dp4a_gemv_gbps == 0);
    CHECK(report.device_profiles.front().empirical_l2_bytes == 24 * 1024 * 1024);
    CHECK(report.device_profiles.front().measured_l2_bw_gbps == 2000);
    const auto profiled = render_device_profile_v1_json(report.device_profiles.front());
    CHECK(profiled.find(R"("measured_dp4a_tops": 11.125)") != std::string::npos);
    CHECK(profiled.find(R"("measured_dp4a_gemv_gbps": 0)") != std::string::npos);
    CHECK(render_html_report(report).find(R"("dp4a_tops": 11.125)") != std::string::npos);
    CHECK(cpu_fields.find(R"("fp32_tflops": 0.75)") != std::string::npos);
    CHECK(bench_json.find(R"("roofline": {"backend": "cuda", "device_index": 0, "uuid": "cuda-fixture-id")") == legacy);
    RunReport exported;
    std::string err;
    CHECK(load_bench_report_v1_json(bench_json, exported, err));
    CHECK(profile.measured_hbm_bw_gbps == measured_bw &&
          profile.host_ram_mb == report.host.ram_mb &&
          profile.measured_hbm_bw_gbps == exported.devices.at(0).peak_bandwidth_gbps &&
          profile.measured_fp16_tc_tflops == 42.0 &&
          profile.measured_fp32_tflops == 7.5 && exported.devices.front().peak_tflops_fp32 == 7.5 &&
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
    device.l2_cache_bytes = 256 * 1024 * 1024;
    device.l2_size_heuristic = true;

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
    CHECK(profile.reported_l2_bytes == 0 && profile.heuristic_l2_bytes == device.l2_cache_bytes);
    CHECK(std::string_view(profile.l2_size_source()) == "heuristic");
    CHECK(profile.pcie_h2d_latency_us == 3.123456789 && profile.pcie_d2h_latency_us == 5.123456789);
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
    CHECK(bench_json.find(R"("l2_size_heuristic": true)") != std::string::npos);
    CHECK(bench_number("peak_bandwidth_gbps") == profile.measured_hbm_bw_gbps);
    CHECK(bench_number("peak_tflops_fp16") == profile.measured_fp16_tc_tflops);
    CHECK(bench_number("peak_tops_int8") == profile.measured_int8_tc_tflops);
    CHECK(bench_number("pcie_h2d_gbps") == profile.pcie_h2d_gbps);
    CHECK(bench_number("pcie_d2h_gbps") == profile.pcie_d2h_gbps);
    CHECK(bench_number("pcie_latency_us") == profile.pcie_latency_us);
    CHECK(bench_number("launch_floor_us") == profile.launch_floor_us);
    CHECK(bench_json.find(R"("l2_size_source": "heuristic")") != std::string::npos);
    CHECK(bench_json.find(R"("fp32_tflops": null)") != std::string::npos);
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
    p.measured_bf16_tc_tflops = 121.5;
    p.measured_fp8_tc_tflops = 240.0;
    p.measured_fp4_tc_tflops = 415.0;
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
    p.measured_bf16_tc_tflops = p.measured_fp8_tc_tflops = p.measured_fp4_tc_tflops = 0.0;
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
    CHECK(restored.measured_bf16_tc_tflops == 0 && restored.measured_fp8_tc_tflops == 0 && restored.measured_fp4_tc_tflops == 0);
    CHECK(restored.preferred_mmq_tile_m == 0 && restored.preferred_mmq_tile_n == 0 &&
          restored.preferred_vk_gemv_rows == 0 && !restored.vk_supports_int_dot && !restored.calibrated);
    CHECK(restored.mmq_crossover_m == p.mmq_crossover_m && restored.preferred_gemv_rows_per_warp == 2);
}

void test_calibration_selection() {
    using namespace inferpeak;
    RunReport report;
    DeviceInfo cuda;
    cuda.backend = BackendKind::Cuda;
    cuda.device_uuid = "test-cuda-uuid";
    cuda.l2_cache_bytes = 36 * 1024 * 1024;
    DeviceInfo vk;
    vk.backend = BackendKind::Vulkan;
    vk.index = 1;
    vk.vk_supports_int_dot = true;
    report.devices = {cuda, vk};
    const auto add = [&](const DeviceInfo& device, std::string_view probe, const char* suffix,
                         const char* dtype, int m, double us) -> BenchmarkEntry& {
        auto e = calibration_entry(device, probe, suffix, suffix, dtype, m);
        e.timing = compute_timing_stats({us}, "us");
        report.benchmarks.push_back(std::move(e));
        return report.benchmarks.back();
    };
    const auto layout = [&](const char* suffix, int warps, int rows, double us, double bw,
                            std::string_view probe = kCudaGemvLayoutProbe) -> BenchmarkEntry& {
        auto& e = add(cuda, probe, suffix, "q4_0_dp4a", 1, us);
        e.shape["warps"] = warps;
        e.shape["rows_per_warp"] = rows;
        e.metrics.achieved_bandwidth_gbps = bw;
        return e;
    };
    layout("w8.r1", 8, 1, 3.089, 611);
    layout("w4.r2", 4, 2, 3.1234567891, 603);
    layout("w8.r2", 8, 2, 0.5, 2000, "gemv_layout");
    layout("w4.r1", 4, 1, 2, 1000).device_index = 1;
    layout("w8.r2", 8, 2, 1, 1000).status = "fail";
    add(cuda, "gemv_layout_q8", "w2.r1", "q8_0_dp4a", 1, 0.5).metrics.achieved_bandwidth_gbps = 2000;
    add(cuda, "prefill_tile", "128x64", "q4_0_wmma", 128, 240).shape.insert({{"tile_m", 128}, {"tile_n", 64}});
    add(cuda, "prefill_tile", "64x128", "q4_0_wmma", 128, 160).shape.insert({{"tile_m", 64}, {"tile_n", 128}});
    const auto bandwidth = [&](const char* id, const char* suite, const char* field, int mib, double bw) {
        auto& e = report.benchmarks.emplace_back();
        e.id = id;
        e.suite = suite;
        e.backend = BackendKind::Cuda;
        e.timing = compute_timing_stats({100.0}, "us");
        e.shape[field] = mib * 1024 * 1024;
        e.metrics.achieved_bandwidth_gbps = bw;
    };
    bandwidth("cuda0.transfer.vram_d2d.profile.144MB", "transfer", "bytes", 144, 620);
    bandwidth("cuda0.cache.read.128MB", "cache", "working_set_bytes", 128, 610);
    bandwidth("cuda0.cache.read.144MB", "cache", "working_set_bytes", 144, 590);
    bandwidth("cuda0.cache.read.32MB", "cache", "working_set_bytes", 32, 2100);
    bandwidth("cuda0.cache.read.48MB", "cache", "working_set_bytes", 48, 900);
    auto& mmq = report.benchmarks.emplace_back();
    mmq.id = "cuda0.mmq.q4_ka.128.0";
    mmq.suite = "mmq";
    mmq.backend = BackendKind::Cuda;
    mmq.dtype = "q4_ka";
    mmq.timing = compute_timing_stats({450.0}, "us");
    mmq.metrics.extra_strings = {{"compute_path", "mma.sync.int8"}, {"implementation", std::string(kMmqImplementation)}};
    mmq.shape = {{"M", 128}, {"N", 24576}, {"K", 4096}, {"candidate_id", 0},
                 {"shared_bytes", 67584}, {"l2_resident", 0}};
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
    auto fast_eight = report;
    auto fastest = std::find_if(fast_eight.benchmarks.begin(), fast_eight.benchmarks.end(), [](const auto& e) {
        return e.id == "cuda0.calibration.gemv_layout_cold.w8.r1";
    });
    CHECK(fastest != fast_eight.benchmarks.end());
    fastest->timing->median = 2.9;
    CHECK(make_device_profile(fast_eight, cuda).preferred_gemv_warps == 8);
    CHECK(p.measured_dp4a_gemv_gbps == 603 && p.preferred_mmq_tile_m == 0 && p.preferred_mmq_tile_n == 0);
    CHECK(p.measured_hbm_bw_gbps == 590 && p.measured_vram_copy_bw_gbps == 620 &&
          p.measured_l2_bw_gbps == 2100 && p.empirical_l2_bytes == 32 * 1024 * 1024);
    CHECK(p.mmq_measurements.size() == 1 && p.mmq_measurements.front().candidate_id == 0);
    CHECK(p.mmq_crossover_m == 0 && p.launch_floor_us == 87.123456789 &&
          p.graph_replay_us == 3.123456789 && p.recommend_cuda_graph);
    const auto v = make_device_profile(report, vk);
    CHECK(v.calibrated && v.vk_supports_int_dot && v.preferred_vk_gemv_rows == 8);
    CHECK(v.measured_dp4a_gemv_gbps == 456.12345 && v.mmq_crossover_m == 0);
    report.devices.at(1).cooperative_matrix = true;
    CHECK(make_device_profile(report, report.devices.at(1)).mmq_crossover_m == 12);
    const TempFile profile_file(".json");
    const auto profile_json = render_device_profile_v1_json(p);
    std::ofstream(profile_file.path, std::ios::binary) << profile_json;
    DeviceProfile reloaded;
    std::string profile_error;
    CHECK(load_device_profile_file(profile_file.path.string(), reloaded, profile_error));
    CHECK(render_device_profile_v1_json(reloaded) == profile_json);

    std::reverse(report.benchmarks.begin(), report.benchmarks.end());
    RunReport restored;
    std::string err;
    CHECK(load_bench_report_v1_json(render_bench_report_v1_json(report), restored, err));
    CHECK(render_device_profile_v1_json(make_device_profile(restored, restored.devices.at(0))) ==
          render_device_profile_v1_json(p));
    CHECK(render_device_profile_v1_json(make_device_profile(restored, restored.devices.at(1))) ==
          render_device_profile_v1_json(make_device_profile(report, report.devices.at(1))));
}

void test_vulkan_profile_selection() {
    using namespace inferpeak;
    RunReport report;
    for (const auto& [backend, index] : {std::pair{BackendKind::Cuda, 0},
         std::pair{BackendKind::Vulkan, 0}, std::pair{BackendKind::Vulkan, 1},
         std::pair{BackendKind::Cpu, 0}}) {
        auto& device = report.devices.emplace_back();
        device.backend = backend;
        device.index = index;
        auto& row = report.benchmarks.emplace_back();
        row.backend = backend;
        row.device_index = index;
        row.timing = compute_timing_stats({1.0}, "us");
    }
    RunOptions options;
    options.run_cuda = options.run_cpu = false;
    options.vulkan_device_filter = 1;
    CHECK(select_profile_device(report, options) == &report.devices[2]);
    report.benchmarks[2].timing.reset();
    CHECK(select_profile_device(report, options) == nullptr);

    options.vulkan_device_filter = -1;
    CHECK(select_profile_device(report, options) == &report.devices[1]);
    report.benchmarks[1].timing.reset();
    CHECK(select_profile_device(report, options) == nullptr);
}

void test_device_bound_mmq_import() {
    using namespace inferpeak;
    RunReport run;
    DeviceInfo gpu;
    gpu.backend = BackendKind::Cuda;
    gpu.device_uuid = "gpu-zero";
    run.devices.push_back(gpu);
    gpu.index = 1;
    gpu.device_uuid = "gpu-one";
    run.devices.push_back(gpu);
    for (const auto& device : run.devices) {
        auto& row = run.benchmarks.emplace_back();
        row.backend = device.backend;
        row.device_index = device.index;
        row.timing = compute_timing_stats({1.0}, "us");
    }
    auto offline = run;
    offline.devices[1].index = 7;
    offline.benchmarks.clear();
    auto& sample = offline.benchmarks.emplace_back();
    sample.backend = BackendKind::Cuda;
    sample.id = "cuda7.mmq.shared-original-id";
    sample.device_index = 7;
    sample.suite = "mmq";
    sample.dtype = "q4_ka";
    sample.shape = {{"M", 128}, {"N", 4096}, {"K", 4096}, {"candidate_id", 0},
                    {"shared_bytes", 67584}, {"l2_resident", 0}};
    sample.metrics.extra_strings = {{"compute_path", "mma.sync.int8"},
                                    {"implementation", std::string(kLegacyMmqImplementation)},
                                    {"stable_candidate_id", "m16n32k256-w1x1-s2"}};
    sample.timing = compute_timing_stats({450.0}, "us");

    RunReport loaded;
    std::string error;
    CHECK(load_bench_report_v1_json(render_bench_report_v1_json(offline), loaded, error));
    RunOptions options;
    CHECK(select_profile_device(run, options) == &run.devices[0]);
    CHECK(!import_mmq_measurements(run, *select_profile_device(run, options), loaded));
    CHECK(run.benchmarks.size() == 2);
    options.device_index = 1;
    const auto* selected = select_profile_device(run, options);
    CHECK(selected == &run.devices[1]);

    auto invalid = loaded;
    invalid.benchmarks.front().shape.erase("l2_resident");
    CHECK(!import_mmq_measurements(run, *selected, invalid));
    invalid = loaded;
    invalid.benchmarks.front().shape.erase("candidate_id");
    invalid.benchmarks.front().metrics.extra_strings.erase("stable_candidate_id");
    CHECK(!import_mmq_measurements(run, *selected, invalid));
    invalid = loaded;
    invalid.benchmarks.front().shape["M"] = 0;
    CHECK(!import_mmq_measurements(run, *selected, invalid));
    invalid = loaded;
    invalid.benchmarks.front().timing->median = 0;
    CHECK(!import_mmq_measurements(run, *selected, invalid));

    auto conflicted = loaded;
    auto other = conflicted.benchmarks.front();
    other.timing->median = 500.0;
    conflicted.benchmarks.push_back(other);
    CHECK(!import_mmq_measurements(run, *selected, conflicted));
    std::reverse(conflicted.benchmarks.begin(), conflicted.benchmarks.end());
    CHECK(!import_mmq_measurements(run, *selected, conflicted));

    invalid = loaded;
    invalid.benchmarks.front().metrics.extra_strings["stable_candidate_id"] = "m16n32k128-w1x1-s2";
    CHECK(!import_mmq_measurements(run, *selected, invalid));
    invalid.benchmarks.front().metrics.extra_strings["stable_candidate_id"] = "m32n32k256-w2x1-s2";
    CHECK(!import_mmq_measurements(run, *selected, invalid));
    invalid = loaded;
    invalid.benchmarks.front().device_uuid = "different-gpu";
    CHECK(!import_mmq_measurements(run, *selected, invalid));

    auto stable_only = loaded;
    auto& stable = stable_only.benchmarks.front();
    stable.shape.erase("candidate_id");
    stable.timing = compute_timing_stats({0.45}, "ms");
    auto same_sample = stable_only;
    same_sample.benchmarks.push_back(loaded.benchmarks.front());
    auto shared_conflict = same_sample;
    shared_conflict.benchmarks.back().shape["shared_bytes"]++;
    CHECK(!import_mmq_measurements(run, *selected, shared_conflict));
    CHECK(import_mmq_measurements(run, *selected, same_sample));
    const auto count = run.benchmarks.size();
    CHECK(import_mmq_measurements(run, *selected, same_sample));
    CHECK(run.benchmarks.size() == count);
    auto changed = loaded;
    changed.benchmarks.front().timing->median = 451;
    CHECK(!import_mmq_measurements(run, *selected, changed));
    CHECK(run.benchmarks.size() == count);
    CHECK(run.benchmarks.back().id == "cuda1.mmq.Q4_KA.128.4096.4096.cold.m16n32k256-w1x1-s2");
    CHECK(run.benchmarks.back().device_uuid == "gpu-one");
    CHECK(make_device_profile(run, run.devices[0]).mmq_measurements.empty());
    const auto profile = make_device_profile(run, *selected);
    CHECK(profile.mmq_measurements.size() == 1);
    CHECK(profile.mmq_measurements.front().candidate_id == 0);
    CHECK(profile.mmq_measurements.front().stable_candidate_id == "m16n32k256-w1x1-s2");
    CHECK(profile.mmq_measurements.front().dtype == "Q4_KA");
    CHECK(profile.mmq_measurements.front().median_us == 450.0);
    CHECK(profile.mmq_implementation == kLegacyMmqImplementation);
    auto diff = compute_report_diff(loaded, run);
    CHECK(diff.neutral_count == 1 && diff.geomean_speedup == 1.0);

    auto ambiguous = loaded;
    ambiguous.benchmarks.push_back(ambiguous.benchmarks.front());
    CHECK(compute_report_diff(ambiguous, run).ambiguous_count == 1);
    CHECK(compute_report_diff(run, ambiguous).ambiguous_count == 2);
    auto other_device = loaded;
    other_device.devices.back().device_uuid = "gpu-three";
    diff = compute_report_diff(other_device, run);
    CHECK(diff.neutral_count == 0 && diff.removed_count == 1 && !diff.geomean_speedup);
    auto different_candidate = loaded;
    different_candidate.benchmarks.front().shape["candidate_id"] = 1;
    different_candidate.benchmarks.front().metrics.extra_strings["stable_candidate_id"] = "m32n32k256-w2x1-s2";
    diff = compute_report_diff(loaded, different_candidate);
    CHECK(diff.added_count == 1 && diff.removed_count == 1);
    diff = compute_report_diff(loaded, shared_conflict);
    CHECK(diff.ambiguous_count == 2 && !diff.geomean_speedup);
    shared_conflict.benchmarks.erase(shared_conflict.benchmarks.begin());
    CHECK(compute_report_diff(loaded, shared_conflict).unavailable_count == 1);

    const TempFile file(".json");
    const auto check_profile = [&](const std::string& json, bool valid) {
        std::ofstream(file.path, std::ios::binary) << json;
        DeviceProfile restored;
        CHECK(load_device_profile_file(file.path.string(), restored, error) == valid);
        return restored;
    };
    const auto json = render_device_profile_v1_json(profile);
    const auto candidate = json.find(R"("candidate_id": 0)");
    CHECK(candidate != std::string::npos);
    CHECK(check_profile(json, true).mmq_measurements == profile.mmq_measurements);
    auto legacy = json;
    legacy.replace(candidate, std::string_view(R"("candidate_id": 0)").size(),
                   R"("candidate_id": "m16n32k256-w1x1-s2")");
    CHECK(check_profile(legacy, true).mmq_measurements == profile.mmq_measurements);
    legacy = json;
    legacy.replace(candidate, std::string_view(R"("candidate_id": 0)").size(), R"("candidate_id": 1)");
    check_profile(legacy, false);

    auto expanded = loaded;
    auto& new_row = expanded.benchmarks.front();
    new_row.shape["candidate_id"] = 18;
    new_row.dtype = "q5_ka";
    new_row.metrics.extra_strings["stable_candidate_id"] = "m128n128k128-w4x4-s1-expanded";
    CHECK(!import_mmq_measurements(run, *selected, expanded));
    new_row.metrics.extra_strings["implementation"] = kMmqImplementation;
    CHECK(load_bench_report_v1_json(render_bench_report_v1_json(expanded), expanded, error));
    CHECK(import_mmq_measurements(run, *selected, expanded));
    const auto current = make_device_profile(run, *selected);
    CHECK(current.mmq_implementation == kMmqImplementation);
    CHECK(current.mmq_measurements.size() == 2 && current.mmq_measurements.back().candidate_id == 18);
    CHECK(current.mmq_measurements.back().dtype == "Q5_KA");
    const auto current_json = render_device_profile_v1_json(current);
    CHECK(render_device_profile_v1_json(check_profile(current_json, true)) == current_json);
    auto bad_version = current_json;
    bad_version.replace(bad_version.find(kMmqImplementation), kMmqImplementation.size(), kLegacyMmqImplementation);
    check_profile(bad_version, false);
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
    CHECK(!inferpeak::estimate_model(model, 16, profile).prefill_context_tok_per_s);
    profile.measured_fp32_tflops = 0.001;
    const auto separate = inferpeak::estimate_model(model, 16, profile);
    CHECK(std::abs(separate.prefill_context_tok_per_s.value_or(0.0) - 1e10 / (768 + 816 * 10)) < 1e-6);
    profile.measured_fp32_tflops = 0.01;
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

    profile.measured_fp16_tc_tflops = profile.measured_fp32_tflops = 10.0;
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

void test_prefill_attention_dispatch() {
    using namespace inferpeak;
    GgufMeta model;
    model.architecture = "gemma4";
    model.weight_bytes = 512;
    model.tensors = {{"output.weight", {16, 16}, "F16", 512}};
    model.parameters = {{"gemma4.block_count", {1}}, {"gemma4.embedding_length", {128}},
                        {"gemma4.attention.head_count", {2}}, {"gemma4.attention.head_count_kv", {1}},
                        {"gemma4.attention.key_length", {64}}, {"gemma4.attention.value_length", {64}}};
    DeviceProfile gpu;
    gpu.backend = BackendKind::Cuda;
    gpu.measured_hbm_bw_gbps = 1000;
    gpu.vram_total_mb = 100;
    gpu.measured_fp16_tc_tflops = 1;
    const auto short_prompt = estimate_model(model, 511, gpu);
    CHECK(!short_prompt.prefill_pp128_tok_per_s && !short_prompt.prefill_context_tok_per_s);
    const double long_rate = 1e12 / (512 + 512 * 256.5);
    CHECK(std::abs(short_prompt.prefill_pp512_tok_per_s.value_or(0) / long_rate - 1) < 1e-12);

    model.parameters["gemma4.attention.key_length"] = {512};
    model.parameters["gemma4.attention.value_length"] = {512};
    CHECK(estimate_model(model, 512, gpu, KvType::F16).prefill_context_tok_per_s);
    CHECK(!estimate_model(model, 512, gpu, KvType::Q8_0).prefill_context_tok_per_s);
    model.parameters["gemma4.attention.kv_lora_rank"] = {32};
    CHECK(!estimate_model(model, 512, gpu).prefill_context_tok_per_s);
    model.parameters.erase("gemma4.attention.kv_lora_rank");

    model.parameters["gemma4.block_count"] = {2};
    model.parameters["gemma4.attention.key_length"] = {64, 96};
    model.parameters["gemma4.attention.value_length"] = {64, 96};
    CHECK(!estimate_model(model, 512, gpu).prefill_context_tok_per_s);
    gpu.measured_fp32_tflops = 0.5;
    const double mixed_rate = 1e12 / (512 + 512 * 256.5 + 2 * 768 * 256.5);
    CHECK(std::abs(estimate_model(model, 512, gpu).prefill_context_tok_per_s.value_or(0) / mixed_rate - 1) < 1e-12);

    model.parameters["gemma4.attention.sliding_window_pattern"] = {1, 0};
    model.parameters["gemma4.attention.sliding_window"] = {16};
    const double visible_pairs = 16 * (1 - 15 / 1024.0);
    const double windowed_rate = 1e12 / (512 + 512 * visible_pairs + 2 * 768 * 256.5);
    CHECK(std::abs(estimate_model(model, 512, gpu).prefill_context_tok_per_s.value_or(0) / windowed_rate - 1) < 1e-12);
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
    profile.pcie_h2d_gbps = profile.pcie_d2h_gbps = 10;
    profile.pcie_latency_us = 0.04;
    model.parameters["test.embedding_length"] = {32};
    const auto cpu = estimate_model(model, 128, profile);
    const double cold_bytes = matrix_bytes * top_k;
    const double hot_seconds = (active_bytes - cold_bytes) / 100e9;
    CHECK(cpu.placement == "hybrid_offload" && !cpu.fits_vram);
    CHECK(cpu.hybrid_decode_timing && cpu.hybrid_decode_tok_per_s == cpu.decode_tok_per_s);
    const auto& timing = *cpu.hybrid_decode_timing;
    const double d2h_us = 3 * 0.04 + (128 + 8 * top_k) / 10000.0;
    const double h2d_us = (1.0 - std::pow(0.5, top_k)) * (0.04 + 128 / 10000.0);
    CHECK(std::abs(timing.host_input_us - d2h_us) < 1e-12);
    CHECK(std::abs(timing.gpu_output_us - h2d_us) < 1e-12);
    CHECK(std::abs(cpu.decode_tok_per_s * (hot_seconds + cold_bytes / 20e9 + (d2h_us + h2d_us) * 1e-6) - 1.0) < 1e-9);
    profile.pcie_h2d_gbps = 40;
    profile.pcie_h2d_latency_us = 0.02;
    const auto asymmetric = estimate_model(model, 128, profile);
    CHECK(asymmetric.hybrid_decode_timing);
    CHECK(asymmetric.hybrid_decode_timing->host_input_us == timing.host_input_us);
    CHECK(asymmetric.hybrid_decode_timing->gpu_output_us < timing.gpu_output_us);
    profile.vram_total_mb = (matrix_bytes + routed_bytes * 0.999) / mib;
    const auto rare_miss = estimate_model(model, 128, profile);
    CHECK(rare_miss.hybrid_decode_timing);
    CHECK(rare_miss.hybrid_decode_timing->host_input_us == timing.host_input_us);
    CHECK(rare_miss.hybrid_decode_timing->gpu_output_us < asymmetric.hybrid_decode_timing->gpu_output_us);
    const auto json = render_model_estimate_json(model, profile, asymmetric);
    CHECK(json.find("\"placement\": \"hybrid_offload\"") != std::string::npos);
    CHECK(json.find("\"cold_expert_path\": \"cpu_in_place\"") != std::string::npos);
    CHECK(json.find("\"cache_admissions\": false") != std::string::npos);
    profile.pcie_latency_us = 0;
    CHECK(!estimate_model(model, 128, profile).hybrid_decode_tok_per_s);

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

void test_storage_probe_measurements() {
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() /
                     ("inferpeak-storage-probe-test-" +
                      std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::create_directories(dir, ec);
    constexpr uint64_t probe_bytes = 4ULL * 1024 * 1024;
    inferpeak::StorageProfile profile;
    try {
        profile = inferpeak::run_storage_probe(dir.string(), probe_bytes, 64, 2);
    } catch (...) {
        fs::remove_all(dir, ec);
        throw;
    }
    CHECK(profile.probe_bytes == probe_bytes);
    CHECK(profile.rand4k_read_us.has_value() && *profile.rand4k_read_us > 0.0);
    CHECK(profile.concurrent_read_64k_gbps.has_value() && *profile.concurrent_read_64k_gbps > 0.0);
    CHECK(profile.concurrent_read_256k_gbps.has_value() && *profile.concurrent_read_256k_gbps > 0.0);
    size_t leaked = 0;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.is_regular_file()) ++leaked;
    }
    fs::remove_all(dir, ec);
    CHECK(leaked == 0);
}

void test_storage_profile_roundtrip() {
    using namespace inferpeak;
    DeviceProfile p;
    p.generated_at = "2026-12-04T00:00:00Z";
    p.device_name = "CPU fixture";
    p.backend = BackendKind::Cpu;
    StorageProfile s;
    s.rand4k_read_us = 91.25;
    s.concurrent_read_64k_gbps = 3.5;
    s.concurrent_read_256k_gbps = 6.75;
    s.probe_bytes = 4ULL * 1024 * 1024;
    s.direct_io = true;
    p.storage = s;

    const TempFile file(".json");
    const auto json = render_device_profile_v1_json(p);
    CHECK(json.find("\"storage\"") != std::string::npos);
    CHECK(json.find("\"rand4k_read_us\": 91.25") != std::string::npos);
    CHECK(json.find("\"direct_io\": true") != std::string::npos);
    std::ofstream(file.path, std::ios::binary) << json;
    DeviceProfile restored;
    std::string err;
    CHECK(load_device_profile_file(file.path.string(), restored, err));
    CHECK(restored.storage.has_value());
    CHECK(restored.storage->rand4k_read_us == s.rand4k_read_us);
    CHECK(restored.storage->concurrent_read_64k_gbps == s.concurrent_read_64k_gbps);
    CHECK(restored.storage->concurrent_read_256k_gbps == s.concurrent_read_256k_gbps);
    CHECK(restored.storage->probe_bytes == s.probe_bytes);
    CHECK(restored.storage->direct_io == s.direct_io);
    CHECK(render_device_profile_v1_json(restored) == json);

    // Absent storage must not be serialized and must round-trip cleanly.
    p.storage.reset();
    const auto plain = render_device_profile_v1_json(p);
    CHECK(plain.find("\"storage\"") == std::string::npos);
    std::ofstream(file.path, std::ios::binary) << plain;
    CHECK(load_device_profile_file(file.path.string(), restored, err));
    CHECK(!restored.storage.has_value());
    CHECK(render_device_profile_v1_json(restored) == plain);

    // Empty optional measurements serialize as null and round-trip.
    StorageProfile partial;
    partial.probe_bytes = 4096;
    partial.direct_io = false;
    p.storage = partial;
    const auto null_json = render_device_profile_v1_json(p);
    CHECK(null_json.find("\"rand4k_read_us\": null") != std::string::npos);
    std::ofstream(file.path, std::ios::binary) << null_json;
    CHECK(load_device_profile_file(file.path.string(), restored, err));
    CHECK(restored.storage.has_value());
    CHECK(!restored.storage->rand4k_read_us.has_value());
    CHECK(!restored.storage->concurrent_read_64k_gbps.has_value());
    CHECK(!restored.storage->concurrent_read_256k_gbps.has_value());
    CHECK(restored.storage->probe_bytes == 4096);
    CHECK(!restored.storage->direct_io);
    CHECK(render_device_profile_v1_json(restored) == null_json);

    // Bench report surfaces the top-level storage block only when present.
    RunReport report;
    report.storage = s;
    CHECK(render_bench_report_v1_json(report).find("\"storage\"") != std::string::npos);
    report.storage.reset();
    CHECK(render_bench_report_v1_json(report).find("\"storage\"") == std::string::npos);
}

void test_rc6_stabilization_and_schema() {
    using namespace inferpeak;
    // F1: L1 cliff search respects shared_mem_per_sm_bytes above 128 KiB and stays below L2.
    {
        RunReport report;
        auto& device = report.devices.emplace_back();
        device.backend = BackendKind::Cuda;
        device.l2_cache_bytes = 32ULL * 1024 * 1024;
        device.shared_mem_per_sm_bytes = 228ULL * 1024;
        const auto add_l1 = [&](uint64_t kb, double bw) {
            auto& e = report.benchmarks.emplace_back();
            e.id = "cuda0.cache.l1." + std::to_string(kb) + "KB";
            e.suite = "cache";
            e.backend = BackendKind::Cuda;
            e.shape["working_set_bytes"] = static_cast<int64_t>(kb * 1024);
            e.timing = compute_timing_stats({1.0}, "us");
            e.metrics.achieved_bandwidth_gbps = bw;
        };
        add_l1(64, 5000.0);
        add_l1(128, 5200.0);
        add_l1(192, 5400.0);
        add_l1(256, 2000.0);
        resolve_calibration(report);
        CHECK(report.device_profiles.front().empirical_l1_kb == 192);

        // Fallback >= 256 KiB when shared_mem_per_sm_bytes is unreported, clamped below L2.
        device.shared_mem_per_sm_bytes = 0;
        resolve_calibration(report);
        CHECK(report.device_profiles.front().empirical_l1_kb == 192);

        // Tiny L2 bound keeps L1 plateau search strictly below L2 (cannot jump to 192 KiB plateau).
        report.benchmarks.clear();
        device.l2_cache_bytes = 128ULL * 1024;
        add_l1(64, 5000.0);
        add_l1(128, 2000.0);
        add_l1(192, 6000.0);
        add_l1(256, 2000.0);
        resolve_calibration(report);
        CHECK(report.device_profiles.front().empirical_l1_kb == 64);
    }

    // F2: estimate_model static physical capacities and optional OS/WDDM reserve.
    {
        GgufMeta model;
        model.architecture = "llama";
        model.weight_bytes = 1024ULL * 1024 * 600;
        model.tensors = {{"blk.0.ffn_up_exps.weight", {16, 16, 2}, "F16", 1024ULL * 1024 * 400},
                         {"output.weight", {16, 16}, "F16", 1024ULL * 1024 * 200}};
        model.parameters = {{"llama.block_count", {1}}, {"llama.embedding_length", {16}},
                            {"llama.attention.head_count", {1}}, {"llama.attention.head_count_kv", {1}},
                            {"llama.expert_count", {2}}, {"llama.expert_used_count", {1}}};
        DeviceProfile profile;
        profile.backend = BackendKind::Cuda;
        profile.vram_total_mb = 1024.0;
        profile.host_ram_mb = 512.0;
        profile.measured_hbm_bw_gbps = 100.0;
        const auto full = estimate_model(model, 16, profile);
        CHECK(full.fits_vram && full.placement == "gpu_resident");
        CHECK(full.vram_reserve_mb == 0.0 && full.usable_vram_mb == 1024.0);
        const auto reserved = estimate_model(model, 16, profile, KvType::F16, 512.0, 256.0);
        CHECK(!reserved.fits_vram && reserved.placement == "hybrid_offload");
        CHECK(reserved.usable_vram_mb == 512.0 && reserved.usable_host_ram_mb == 256.0);
        const auto too_little_ram = estimate_model(model, 16, profile, KvType::F16, 512.0, 460.0);
        CHECK(!too_little_ram.fits_vram && too_little_ram.placement == "oom");
        const auto json = render_model_estimate_json(model, profile, reserved);
        CHECK(json.find("\"capacity_basis\": \"static_physical\"") != std::string::npos);
        CHECK(json.find("\"vram_reserve_mb\": 512") != std::string::npos);
        CHECK(json.find("\"ram_reserve_mb\": 256") != std::string::npos);
        CHECK(json.find("\"usable_vram_mb\": 512") != std::string::npos);
        CHECK(json.find("\"usable_host_ram_mb\": 256") != std::string::npos);
        std::ostringstream term;
        print_model_estimate(model, profile, full, term);
        CHECK(term.str().find("static physical capacity") != std::string::npos);
        std::ostringstream term_res;
        print_model_estimate(model, profile, reserved, term_res);
        CHECK(term_res.str().find("reserve") != std::string::npos);
    }

    // F3: pcie_latency_source propagation and round-trip (cuda_event, vulkan_timestamp, host_fence, mixed).
    {
        auto make_transfer_report = [](BackendKind backend, const char* prefix,
                                       const char* h2d_id, const char* d2h_id,
                                       const char* h2d_src, const char* d2h_src) {
            RunReport r;
            auto& d = r.devices.emplace_back();
            d.backend = backend;
            d.name = "Timer fixture";
            auto add_tx = [&](const char* id, double us, const char* src) {
                auto& e = r.benchmarks.emplace_back();
                e.id = std::string(prefix) + id;
                e.suite = "transfer";
                e.backend = backend;
                e.shape["bytes"] = 4096;
                e.timing = compute_timing_stats({us}, "us");
                if (src) e.metrics.extra_strings["timer_source"] = src;
            };
            add_tx(h2d_id, 4.0, h2d_src);
            add_tx(d2h_id, 6.0, d2h_src);
            resolve_calibration(r);
            return r.device_profiles.front();
        };
        const auto cuda_p = make_transfer_report(
            BackendKind::Cuda, "cuda0.", "transfer.pinned_h2d.4KB", "transfer.pinned_d2h.4KB",
            "cuda_event", "cuda_event");
        CHECK(cuda_p.pcie_latency_source == "cuda_event");
        const auto vk_ts = make_transfer_report(
            BackendKind::Vulkan, "vk0.", "transfer.h2d_stage.4KB", "transfer.d2h_stage.4KB",
            "vulkan_timestamp", "vulkan_timestamp");
        CHECK(vk_ts.pcie_latency_source == "vulkan_timestamp");
        const auto vk_fence = make_transfer_report(
            BackendKind::Vulkan, "vk0.", "transfer.h2d_stage.4KB", "transfer.d2h_stage.4KB",
            "host_fence", "host_fence");
        CHECK(vk_fence.pcie_latency_source == "host_fence");
        const auto mixed = make_transfer_report(
            BackendKind::Vulkan, "vk0.", "transfer.h2d_stage.4KB", "transfer.d2h_stage.4KB",
            "vulkan_timestamp", "host_fence");
        CHECK(mixed.pcie_latency_source == "mixed");
        const auto unknown = make_transfer_report(
            BackendKind::Cuda, "cuda0.", "transfer.pinned_h2d.4KB", "transfer.pinned_d2h.4KB",
            "cuda_event", nullptr);
        CHECK(unknown.pcie_latency_source.empty());

        const TempFile file(".json");
        const auto json = render_device_profile_v1_json(vk_fence);
        CHECK(json.find("\"pcie_latency_source\": \"host_fence\"") != std::string::npos);
        std::ofstream(file.path, std::ios::binary) << json;
        DeviceProfile restored;
        std::string err;
        CHECK(load_device_profile_file(file.path.string(), restored, err));
        CHECK(restored.pcie_latency_source == "host_fence");
    }

    // F4: Unmeasured measured_dp4a_tops is omitted in device_profile.v1, null accepted by loader.
    {
        DeviceProfile p;
        p.generated_at = "2026-12-23T00:00:00Z";
        p.device_name = "Zero DP4A fixture";
        p.backend = BackendKind::Cuda;
        p.measured_dp4a_tops = 0.0;
        const auto omitted = render_device_profile_v1_json(p);
        CHECK(omitted.find("measured_dp4a_tops") == std::string::npos);
        const TempFile file(".json");
        std::ofstream(file.path, std::ios::binary) << omitted;
        DeviceProfile restored;
        std::string err;
        CHECK(load_device_profile_file(file.path.string(), restored, err));
        CHECK(restored.measured_dp4a_tops == 0.0);

        auto with_null = omitted;
        const auto pos = with_null.find("\"measured_fp16_tc_tflops\"");
        CHECK(pos != std::string::npos);
        with_null.insert(pos, "\"measured_dp4a_tops\": null,\n  ");
        std::ofstream(file.path, std::ios::binary) << with_null;
        CHECK(load_device_profile_file(file.path.string(), restored, err));
        CHECK(restored.measured_dp4a_tops == 0.0);
    }

    // F6: launch_floor_us uses minimum/floor reduction, and report label says H2D/D2H median avg.
    {
        RunReport report;
        auto& d = report.devices.emplace_back();
        d.backend = BackendKind::Cuda;
        d.name = "Launch floor fixture";
        auto add_launch = [&](const char* id, double us) {
            auto& e = report.benchmarks.emplace_back();
            e.id = id;
            e.suite = "launch";
            e.backend = BackendKind::Cuda;
            e.timing = compute_timing_stats({us}, "us");
        };
        add_launch("cuda0.launch.single", 12.5);
        add_launch("cuda0.launch.single", 4.25);
        add_launch("cuda0.launch.single", 9.0);
        resolve_calibration(report);
        CHECK(report.device_profiles.front().launch_floor_us == 4.25);
        std::ostringstream term;
        print_terminal_report(report, term);
        CHECK(term.str().find("4 KiB H2D/D2H median avg") != std::string::npos);
        CHECK(render_markdown_report(report).find("4 KiB H2D/D2H median avg (us)") != std::string::npos);
        // Legacy roofline object emits null for unmeasured measured_dp4a_tops.
        const auto bench_json = render_bench_report_v1_json(report);
        CHECK(bench_json.find("\"measured_dp4a_tops\": null") != std::string::npos);
    }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc == 3 && std::string_view(argv[1]) == "--html-fixture") {
        std::ofstream fixture(argv[2], std::ios::binary);
        fixture << make_html_fixture();
        return fixture ? 0 : 1;
    }
    test_timing_stats_and_bootstrap();
    test_report_requires_valid_measurements();
    test_transfer_regression();
    test_bottleneck_classification();
    test_device_profile_peaks();
    test_vulkan_profile_reduction();
    test_report_and_html_export();
    test_json_roundtrip_and_diff();
    test_hardware_integer_decoding();
    test_strict_json_and_diff_units();
    test_partial_probes_and_context_metrics();
    test_markdown_literal_cells();
    test_device_profile_roundtrip();
    test_calibration_selection();
    test_vulkan_profile_selection();
    test_device_bound_mmq_import();
    test_gguf_estimate();
    test_sparse_moe_estimate();
    test_prefill_attention_dispatch();
    test_low_bit_and_trunk_estimates();
    test_cpu_dot_dispatch();
    test_storage_probe_measurements();
    test_storage_profile_roundtrip();
    test_rc6_stabilization_and_schema();
    std::cout << "inferpeak_tests: all unit tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
