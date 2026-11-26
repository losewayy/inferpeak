#include "inferpeak/backend.hpp"
#include "inferpeak/common.hpp"
#include "inferpeak/diff.hpp"
#include "inferpeak/gguf_meta.hpp"
#include "inferpeak/report.hpp"
#include "inferpeak/stats.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void print_help() {
    std::cout << "inferpeak v" << inferpeak::kVersion
              << " - Cross-backend CUDA + Vulkan + CPU LLM/DiT Roofline Diagnostic CLI\n\n"
              << "Usage: inferpeak [options]\n"
              << "       inferpeak estimate --gguf <path> [--context 4096] [--kv-type f16|q8_0] [--profile <json>] [--json <out>]\n\n"
              << "Options:\n"
              << "  --backend <all|cuda|vulkan|cpu>   Select backend(s) (default: all)\n"
              << "  --cuda-only                       Select only the CUDA backend\n"
              << "  --vulkan-device <all|index>       Select Vulkan physical device index (default: all)\n"
              << "  --suite <all|transfer|cache|launch|gemm|context|llm>\n"
              << "                                    Select diagnostic suite (default: all)\n"
              << "  --quick                           Reduced iteration counts for fast checks\n"
              << "  --iters <N>                       Measured iterations (default: 25)\n"
              << "  --warmup <N>                      Warmup iterations (default: 5)\n"
              << "  --json <path>                     Export bench_report.v1.json\n"
              << "  --export-profile <path>           Export device_profile.v1 for the first benchmarked device\n"
              << "  --profile <path>                  Probe a CUDA or CPU profile without running the benchmark suites\n"
              << "  --md <path>                       Export Markdown report\n"
              << "  --html <path>                     Export self-contained interactive HTML report\n"
              << "  --compare <base.json>             Run and compare against baseline JSON\n"
              << "  --diff <base.json> <target.json>  Compare two bench_report.v1.json files offline\n"
              << "  --list-devices                    Discover devices and exit\n"
              << "  --help                            Show this help message\n";
}

bool parse_args(int argc, char** argv, inferpeak::RunOptions& opts) {
    std::string cmd;
    for (int i = 0; i < argc; ++i) {
        if (i > 0) cmd += " ";
        cmd += (i == 0 ? "inferpeak" : argv[i]);
    }
    opts.command_line = cmd;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_help();
            return false;
        } else if (arg == "--list-devices") {
            opts.list_devices = true;
        } else if (arg == "--quick") {
            opts.quick = true;
            opts.warmup_iters = 3;
            opts.measured_iters = 11;
        } else if (arg == "--cuda-only") {
            opts.run_cuda = true;
            opts.run_vulkan = opts.run_cpu = false;
        } else if (arg == "--backend") {
            const char* v = need_val("--backend");
            if (!v) return false;
            std::string s = v;
            opts.run_cuda = (s == "all" || s == "cuda");
            opts.run_vulkan = (s == "all" || s == "vulkan");
            opts.run_cpu = (s == "all" || s == "cpu");
            if (!opts.run_cuda && !opts.run_vulkan && !opts.run_cpu) {
                std::cerr << "Invalid --backend: " << s << "\n";
                return false;
            }
        } else if (arg == "--vulkan-device") {
            const char* v = need_val("--vulkan-device");
            if (!v) return false;
            std::string s = v;
            opts.vulkan_device_filter = (s == "all") ? -1 : std::stoi(s);
        } else if (arg == "--suite") {
            const char* v = need_val("--suite");
            if (!v) return false;
            std::string s = v;
            opts.suite_transfer = (s == "all" || s == "transfer");
            opts.suite_cache = (s == "all" || s == "cache");
            opts.suite_launch = (s == "all" || s == "launch");
            opts.suite_gemm = (s == "all" || s == "gemm" || s == "gemv" || s == "matrix");
            opts.suite_context = (s == "all" || s == "context");
            opts.suite_llm = (s == "all" || s == "llm");
            if (!opts.suite_transfer && !opts.suite_cache && !opts.suite_launch &&
                !opts.suite_gemm && !opts.suite_context && !opts.suite_llm) {
                std::cerr << "Invalid --suite: " << s << "\n";
                return false;
            }
        } else if (arg == "--iters") {
            const char* v = need_val("--iters");
            if (!v) return false;
            opts.measured_iters = std::max(1, std::stoi(v));
        } else if (arg == "--warmup") {
            const char* v = need_val("--warmup");
            if (!v) return false;
            opts.warmup_iters = std::max(0, std::stoi(v));
        } else if (arg == "--json") {
            const char* v = need_val("--json");
            if (!v) return false;
            opts.out_json = v;
        } else if (arg == "--export-profile") {
            const char* v = need_val("--export-profile");
            if (!v) return false;
            opts.out_profile = v;
        } else if (arg == "--profile") {
            const char* v = need_val("--profile");
            if (!v) return false;
            opts.out_probe_profile = v;
        } else if (arg == "--md") {
            const char* v = need_val("--md");
            if (!v) return false;
            opts.out_md = v;
        } else if (arg == "--html") {
            const char* v = need_val("--html");
            if (!v) return false;
            opts.out_html = v;
        } else if (arg == "--compare") {
            const char* v = need_val("--compare");
            if (!v) return false;
            opts.compare_base_json = v;
        } else if (arg == "--diff") {
            const char* v1 = need_val("--diff");
            const char* v2 = v1 ? need_val("--diff") : nullptr;
            if (!v1 || !v2) return false;
            opts.diff_base_json = v1;
            opts.diff_target_json = v2;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return false;
        }
    }
    return true;
}

bool write_text_file(const std::string& path, const std::string& content) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << content;
    return static_cast<bool>(f);
}

int run_estimate(int argc, char** argv) {
    using namespace inferpeak;
    std::string model_path, profile_path, json_path;
    uint64_t context = 4096;
    KvType kv_type = KvType::F16;
    try {
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                print_help();
                return 0;
            }
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
            const std::string_view value = argv[++i];
            if (arg == "--gguf") model_path = value;
            else if (arg == "--profile") profile_path = value;
            else if (arg == "--json") json_path = value;
            else if (arg == "--kv-type") {
                if (value == "q8_0") kv_type = KvType::Q8_0;
                else if (value == "f16") kv_type = KvType::F16;
                else throw std::runtime_error("--kv-type requires f16 or q8_0");
            } else if (arg == "--ctx" || arg == "--context") {
                const auto end = value.data() + value.size();
                const auto parsed = std::from_chars(value.data(), end, context);
                if (parsed.ec != std::errc{} || parsed.ptr != end || !context) {
                    throw std::runtime_error(arg + " requires a positive integer");
                }
            } else {
                throw std::runtime_error("Unknown estimate argument " + arg);
            }
        }
        if (model_path.empty()) throw std::runtime_error("estimate requires --gguf <path>");
        if (!json_path.empty()) {
            std::error_code ec;
            if (std::filesystem::equivalent(json_path, model_path, ec) ||
                (!profile_path.empty() && std::filesystem::equivalent(json_path, profile_path, ec))) {
                throw std::runtime_error("--json must use a separate output file");
            }
        }
        const auto model = load_gguf_meta(model_path);
        DeviceProfile profile;
        if (!profile_path.empty()) {
            std::string err;
            if (!load_device_profile_file(profile_path, profile, err)) throw std::runtime_error(err);
        } else {
            const auto host = probe_host_info();
#ifdef INFERPEAK_HAS_CUDA
            const auto devices = discover_cuda_devices();
            if (!devices.empty()) profile = probe_cuda_profile(devices.front(), host);
#endif
            if (profile.measured_hbm_bw_gbps <= 0.0) profile = probe_cpu_profile(host);
        }
        const auto estimate = estimate_model(model, context, profile, kv_type);
        print_model_estimate(model, profile, estimate, std::cout);
        if (!json_path.empty() && !write_text_file(json_path, render_model_estimate_json(model, profile, estimate))) {
            throw std::runtime_error("Failed to write estimate JSON to " + json_path);
        }
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 2;
    }
    return 0;
}

int run_profile_probe(const inferpeak::RunOptions& opts) {
    using namespace inferpeak;
    const auto host = probe_host_info();
    DeviceProfile profile;
#ifdef INFERPEAK_HAS_CUDA
    if (opts.run_cuda) {
        const auto devices = discover_cuda_devices();
        if (!devices.empty()) profile = probe_cuda_profile(devices.front(), host);
    }
#endif
    if (profile.measured_hbm_bw_gbps <= 0.0 && opts.run_cpu) profile = probe_cpu_profile(host);
    if (profile.measured_hbm_bw_gbps <= 0.0) {
        std::cerr << "No CUDA or CPU device available for profile probe\n";
        return 2;
    }
    if (!write_text_file(opts.out_probe_profile, render_device_profile_v1_json(profile))) {
        std::cerr << "Failed to write device profile to " << opts.out_probe_profile << '\n';
        return 2;
    }
    std::cout << "Wrote device profile for " << profile.device_name << " to " << opts.out_probe_profile << '\n';
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string_view(argv[1]) == "estimate") return run_estimate(argc, argv);
    inferpeak::RunOptions opts;
    if (!parse_args(argc, argv, opts)) {
        return (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) ? 0 : 1;
    }
    if (!opts.out_probe_profile.empty()) return run_profile_probe(opts);

    // Offline JSON diff mode (--diff <base.json> <target.json>)
    if (!opts.diff_base_json.empty()) {
        inferpeak::RunReport base_rep, target_rep;
        std::string err;
        if (!inferpeak::load_bench_report_v1_file(opts.diff_base_json, base_rep, err)) {
            std::cerr << "Failed loading baseline JSON: " << err << "\n";
            return 2;
        }
        if (!inferpeak::load_bench_report_v1_file(opts.diff_target_json, target_rep, err)) {
            std::cerr << "Failed loading target JSON: " << err << "\n";
            return 2;
        }
        auto diff = inferpeak::compute_report_diff(base_rep, target_rep);
        inferpeak::print_diff_terminal(diff, std::cout);
        if (!opts.out_md.empty()) {
            if (!write_text_file(opts.out_md, inferpeak::render_diff_markdown(diff))) {
                std::cerr << "Failed to write Markdown diff to " << opts.out_md << "\n";
                return 2;
            }
            std::cout << "Wrote Markdown diff: " << opts.out_md << "\n";
        }
        if (!opts.out_html.empty()) {
            if (!write_text_file(opts.out_html, inferpeak::render_html_report(target_rep, &diff))) {
                std::cerr << "Failed to write HTML report to " << opts.out_html << "\n";
                return 2;
            }
            std::cout << "Wrote HTML report: " << opts.out_html << "\n";
        }
        return 0;
    }

    // Pre-validate --compare baseline before spending GPU time
    inferpeak::RunReport compare_base_rep;
    bool has_compare = !opts.compare_base_json.empty();
    if (has_compare) {
        std::string err;
        if (!inferpeak::load_bench_report_v1_file(opts.compare_base_json, compare_base_rep, err)) {
            std::cerr << "Failed loading --compare baseline JSON: " << err << "\n";
            return 2;
        }
    }

    inferpeak::RunReport report;
    report.generated_at = inferpeak::utc_now_iso8601();
    report.command_line = opts.command_line;
    report.host = inferpeak::probe_host_info();

    inferpeak::NvmlSession nvml;
    inferpeak::ClockTempSample nvml_start;
    if (nvml.is_available()) {
        report.nvml.available = true;
        report.nvml.gpu_name = nvml.gpu_name();
        report.nvml.driver_version = nvml.driver_version();
        nvml_start = nvml.sample(0.0);
        report.nvml.temp_c_start = nvml_start.temp_c;
        report.nvml.sm_clock_mhz_start = nvml_start.sm_clock_mhz;
        report.nvml.mem_clock_mhz_start = nvml_start.mem_clock_mhz;
    }

    if (opts.run_cuda) {
#ifdef INFERPEAK_HAS_CUDA
        auto devs = inferpeak::discover_cuda_devices();
        report.devices.insert(report.devices.end(), devs.begin(), devs.end());
#endif
    }
    if (opts.run_vulkan) {
#ifdef INFERPEAK_HAS_VULKAN
        auto devs = inferpeak::discover_vulkan_devices();
        for (const auto& d : devs) {
            if (opts.vulkan_device_filter < 0 || d.index == opts.vulkan_device_filter) {
                report.devices.push_back(d);
            }
        }
#endif
    }
    if (opts.run_cpu) {
        auto devs = inferpeak::discover_cpu_devices(report.host);
        report.devices.insert(report.devices.end(), devs.begin(), devs.end());
    }

    if (opts.list_devices) {
        inferpeak::print_terminal_report(report, std::cout);
        return 0;
    }

    uint64_t max_l2 = 0;
    for (const auto& d : report.devices) {
        max_l2 = std::max(max_l2, d.l2_cache_bytes);
    }
    report.methodology.device_l2_bytes = max_l2;
    report.methodology.l2_flush_buffer_bytes = std::max<uint64_t>(max_l2 * 2ULL, 64ULL * 1024ULL * 1024ULL);
    report.methodology.warmup_iters = opts.warmup_iters;
    report.methodology.measured_iters = opts.measured_iters;

    int backends_used = 0;
    std::string single_timer = "cpu_chrono";
    auto t0 = std::chrono::steady_clock::now();

    if (opts.run_cuda) {
#ifdef INFERPEAK_HAS_CUDA
        ++backends_used;
        single_timer = "cuda_event";
        inferpeak::run_cuda_benchmarks(opts, nvml, report);
#endif
    }
    if (opts.run_vulkan) {
#ifdef INFERPEAK_HAS_VULKAN
        ++backends_used;
        single_timer = "vulkan_timestamp";
        inferpeak::run_vulkan_benchmarks(opts, nvml, report);
#endif
    }
    if (opts.run_cpu) {
        ++backends_used;
        single_timer = "cpu_chrono";
        inferpeak::run_cpu_benchmarks(opts, report.host, report);
    }
    report.methodology.timer_backend = (backends_used > 1) ? "hybrid" : single_timer;

    if (nvml.is_available()) {
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        auto nvml_end = nvml.sample(ms);
        report.nvml.temp_c_end = nvml_end.temp_c;
        report.nvml.sm_clock_mhz_end = nvml_end.sm_clock_mhz;
        report.nvml.mem_clock_mhz_end = nvml_end.mem_clock_mhz;
        if (nvml_start.power_w && nvml_end.power_w) {
            report.nvml.power_w_avg = 0.5 * (*nvml_start.power_w + *nvml_end.power_w);
        }
    }

    inferpeak::print_terminal_report(report, std::cout);

    inferpeak::DiffReport diff_rep;
    if (has_compare) {
        diff_rep = inferpeak::compute_report_diff(compare_base_rep, report);
        inferpeak::print_diff_terminal(diff_rep, std::cout);
    }

    if (!opts.out_json.empty()) {
        if (!write_text_file(opts.out_json, inferpeak::render_bench_report_v1_json(report))) {
            std::cerr << "Failed to write JSON to " << opts.out_json << "\n";
            return 2;
        }
        std::cout << "Wrote JSON report: " << opts.out_json << "\n";
    }
    if (!opts.out_md.empty()) {
        std::string md = inferpeak::render_markdown_report(report);
        if (has_compare) md += "\n" + inferpeak::render_diff_markdown(diff_rep);
        if (!write_text_file(opts.out_md, md)) {
            std::cerr << "Failed to write Markdown to " << opts.out_md << "\n";
            return 2;
        }
        std::cout << "Wrote Markdown report: " << opts.out_md << "\n";
    }
    if (!opts.out_html.empty()) {
        if (!write_text_file(opts.out_html, inferpeak::render_html_report(report, has_compare ? &diff_rep : nullptr))) {
            std::cerr << "Failed to write HTML to " << opts.out_html << "\n";
            return 2;
        }
        std::cout << "Wrote HTML report: " << opts.out_html << "\n";
    }
    if (!opts.out_profile.empty()) {
        const auto device = std::find_if(report.devices.begin(), report.devices.end(), [&](const auto& dev) {
            return std::any_of(report.rooflines.begin(), report.rooflines.end(), [&](const auto& roof) {
                return roof.backend == dev.backend && roof.device_index == dev.index;
            });
        });
        if (device == report.devices.end()) {
            std::cerr << "No benchmarked device available for profile export\n";
            return 2;
        }
        auto profile = inferpeak::make_device_profile(report, *device);
        inferpeak::probe_cpu_ceilings(report.host, profile);
#ifdef INFERPEAK_HAS_CUDA
        if (device->backend == inferpeak::BackendKind::Cuda) inferpeak::probe_pcie_ceilings(*device, profile);
#endif
        if (!write_text_file(opts.out_profile, inferpeak::render_device_profile_v1_json(profile))) {
            std::cerr << "Failed to write device profile to " << opts.out_profile << "\n";
            return 2;
        }
        std::cout << "Wrote device profile for " << profile.device_name << " to " << opts.out_profile << "\n";
    }
    return 0;
}
