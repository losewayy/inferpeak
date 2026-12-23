#include "inferpeak/backend.hpp"
#include "calibration.hpp"
#include "inferpeak/common.hpp"
#include "inferpeak/diff.hpp"
#include "inferpeak/gguf_meta.hpp"
#include "inferpeak/report.hpp"
#include "inferpeak/stats.hpp"
#include "storage_probe.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif

namespace {

void print_help() {
    std::cout << "inferpeak v" << inferpeak::kVersion
              << " - Cross-backend CUDA + Vulkan + CPU LLM/DiT Roofline Diagnostic CLI\n\n"
              << "Usage: inferpeak [options]\n"
              << "       inferpeak estimate --gguf <path> [--context 4096] [--kv-type f16|q8_0] [--profile <json>]\n"
              << "                          [--vram-reserve-mb <MiB>] [--ram-reserve-mb <MiB>] [--json <out>]\n\n"
              << "Options:\n"
              << "  --backend <all|cuda|vulkan|cpu>   Select backend(s) (default: all)\n"
              << "  --cuda-only                       Select only the CUDA backend\n"
              << "  --device <index>                  Select a CUDA device (Vulkan index with --backend vulkan)\n"
              << "  --vulkan-device <all|index>       Select Vulkan physical device index (default: all)\n"
              << "  --suite <all|transfer|cache|launch|gemm|context|llm>\n"
              << "                                    Select diagnostic suite (default: all)\n"
              << "  --quick                           Reduced iteration counts for fast checks\n"
              << "  --iters <N>                       Measured iterations (default: 25)\n"
              << "  --warmup <N>                      Warmup iterations (default: 5)\n"
              << "  --json <path>                     Export bench_report.v1.json\n"
              << "  --export-profile <path>           Export device_profile.v1 for the selected benchmarked device\n"
              << "  --profile-dir <directory>        Export device_profile.<backend>.json for one selected device\n"
              << "  --calibrate                       Run only the short profile probes and candidate races\n"
              << "  --probe-profile <path>            Calibrate a CUDA, Vulkan, or CPU device without running full suites\n"
              << "  --mmq-measurements <bench.json>   Import offline FusionRT INT8 MMQ timings for the same CUDA device\n"
              << "  --md <path>                       Export Markdown report\n"
              << "  --html <path>                     Export self-contained interactive HTML report\n"
              << "  --compare <base.json>             Run and compare against baseline JSON\n"
              << "  --diff <base.json> <target.json>  Compare two bench_report.v1.json files offline\n"
              << "  --storage-probe [dir]             Probe NVMe latency/bandwidth (optional temp dir)\n"
              << "  --list-devices                    Discover devices and exit\n"
              << "  --help                            Show this help message\n\n"
              << "Vulkan: set VK_DRIVER_FILES to a driver manifest (e.g. NVIDIA nv-vk64.json)\n"
              << "before launch. Use --backend vulkan --list-devices to see the resulting indices.\n";
}

bool parse_args(int argc, char** argv, inferpeak::RunOptions& opts) {
    std::string cmd;
    for (int i = 0; i < argc; ++i) {
        if (i > 0) cmd += " ";
        cmd += (i == 0 ? "inferpeak" : argv[i]);
    }
    opts.command_line = cmd;
    bool explicit_warmup = false;
    auto parse_int = [](std::string_view value, int minimum, const char* flag, int& result) {
        const auto end = value.data() + value.size();
        const auto parsed = std::from_chars(value.data(), end, result);
        if (parsed.ec == std::errc{} && parsed.ptr == end && result >= minimum) return true;
        std::cerr << flag << " requires an integer >= " << minimum << "\n";
        return false;
    };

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
        } else if (arg == "--calibrate") {
            opts.calibration_only = true;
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
        } else if (arg == "--device") {
            const char* v = need_val("--device");
            if (!v || !parse_int(v, 0, "--device", opts.device_index)) return false;
        } else if (arg == "--vulkan-device") {
            const char* v = need_val("--vulkan-device");
            if (!v) return false;
            std::string s = v;
            if (s == "all") opts.vulkan_device_filter = -1;
            else if (!parse_int(v, 0, "--vulkan-device", opts.vulkan_device_filter)) return false;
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
            if (!v || !parse_int(v, 1, "--iters", opts.measured_iters)) return false;
            opts.explicit_iters = true;
        } else if (arg == "--warmup") {
            const char* v = need_val("--warmup");
            if (!v || !parse_int(v, 0, "--warmup", opts.warmup_iters)) return false;
            explicit_warmup = true;
        } else if (arg == "--json") {
            const char* v = need_val("--json");
            if (!v) return false;
            opts.out_json = v;
        } else if (arg == "--export-profile") {
            const char* v = need_val("--export-profile");
            if (!v) return false;
            opts.out_profile = v;
        } else if (arg == "--profile-dir") {
            const char* v = need_val("--profile-dir");
            if (!v) return false;
            if (!*v) {
                std::cerr << "--profile-dir requires a nonempty directory path\n";
                return false;
            }
            opts.profile_dir = v;
        } else if (arg == "--probe-profile" || arg == "--profile") {
            const char* v = need_val(arg.c_str());
            if (!v) return false;
            opts.out_profile = v;
            opts.calibration_only = true;
        } else if (arg == "--mmq-measurements") {
            const char* v = need_val("--mmq-measurements");
            if (!v) return false;
            opts.mmq_measurements_file = v;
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
        } else if (arg == "--storage-probe") {
            opts.run_storage_probe = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') opts.storage_probe_dir = argv[++i];
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return false;
        }
    }
    if (opts.quick) {
        if (!opts.explicit_iters) opts.measured_iters = 11;
        if (!explicit_warmup) opts.warmup_iters = 3;
    }
    if (opts.calibration_only) {
        opts.quick = true;
        opts.warmup_iters = inferpeak::kCalibrationWarmups;
        opts.measured_iters = inferpeak::kCalibrationSamples;
        opts.explicit_iters = false;
        opts.suite_transfer = opts.suite_cache = opts.suite_launch = false;
        opts.suite_gemm = opts.suite_context = opts.suite_llm = false;
    }
    if (!opts.profile_dir.empty()) {
        if (!opts.out_profile.empty() || opts.list_devices || !opts.diff_base_json.empty()) {
            std::cerr << "--profile-dir cannot be combined with an explicit profile path, --list-devices or --diff\n";
            return false;
        }
        if (opts.run_cuda + opts.run_vulkan + opts.run_cpu != 1) {
            std::cerr << "--profile-dir requires one backend: --backend cuda, vulkan or cpu\n";
            return false;
        }
        const std::filesystem::path directory(std::u8string(opts.profile_dir.begin(), opts.profile_dir.end()));
        std::error_code error;
        if (!std::filesystem::is_directory(directory, error)) {
            std::cerr << "--profile-dir is not an existing directory: " << opts.profile_dir << '\n';
            return false;
        }
        const char* filename = opts.run_cuda ? "device_profile.cuda.json" :
                               opts.run_vulkan ? "device_profile.vulkan.json" : "device_profile.cpu.json";
        const auto output = (directory / filename).u8string();
        opts.out_profile.assign(output.begin(), output.end());
    }
    if (!opts.mmq_measurements_file.empty() && (!opts.run_cuda || opts.out_profile.empty())) {
        std::cerr << "--mmq-measurements requires a CUDA backend and a profile output\n";
        return false;
    }
    if (opts.device_index >= 0 && !opts.run_cuda && opts.run_vulkan) {
        if (opts.vulkan_device_filter >= 0 && opts.vulkan_device_filter != opts.device_index) {
            std::cerr << "--device and --vulkan-device select different devices\n";
            return false;
        }
        opts.vulkan_device_filter = opts.device_index;
    }
    if (opts.device_index > 0 && !opts.run_cuda && !opts.run_vulkan) {
        std::cerr << "The CPU backend only has device 0\n";
        return false;
    }
    return true;
}

bool write_text_file(const std::string& path, const std::string& content) {
    std::ofstream f(std::filesystem::path(std::u8string(path.begin(), path.end())), std::ios::binary);
    if (!f) return false;
    f << content;
    return static_cast<bool>(f);
}

int run_estimate(int argc, char** argv) {
    using namespace inferpeak;
    std::string model_path, profile_path, json_path;
    uint64_t context = 4096;
    KvType kv_type = KvType::F16;
    double vram_reserve_mb = 0.0;
    double ram_reserve_mb = 0.0;
    auto parse_reserve_mb = [](std::string_view value, const std::string& flag) {
        double mb = 0.0;
        const auto end = value.data() + value.size();
        const auto parsed = std::from_chars(value.data(), end, mb);
        if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(mb) || mb < 0.0) {
            throw std::runtime_error(flag + " requires a finite number >= 0");
        }
        return mb;
    };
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
            } else if (arg == "--vram-reserve-mb") {
                vram_reserve_mb = parse_reserve_mb(value, arg);
            } else if (arg == "--ram-reserve-mb") {
                ram_reserve_mb = parse_reserve_mb(value, arg);
            } else {
                throw std::runtime_error("Unknown estimate argument " + arg);
            }
        }
        if (model_path.empty()) throw std::runtime_error("estimate requires --gguf <path>");
        if (!json_path.empty()) {
            std::error_code ec;
            const auto output = std::filesystem::path(std::u8string(json_path.begin(), json_path.end()));
            const auto model_file = std::filesystem::path(std::u8string(model_path.begin(), model_path.end()));
            const auto profile_file = std::filesystem::path(std::u8string(profile_path.begin(), profile_path.end()));
            if (std::filesystem::equivalent(output, model_file, ec) ||
                (!profile_path.empty() && std::filesystem::equivalent(output, profile_file, ec))) {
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
        const auto estimate = estimate_model(model, context, profile, kv_type, vram_reserve_mb, ram_reserve_mb);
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

} // namespace

static int run_main(int argc, char** argv) {
    using inferpeak::BackendKind;
    using inferpeak::SuiteKind;
    if (argc > 1 && std::string_view(argv[1]) == "estimate") return run_estimate(argc, argv);
    inferpeak::RunOptions opts;
    if (!parse_args(argc, argv, opts)) {
        return (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) ? 0 : 1;
    }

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

    if (opts.run_cuda) {
#ifdef INFERPEAK_HAS_CUDA
        auto devs = inferpeak::discover_cuda_devices();
        for (const auto& d : devs) {
            if (opts.device_index < 0 || d.index == opts.device_index) report.devices.push_back(d);
        }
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

    if (!opts.profile_dir.empty()) {
        if (report.devices.empty()) {
            std::cerr << "No device available for the selected profile backend\n";
            return 2;
        }
        if (report.devices.size() != 1) {
            std::cerr << "--profile-dir needs one device; select it with "
                      << (opts.run_vulkan ? "--vulkan-device" : "--device") << " <index>\n";
            return 2;
        }
        opts.device_index = report.devices.front().index;
        if (opts.run_vulkan) opts.vulkan_device_filter = opts.device_index;
    }

    if (opts.calibration_only && !opts.out_profile.empty()) {
        const auto candidate = std::find_if(report.devices.begin(), report.devices.end(), [&](const auto& d) {
            return opts.device_index < 0 || !opts.run_cuda || d.backend == BackendKind::Cuda ||
                   (d.backend == BackendKind::Vulkan && opts.vulkan_device_filter >= 0);
        });
        if (candidate == report.devices.end()) {
            std::cerr << "No device available for the selected profile\n";
            return 2;
        }
        const auto selected = *candidate;
        report.devices = {selected};
        opts.run_cuda = selected.backend == BackendKind::Cuda;
        opts.run_vulkan = selected.backend == BackendKind::Vulkan;
        opts.run_cpu = selected.backend == BackendKind::Cpu;
        opts.device_index = selected.index;
        opts.vulkan_device_filter = selected.index;
    }

    if (!opts.out_profile.empty() && opts.run_vulkan) {
        for (const auto& device : report.devices) {
            if (device.backend != BackendKind::Vulkan) continue;
            std::cout << "Vulkan benchmark adapter [vulkan:" << device.index << "] " << device.name
                      << " (" << device.vendor << "), UUID " << device.device_uuid << '\n';
        }
        const auto* driver_files = std::getenv("VK_DRIVER_FILES");
        if (!driver_files || !*driver_files) {
            std::cout << "To restrict Vulkan to NVIDIA on a multi-GPU system, set VK_DRIVER_FILES to "
                         "the absolute path to nv-vk64.json before launch. Vulkan and CUDA indices can differ.\n";
        }
        std::cout << std::flush;
    }

    const auto nvml_device = std::find_if(report.devices.begin(), report.devices.end(), [&](const auto& d) {
        // CUDA and Vulkan ordinals can differ, even for the same physical GPU.
        if (opts.device_index >= 0 && opts.run_cuda && d.backend != BackendKind::Cuda) return false;
        return d.vendor == "NVIDIA" && !d.pci_bus_id.empty();
    });
    inferpeak::NvmlSession nvml(nvml_device != report.devices.end() ? nvml_device->pci_bus_id : "");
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

    uint64_t max_l2 = 0;
    for (const auto& d : report.devices) {
        max_l2 = std::max(max_l2, d.l2_cache_bytes);
    }
    report.methodology.device_l2_bytes = max_l2;
    report.methodology.l2_flush_buffer_bytes = std::max<uint64_t>(max_l2 * 2ULL, 64ULL * 1024ULL * 1024ULL);
    report.methodology.warmup_iters = opts.warmup_iters;
    report.methodology.measured_iters = opts.measured_iters;

    if (opts.calibration_only) {
        report.methodology.l2_flush_enabled = false;
        report.methodology.l2_flush_buffer_bytes = 0;
    }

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

    auto record_missing = [&](BackendKind backend, int index, const char* suite, const char* reason,
                              bool expected_skip, bool failed = false) {
        inferpeak::BenchmarkEntry entry;
        entry.id = std::string(inferpeak::to_string(backend)) + std::to_string(index) + "." + suite + ".unavailable";
        entry.suite = suite;
        entry.name = std::string(suite) + " probes unavailable";
        entry.backend = backend;
        entry.device_index = index;
        entry.status = failed || !expected_skip ? "fail" : "skip";
        entry.notes = reason;
        entry.expected_skip = expected_skip;
        report.benchmarks.push_back(std::move(entry));
    };
    const bool multiple_backends = opts.run_cuda + opts.run_vulkan + opts.run_cpu > 1;
    const auto check_backend = [&](bool enabled, BackendKind backend, int selected_index) {
        if (!enabled) return;
        bool found_device = false;
        for (const auto& d : report.devices) {
            if (d.backend != backend) continue;
            found_device = true;
            const auto check_suite = [&](bool requested, SuiteKind suite) {
                if (!requested) return;
                const auto name = inferpeak::to_string(suite);
                const bool recorded = std::any_of(report.benchmarks.begin(), report.benchmarks.end(), [&](const auto& e) {
                    return e.backend == backend && e.device_index == d.index && (e.suite == name || e.suite == "setup");
                });
                if (recorded) return;
                const bool unsupported = suite == SuiteKind::Llm && backend != BackendKind::Cuda;
                record_missing(backend, d.index, name,
                               unsupported ? "LLM probes require the CUDA backend" : "No probe could run on this device",
                               unsupported);
            };
            check_suite(opts.suite_transfer, SuiteKind::Transfer);
            check_suite(opts.suite_cache, SuiteKind::Cache);
            check_suite(opts.suite_launch, SuiteKind::Launch);
            check_suite(opts.suite_gemm, SuiteKind::Gemm);
            check_suite(opts.suite_gemm, SuiteKind::Gemv);
            check_suite(opts.suite_context, SuiteKind::Context);
            check_suite(opts.suite_llm, SuiteKind::Llm);
        }
        if (!found_device) {
            record_missing(backend, std::max(0, selected_index), "setup",
                           selected_index >= 0 ? "Requested device is unavailable" : "No device available for this backend",
                           selected_index < 0 && multiple_backends, selected_index >= 0);
        }
    };
    check_backend(opts.run_cuda, BackendKind::Cuda, opts.device_index);
    check_backend(opts.run_vulkan, BackendKind::Vulkan, opts.vulkan_device_filter);
    check_backend(opts.run_cpu, BackendKind::Cpu, -1);
    if (!opts.out_profile.empty() || (opts.calibration_only && opts.run_cpu)) {
        if (!opts.run_cpu) report.methodology.timer_backend = "hybrid";
        if (std::none_of(report.devices.begin(), report.devices.end(), [](const auto& d) {
                return d.backend == BackendKind::Cpu;
            })) {
            report.devices.push_back(inferpeak::discover_cpu_devices(report.host).front());
        }
        inferpeak::run_cpu_profile_benchmarks(report.host, report);
    }

    const auto* profile_device = opts.out_profile.empty() ? nullptr : inferpeak::select_profile_device(report, opts);
    if (!opts.mmq_measurements_file.empty()) {
        if (!profile_device || profile_device->backend != BackendKind::Cuda) {
            std::cerr << "No benchmarked CUDA device available for MMQ profile export\n";
            return 2;
        }
        inferpeak::RunReport offline;
        std::string error;
        if (!inferpeak::load_bench_report_v1_file(opts.mmq_measurements_file, offline, error)) {
            std::cerr << "Cannot import MMQ measurements: " << error << '\n';
            return 2;
        }
        if (!inferpeak::import_mmq_measurements(report, *profile_device, offline)) {
            std::cerr << "No compatible production MMQ timings for the selected CUDA device\n";
            return 2;
        }
    }

    for (auto& entry : report.benchmarks) {
        if (entry.status == "pass" && !inferpeak::has_valid_measurement(entry)) {
            entry.status = "fail";
            entry.notes = "Probe did not produce valid timing samples";
            entry.timing.reset();
            entry.metrics = {};
        } else if (entry.status == "skip" && !inferpeak::is_expected_skip(entry)) {
            entry.status = "fail";
        }
    }
    if (opts.run_storage_probe) {
        std::cout << "Running storage probe";
        if (!opts.storage_probe_dir.empty()) std::cout << " in " << opts.storage_probe_dir;
        std::cout << "...\n";
        try {
            report.storage = inferpeak::run_storage_probe(opts.storage_probe_dir);
            if (report.storage->rand4k_read_us) {
                std::cout << "Storage: 4k read " << *report.storage->rand4k_read_us
                          << " us, 64k " << (report.storage->concurrent_read_64k_gbps.value_or(0.0))
                          << " GB/s, 256k " << (report.storage->concurrent_read_256k_gbps.value_or(0.0))
                          << " GB/s\n";
            }
        } catch (const std::exception& ex) {
            std::cerr << "Storage probe failed: " << ex.what() << "\n";
        }
    }
    const bool has_measurements = std::any_of(report.benchmarks.begin(), report.benchmarks.end(),
                                              inferpeak::has_valid_measurement);
    const bool run_succeeded = inferpeak::benchmark_run_succeeded(report);
    inferpeak::resolve_calibration(report);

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
    if (!has_measurements) {
        std::cerr << "No valid benchmark measurements were produced\n";
        return 2;
    }
    if (!opts.out_profile.empty() && run_succeeded) {
        if (!profile_device) {
            std::cerr << "No benchmarked device available for profile export\n";
            return 2;
        }
        const auto& profile = report.device_profiles.at(profile_device - report.devices.data());
        if (!write_text_file(opts.out_profile, inferpeak::render_device_profile_v1_json(profile))) {
            std::cerr << "Failed to write device profile to " << opts.out_profile << "\n";
            return 2;
        }
        std::cout << "Wrote device profile for " << profile.device_name << " ["
                  << inferpeak::to_string(profile.backend) << ':' << profile.device_index << "] to "
                  << opts.out_profile << "\n";
    }
    return run_succeeded ? 0 : 2;
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
    std::vector<std::string> utf8;
    utf8.reserve(argc);
    for (int i = 0; i < argc; ++i) {
        const int size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, argv[i], -1, nullptr, 0, nullptr, nullptr);
        if (!size) return 2;
        auto& argument = utf8.emplace_back(static_cast<size_t>(size), '\0');
        if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, argv[i], -1, argument.data(), size, nullptr, nullptr)) {
            return 2;
        }
    }
    std::vector<char*> args;
    args.reserve(utf8.size());
    for (auto& argument : utf8) args.push_back(argument.data());
    return run_main(argc, args.data());
}
#else
int main(int argc, char** argv) { return run_main(argc, argv); }
#endif
