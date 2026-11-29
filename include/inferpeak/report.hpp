#pragma once

#include "inferpeak/common.hpp"
#include "inferpeak/diff.hpp"
#include <ostream>
#include <string>

namespace inferpeak {

bool has_valid_measurement(const BenchmarkEntry& entry);
bool is_expected_skip(const BenchmarkEntry& entry);
bool benchmark_run_succeeded(const RunReport& report);

inline constexpr uint64_t kVulkanSmallTransferBytes = 4 * 1024;
inline constexpr uint64_t kVulkanBulkTransferBytes = 64 * 1024 * 1024;
void resolve_calibration(RunReport& report);

struct GgufMeta;
struct ModelEstimate;

const BenchmarkEntry* select_calibration_winner(const RunReport& report, const DeviceInfo& device,
                                                std::string_view probe);
const DeviceInfo* select_profile_device(const RunReport& report, const RunOptions& options);
bool import_mmq_measurements(RunReport& report, const DeviceInfo& target, const RunReport& offline);
DeviceProfile make_device_profile(const RunReport& report, const DeviceInfo& device);
std::string render_device_profile_v1_json(const DeviceProfile& profile);
bool load_device_profile_file(const std::string& path, DeviceProfile& out, std::string& err);
void print_model_estimate(const GgufMeta& model, const DeviceProfile& profile,
                          const ModelEstimate& estimate, std::ostream& out);
std::string render_model_estimate_json(const GgufMeta& model, const DeviceProfile& profile,
                                       const ModelEstimate& estimate);

// Print concise device inventory, ASCII Roofline & bottleneck diagnosis table to stream.
void print_terminal_report(const RunReport& report, std::ostream& out);

// Render Markdown summary tables.
std::string render_markdown_report(const RunReport& report);

// Render bench_report.v1.json compliant JSON.
std::string render_bench_report_v1_json(const RunReport& report);

// Render self-contained offline interactive HTML report with inline SVG/Canvas plots.
std::string render_html_report(const RunReport& report, const DiffReport* opt_diff = nullptr);

} // namespace inferpeak
