#pragma once

#include "inferpeak/common.hpp"
#include <ostream>
#include <string>
#include <vector>

namespace inferpeak {

struct DiffRow {
    std::string id;
    std::string device_tag;
    std::string suite;
    std::string name;
    std::string dtype;
    std::optional<double> base_median_us;
    std::optional<double> target_median_us;
    std::optional<double> delta_pct;
    std::optional<double> speedup;
    std::optional<double> base_bw_gbps;
    std::optional<double> target_bw_gbps;
    std::optional<double> base_tflops;
    std::optional<double> target_tflops;
    std::string base_bottleneck;
    std::string target_bottleneck;
    std::string bottleneck_shift;
    std::string status; // improved | regressed | neutral | added | removed | ambiguous | unavailable
};

struct DiffReport {
    std::string base_label;
    std::string target_label;
    std::vector<DiffRow> rows;
    int improved_count = 0;
    int regressed_count = 0;
    int neutral_count = 0;
    int added_count = 0;
    int removed_count = 0;
    int ambiguous_count = 0;
    int unavailable_count = 0;
    std::optional<double> geomean_speedup;
};

// Parse a bench_report.v1.json file back into a RunReport.
bool load_bench_report_v1_json(const std::string& json_text, RunReport& out, std::string& err);
bool load_bench_report_v1_file(const std::string& path, RunReport& out, std::string& err);

// Compare baseline and target reports.
DiffReport compute_report_diff(const RunReport& base, const RunReport& target, double threshold_pct = 2.0);

void print_diff_terminal(const DiffReport& diff, std::ostream& out);
std::string render_diff_markdown(const DiffReport& diff);

} // namespace inferpeak
