#include "inferpeak/diff.hpp"
#include "inferpeak/report.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <type_traits>
#include <unordered_map>
#include <variant>

namespace inferpeak {
namespace {

struct JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::map<std::string, JsonValue>;

struct JsonValue {
    using Storage = std::variant<std::nullptr_t, bool, double, std::string, JsonArray, JsonObject>;
    Storage data{nullptr};

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool() const { return std::holds_alternative<bool>(data); }
    bool is_num() const { return std::holds_alternative<double>(data); }
    bool is_str() const { return std::holds_alternative<std::string>(data); }
    bool is_arr() const { return std::holds_alternative<JsonArray>(data); }
    bool is_obj() const { return std::holds_alternative<JsonObject>(data); }

    const JsonValue* get(const std::string& k) const {
        if (!is_obj()) return nullptr;
        const auto& obj = std::get<JsonObject>(data);
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }

    std::string str(const std::string& def = "") const {
        return is_str() ? std::get<std::string>(data) : def;
    }
    double num(double def = 0.0) const {
        return is_num() ? std::get<double>(data) : def;
    }
    bool boolean(bool def = false) const {
        return is_bool() ? std::get<bool>(data) : def;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    bool parse(JsonValue& out, std::string& err) {
        skip_ws();
        if (!parse_value(out, err)) return false;
        skip_ws();
        if (pos_ != s_.size()) {
            err = "trailing bytes after JSON root at offset " + std::to_string(pos_);
            return false;
        }
        return true;
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
    }

    bool parse_value(JsonValue& out, std::string& err) {
        skip_ws();
        if (pos_ >= s_.size()) {
            err = "unexpected EOF in JSON";
            return false;
        }
        char c = s_[pos_];
        if (c == '{') return parse_object(out, err);
        if (c == '[') return parse_array(out, err);
        if (c == '"') {
            std::string str;
            if (!parse_string(str, err)) return false;
            out.data = std::move(str);
            return true;
        }
        if (c == 't') {
            if (s_.compare(pos_, 4, "true") == 0) {
                pos_ += 4;
                out.data = true;
                return true;
            }
            err = "invalid literal at offset " + std::to_string(pos_);
            return false;
        }
        if (c == 'f') {
            if (s_.compare(pos_, 5, "false") == 0) {
                pos_ += 5;
                out.data = false;
                return true;
            }
            err = "invalid literal at offset " + std::to_string(pos_);
            return false;
        }
        if (c == 'n') {
            if (s_.compare(pos_, 4, "null") == 0) {
                pos_ += 4;
                out.data = nullptr;
                return true;
            }
            err = "invalid literal at offset " + std::to_string(pos_);
            return false;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number(out, err);
        }
        err = std::string("unexpected char '") + c + "' at offset " + std::to_string(pos_);
        return false;
    }

    bool parse_string(std::string& out, std::string& err) {
        if (s_[pos_] != '"') {
            err = "expected '\"'";
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) {
                    err = "unterminated escape sequence";
                    return false;
                }
                char esc = s_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) {
                            err = "truncated unicode escape";
                            return false;
                        }
                        unsigned int cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<unsigned int>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned int>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned int>(h - 'A' + 10);
                            else {
                                err = "invalid hex in \\u escape";
                                return false;
                            }
                        }
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default:
                        err = std::string("unknown escape \\") + esc;
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated string literal";
        return false;
    }

    bool parse_number(JsonValue& out, std::string& err) {
        size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            err = "invalid number at offset " + std::to_string(start);
            return false;
        }
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                err = "invalid fraction in number at offset " + std::to_string(start);
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                err = "invalid exponent in number at offset " + std::to_string(start);
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        std::string num_str = s_.substr(start, pos_ - start);
        char* endp = nullptr;
        double val = std::strtod(num_str.c_str(), &endp);
        if (endp == num_str.c_str()) {
            err = "failed parsing number: " + num_str;
            return false;
        }
        out.data = val;
        return true;
    }

    bool parse_array(JsonValue& out, std::string& err) {
        ++pos_; // skip '['
        JsonArray arr;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            out.data = std::move(arr);
            return true;
        }
        while (true) {
            JsonValue elem;
            if (!parse_value(elem, err)) return false;
            arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= s_.size()) {
                err = "unterminated array";
                return false;
            }
            if (s_[pos_] == ']') {
                ++pos_;
                out.data = std::move(arr);
                return true;
            }
            if (s_[pos_] != ',') {
                err = "expected ',' or ']' in array at offset " + std::to_string(pos_);
                return false;
            }
            ++pos_;
        }
    }

    bool parse_object(JsonValue& out, std::string& err) {
        ++pos_; // skip '{'
        JsonObject obj;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            out.data = std::move(obj);
            return true;
        }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') {
                err = "expected ':' after key at offset " + std::to_string(pos_);
                return false;
            }
            ++pos_;
            JsonValue val;
            if (!parse_value(val, err)) return false;
            obj[std::move(key)] = std::move(val);
            skip_ws();
            if (pos_ >= s_.size()) {
                err = "unterminated object";
                return false;
            }
            if (s_[pos_] == '}') {
                ++pos_;
                out.data = std::move(obj);
                return true;
            }
            if (s_[pos_] != ',') {
                err = "expected ',' or '}' in object at offset " + std::to_string(pos_);
                return false;
            }
            ++pos_;
        }
    }
};

BackendKind parse_backend(const std::string& s) {
    if (s == "cuda") return BackendKind::Cuda;
    if (s == "vulkan") return BackendKind::Vulkan;
    return BackendKind::Cpu;
}

std::optional<BottleneckKind> parse_bottleneck(const std::string& s) {
    if (s == "compute_bound") return BottleneckKind::ComputeBound;
    if (s == "bandwidth_bound") return BottleneckKind::BandwidthBound;
    if (s == "launch_bound") return BottleneckKind::LaunchBound;
    if (s == "balanced") return BottleneckKind::Balanced;
    return std::nullopt;
}

std::string pad_r(const std::string& s, size_t w) {
    if (s.size() >= w) return s.substr(0, w);
    return s + std::string(w - s.size(), ' ');
}

std::string pad_l(const std::string& s, size_t w) {
    if (s.size() >= w) return s.substr(0, w);
    return std::string(w - s.size(), ' ') + s;
}

std::string fmt_d(const std::optional<double>& v, int p = 2, const std::string& dash = "-") {
    if (!v.has_value() || !std::isfinite(*v)) return dash;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(p) << *v;
    return oss.str();
}

} // namespace

bool load_bench_report_v1_json(const std::string& json_text, RunReport& out, std::string& err) {
    JsonParser parser(json_text);
    JsonValue root;
    if (!parser.parse(root, err)) return false;
    if (!root.is_obj()) {
        err = "JSON root is not an object";
        return false;
    }

    const JsonValue* sv = root.get("schema_version");
    if (!sv || sv->str() != "bench_report.v1") {
        err = "missing or unsupported schema_version (expected bench_report.v1)";
        return false;
    }

    out = RunReport{};
    if (auto* g = root.get("generated_at")) out.generated_at = g->str();
    if (auto* t = root.get("tool")) {
        if (auto* cmd = t->get("command")) out.command_line = cmd->str();
    }

    if (auto* hw = root.get("hardware")) {
        if (auto* host = hw->get("host")) {
            if (auto* os = host->get("os")) out.host.os = os->str();
            if (auto* ar = host->get("arch")) out.host.arch = ar->str();
            if (auto* cm = host->get("cpu_model")) out.host.cpu_model = cm->str();
            if (auto* cc = host->get("cpu_cores")) out.host.cpu_cores = static_cast<int>(cc->num(1));
            if (auto* rm = host->get("ram_mb")) out.host.ram_mb = rm->num(0.0);
        }
        if (auto* devs = hw->get("devices"); devs && devs->is_arr()) {
            for (const auto& dv : std::get<JsonArray>(devs->data)) {
                DeviceInfo d;
                if (auto* v = dv.get("index")) d.index = static_cast<int>(v->num(0));
                if (auto* v = dv.get("device_uuid")) d.device_uuid = v->str();
                if (auto* v = dv.get("name")) d.name = v->str();
                if (auto* v = dv.get("backend")) d.backend = parse_backend(v->str());
                if (auto* v = dv.get("vendor")) d.vendor = v->str();
                if (auto* v = dv.get("driver_version")) d.driver_version = v->str();
                if (auto* v = dv.get("runtime_version")) d.runtime_version = v->str();
                if (auto* v = dv.get("compute_capability")) d.compute_capability = v->str();
                if (auto* v = dv.get("l2_cache_bytes")) d.l2_cache_bytes = static_cast<uint64_t>(v->num(0));
                if (auto* v = dv.get("vram_total_mb")) d.vram_total_mb = v->num(0);
                if (auto* v = dv.get("sm_count")) d.sm_count = static_cast<int>(v->num(0));
                if (auto* v = dv.get("subgroup_size")) d.subgroup_size = static_cast<int>(v->num(0));
                if (auto* v = dv.get("cooperative_matrix")) d.cooperative_matrix = v->boolean(false);
                if (auto* v = dv.get("vk_supports_int_dot")) d.vk_supports_int_dot = v->boolean(false);
                if (auto* v = dv.get("peak_tflops_fp16")) d.peak_tflops_fp16 = v->num(0);
                if (auto* v = dv.get("peak_bandwidth_gbps")) d.peak_bandwidth_gbps = v->num(0);
                out.devices.push_back(std::move(d));
            }
        }
    }

    if (auto* bms = root.get("benchmarks"); bms && bms->is_arr()) {
        for (const auto& bv : std::get<JsonArray>(bms->data)) {
            BenchmarkEntry e;
            if (auto* v = bv.get("id")) e.id = v->str();
            if (auto* v = bv.get("suite")) e.suite = v->str();
            if (auto* v = bv.get("name")) e.name = v->str();
            if (auto* v = bv.get("backend")) e.backend = parse_backend(v->str());
            if (auto* v = bv.get("device_index")) e.device_index = static_cast<int>(v->num(0));
            if (auto* v = bv.get("dtype")) e.dtype = v->str();
            if (auto* v = bv.get("status")) e.status = v->str("pass");
            if (auto* v = bv.get("notes")) e.notes = v->str();
            if (auto* v = bv.get("expected_skip")) e.expected_skip = v->boolean();
            if (auto* v = bv.get("skip_reason")) e.skip_reason = v->str();
            if (auto* sh = bv.get("shape"); sh && sh->is_obj()) {
                for (const auto& [sk, sv2] : std::get<JsonObject>(sh->data)) {
                    if (sv2.is_num()) e.shape[sk] = static_cast<int64_t>(sv2.num());
                }
            }
            if (auto* tm = bv.get("timing"); tm && tm->is_obj()) {
                TimingStats ts;
                if (auto* v = tm->get("unit")) ts.unit = v->str("us");
                if (auto* v = tm->get("samples_count")) ts.samples_count = static_cast<int>(v->num(1));
                if (auto* v = tm->get("median")) ts.median = v->num();
                if (auto* v = tm->get("iqr")) ts.iqr = v->num();
                if (auto* v = tm->get("p95")) ts.p95 = v->num();
                if (auto* v = tm->get("p99")) ts.p99 = v->num();
                if (auto* v = tm->get("mean")) ts.mean = v->num();
                if (auto* v = tm->get("min")) ts.min = v->num();
                if (auto* v = tm->get("max")) ts.max = v->num();
                if (auto* v = tm->get("std")) ts.std = v->num();
                e.timing = ts;
            }
            if (auto* mt = bv.get("metrics"); mt && mt->is_obj()) {
                if (auto* v = mt->get("compute_path"); v && v->is_str()) e.metrics.extra_strings["compute_path"] = v->str();
                if (auto* v = mt->get("probe"); v && v->is_str()) e.metrics.extra_strings["probe"] = v->str();
                if (auto* v = mt->get("achieved_tflops"); v && v->is_num()) e.metrics.achieved_tflops = v->num();
                if (auto* v = mt->get("achieved_bandwidth_gbps"); v && v->is_num()) e.metrics.achieved_bandwidth_gbps = v->num();
                if (auto* v = mt->get("theoretical_ceiling_pct"); v && v->is_num()) e.metrics.theoretical_ceiling_pct = v->num();
                if (auto* v = mt->get("arithmetic_intensity_flops_per_byte"); v && v->is_num()) e.metrics.arithmetic_intensity_flops_per_byte = v->num();
                if (auto* v = mt->get("decode_tok_per_s"); v && v->is_num()) e.metrics.decode_tok_per_s = v->num();
                if (auto* v = mt->get("speedup_vs_baseline"); v && v->is_num()) e.metrics.speedup_vs_baseline = v->num();
                if (auto* v = mt->get("bottleneck"); v && v->is_str()) e.metrics.bottleneck = parse_bottleneck(v->str());
            }
            out.benchmarks.push_back(std::move(e));
        }
    }
    return true;
}

bool load_bench_report_v1_file(const std::string& path, RunReport& out, std::string& err) {
    std::ifstream ifs(std::filesystem::path(std::u8string(path.begin(), path.end())), std::ios::binary);
    if (!ifs) {
        err = "cannot open JSON file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return load_bench_report_v1_json(oss.str(), out, err);
}

bool load_device_profile_file(const std::string& path, DeviceProfile& out, std::string& err) {
    std::ifstream file(std::filesystem::path(std::u8string(path.begin(), path.end())), std::ios::binary);
    if (!file) {
        err = "cannot open device profile: " + path;
        return false;
    }
    std::ostringstream contents;
    contents << file.rdbuf();
    const auto json = contents.str();
    JsonValue root;
    if (!JsonParser(json).parse(root, err)) return false;
    if (const auto* version = root.get("schema_version"); !version || version->str() != "device_profile.v1") {
        err = "expected device_profile.v1";
        return false;
    }
    auto read = [&](const char* key, auto& dest, bool required = true) {
        const auto* value = root.get(key);
        if (!value && !required) return true;
        using T = std::decay_t<decltype(dest)>;
        if (value) {
            if constexpr (std::is_same_v<T, std::string>) {
                if (value->is_str()) { dest = value->str(); return true; }
            } else if constexpr (std::is_same_v<T, bool>) {
                if (value->is_bool()) { dest = value->boolean(); return true; }
            } else if (value->is_num()) {
                const double num = value->num();
                if (std::isfinite(num) && num >= 0.0) {
                    if constexpr (std::is_floating_point_v<T>) {
                        dest = num;
                        return true;
                    } else if (num == std::floor(num) && num < std::ldexp(1.0, std::numeric_limits<T>::digits)) {
                        dest = static_cast<T>(num);
                        return true;
                    }
                }
            }
        }
        err = std::string("invalid or missing device profile field ") + key;
        return false;
    };
    DeviceProfile p;
    std::string backend;
    if (!read("backend", backend) || (backend != "cuda" && backend != "vulkan" && backend != "cpu")) {
        err = "invalid device profile backend";
        return false;
    }
    p.backend = parse_backend(backend);
    if (!read("generated_at", p.generated_at) || !read("device_name", p.device_name) ||
        !read("device_index", p.device_index, false) ||
        !read("device_uuid", p.device_uuid, false) ||
        !read("compute_capability", p.compute_capability) || !read("sm_count", p.sm_count) ||
        !read("vram_total_mb", p.vram_total_mb) || !read("measured_hbm_bw_gbps", p.measured_hbm_bw_gbps) ||
        !read("measured_l2_bw_gbps", p.measured_l2_bw_gbps) || !read("empirical_l1_kb", p.empirical_l1_kb, false) ||
        !read("empirical_l2_bytes", p.empirical_l2_bytes) || !read("reported_l2_bytes", p.reported_l2_bytes) ||
        !read("measured_fp16_tc_tflops", p.measured_fp16_tc_tflops) ||
        !read("measured_int8_tc_tflops", p.measured_int8_tc_tflops) ||
        !read("measured_fp32_tflops", p.measured_fp32_tflops, false) ||
        !read("measured_dp4a_gemv_gbps", p.measured_dp4a_gemv_gbps) ||
        !read("launch_floor_us", p.launch_floor_us) || !read("graph_replay_us", p.graph_replay_us) ||
        !read("recommend_cuda_graph", p.recommend_cuda_graph) || !read("mmq_crossover_m", p.mmq_crossover_m) ||
        !read("preferred_gemv_warps", p.preferred_gemv_warps) ||
        !read("preferred_gemv_rows_per_warp", p.preferred_gemv_rows_per_warp) ||
        !read("preferred_mmq_tile_m", p.preferred_mmq_tile_m, false) ||
        !read("preferred_mmq_tile_n", p.preferred_mmq_tile_n, false) ||
        !read("preferred_vk_gemv_rows", p.preferred_vk_gemv_rows, false) ||
        !read("vk_supports_int_dot", p.vk_supports_int_dot, false) ||
        !read("calibrated", p.calibrated, false) ||
        !read("host_ram_mb", p.host_ram_mb, false) || !read("cpu_ddr_bw_gbps", p.cpu_ddr_bw_gbps, false) ||
        !read("cpu_q4_gemv_gbps", p.cpu_q4_gemv_gbps, false) || !read("pcie_h2d_gbps", p.pcie_h2d_gbps, false) ||
        !read("pcie_d2h_gbps", p.pcie_d2h_gbps, false) || !read("pcie_latency_us", p.pcie_latency_us, false)) return false;
    out = std::move(p);
    return true;
}

DiffReport compute_report_diff(const RunReport& base, const RunReport& target, double threshold_pct) {
    DiffReport diff;
    diff.base_label = base.generated_at.empty() ? "baseline" : base.generated_at;
    diff.target_label = target.generated_at.empty() ? "current" : target.generated_at;

    std::unordered_map<std::string, const BenchmarkEntry*> base_map;
    for (const auto& b : base.benchmarks) {
        if (b.status != "skip") base_map[b.id] = &b;
    }

    std::unordered_map<std::string, bool> seen_base;
    double log_speedup_sum = 0.0;
    int speedup_n = 0;

    for (const auto& t : target.benchmarks) {
        if (t.status == "skip") continue;
        DiffRow r;
        r.id = t.id;
        r.device_tag = std::string(to_string(t.backend)) + ":" + std::to_string(t.device_index);
        r.suite = t.suite;
        r.name = t.name;
        r.dtype = t.dtype;
        if (t.timing) r.target_median_us = t.timing->median;
        r.target_bw_gbps = t.metrics.achieved_bandwidth_gbps;
        r.target_tflops = t.metrics.achieved_tflops;
        r.target_bottleneck = t.metrics.bottleneck ? to_display(*t.metrics.bottleneck) : "-";

        auto it = base_map.find(t.id);
        if (it == base_map.end()) {
            r.status = "added";
            r.bottleneck_shift = "-";
            ++diff.added_count;
            diff.rows.push_back(std::move(r));
            continue;
        }

        const BenchmarkEntry* b = it->second;
        seen_base[b->id] = true;
        if (b->timing) r.base_median_us = b->timing->median;
        r.base_bw_gbps = b->metrics.achieved_bandwidth_gbps;
        r.base_tflops = b->metrics.achieved_tflops;
        r.base_bottleneck = b->metrics.bottleneck ? to_display(*b->metrics.bottleneck) : "-";

        if (r.base_bottleneck != r.target_bottleneck && r.base_bottleneck != "-" && r.target_bottleneck != "-") {
            r.bottleneck_shift = r.base_bottleneck + " -> " + r.target_bottleneck;
        } else {
            r.bottleneck_shift = "-";
        }

        if (r.base_median_us && r.target_median_us && *r.base_median_us > 0.0 && *r.target_median_us > 0.0) {
            double pct = ((*r.target_median_us - *r.base_median_us) / *r.base_median_us) * 100.0;
            double sp = *r.base_median_us / *r.target_median_us;
            r.delta_pct = pct;
            r.speedup = sp;
            log_speedup_sum += std::log(sp);
            ++speedup_n;
            if (pct <= -threshold_pct) {
                r.status = "improved";
                ++diff.improved_count;
            } else if (pct >= threshold_pct) {
                r.status = "regressed";
                ++diff.regressed_count;
            } else {
                r.status = "neutral";
                ++diff.neutral_count;
            }
        } else {
            r.status = "neutral";
            ++diff.neutral_count;
        }
        diff.rows.push_back(std::move(r));
    }

    for (const auto& b : base.benchmarks) {
        if (b.status == "skip" || seen_base.count(b.id)) continue;
        DiffRow r;
        r.id = b.id;
        r.device_tag = std::string(to_string(b.backend)) + ":" + std::to_string(b.device_index);
        r.suite = b.suite;
        r.name = b.name;
        r.dtype = b.dtype;
        if (b.timing) r.base_median_us = b.timing->median;
        r.base_bw_gbps = b.metrics.achieved_bandwidth_gbps;
        r.base_tflops = b.metrics.achieved_tflops;
        r.base_bottleneck = b.metrics.bottleneck ? to_display(*b.metrics.bottleneck) : "-";
        r.target_bottleneck = "-";
        r.bottleneck_shift = "-";
        r.status = "removed";
        ++diff.removed_count;
        diff.rows.push_back(std::move(r));
    }

    if (speedup_n > 0) {
        diff.geomean_speedup = std::exp(log_speedup_sum / static_cast<double>(speedup_n));
    }
    return diff;
}

void print_diff_terminal(const DiffReport& diff, std::ostream& out) {
    out << "\n================================================================================\n";
    out << "inferpeak Delta Comparison (" << diff.base_label << " -> " << diff.target_label << ")\n";
    out << "================================================================================\n";
    out << "Matched/Delta summary: improved=" << diff.improved_count
        << " | regressed=" << diff.regressed_count
        << " | neutral=" << diff.neutral_count
        << " | added=" << diff.added_count
        << " | removed=" << diff.removed_count
        << " | geomean speedup=" << std::fixed << std::setprecision(3) << diff.geomean_speedup << "x\n\n";

    out << pad_r("Backend", 9) << " "
        << pad_r("Suite", 9) << " "
        << pad_r("Case", 32) << " "
        << pad_l("Base(us)", 10) << " "
        << pad_l("Curr(us)", 10) << " "
        << pad_l("Delta%", 8) << " "
        << pad_l("Speedup", 8) << " "
        << pad_r("Status", 10) << " "
        << "Bottleneck Shift\n";
    out << std::string(122, '-') << "\n";

    for (const auto& r : diff.rows) {
        std::string delta_s = r.delta_pct ? (( *r.delta_pct >= 0.0 ? "+" : "" ) + fmt_d(r.delta_pct, 1) + "%") : "-";
        std::string sp_s = r.speedup ? (fmt_d(r.speedup, 2) + "x") : "-";
        out << pad_r(r.device_tag, 9) << " "
            << pad_r(r.suite, 9) << " "
            << pad_r(r.name, 32) << " "
            << pad_l(fmt_d(r.base_median_us, 2), 10) << " "
            << pad_l(fmt_d(r.target_median_us, 2), 10) << " "
            << pad_l(delta_s, 8) << " "
            << pad_l(sp_s, 8) << " "
            << pad_r(r.status, 10) << " "
            << r.bottleneck_shift << "\n";
    }
}

std::string render_diff_markdown(const DiffReport& diff) {
    std::ostringstream oss;
    oss << "## Delta Comparison (`" << diff.base_label << "` -> `" << diff.target_label << "`)\n\n";
    oss << "- Improved: **" << diff.improved_count << "**, Regressed: **" << diff.regressed_count
        << "**, Neutral: **" << diff.neutral_count << "**, Added: **" << diff.added_count
        << "**, Removed: **" << diff.removed_count << "**, Geomean Speedup: **"
        << std::fixed << std::setprecision(3) << diff.geomean_speedup << "x**\n\n";
    oss << "| Device | Suite | Case | Base (us) | Curr (us) | Delta % | Speedup | Status | Bottleneck Shift |\n";
    oss << "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |\n";
    for (const auto& r : diff.rows) {
        std::string delta_s = r.delta_pct ? ((*r.delta_pct >= 0.0 ? "+" : "") + fmt_d(r.delta_pct, 1) + "%") : "-";
        std::string sp_s = r.speedup ? (fmt_d(r.speedup, 2) + "x") : "-";
        oss << "| " << r.device_tag << " | " << r.suite << " | " << r.name
            << " | " << fmt_d(r.base_median_us, 2)
            << " | " << fmt_d(r.target_median_us, 2)
            << " | " << delta_s
            << " | " << sp_s
            << " | " << r.status
            << " | " << r.bottleneck_shift << " |\n";
    }
    return oss.str();
}

} // namespace inferpeak
