#include "inferpeak/diff.hpp"
#include "calibration.hpp"
#include "report_format.hpp"
#include "inferpeak/report.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <type_traits>
#include <variant>

namespace inferpeak {
namespace {

struct JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::map<std::string, JsonValue>;

struct JsonNumber {
    std::string token;
    double value;
};

struct JsonValue {
    using Storage = std::variant<std::nullptr_t, bool, JsonNumber, std::string, JsonArray, JsonObject>;
    Storage data{nullptr};

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool() const { return std::holds_alternative<bool>(data); }
    bool is_num() const { return std::holds_alternative<JsonNumber>(data); }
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
        return is_num() ? std::get<JsonNumber>(data).value : def;
    }
    template <typename T>
    bool integer(T& dest, T minimum = 0) const {
        if (!is_num()) return false;
        const auto& token = std::get<JsonNumber>(data).token;
        const auto* end = token.data() + token.size();
        T value{};
        const auto parsed = std::from_chars(token.data(), end, value);
        if (parsed.ec != std::errc{} || parsed.ptr != end || value < minimum) return false;
        dest = value;
        return true;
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
                if (static_cast<unsigned char>(c) < 0x20) {
                    err = "unescaped control character in JSON string";
                    return false;
                }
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
        if (s_[pos_] == '0') ++pos_;
        else while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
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
        double val = 0.0;
        const auto* end = num_str.data() + num_str.size();
        const auto parsed = std::from_chars(num_str.data(), end, val);
        if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(val)) {
            err = "invalid or out-of-range JSON number at offset " + std::to_string(start);
            return false;
        }
        out.data = JsonNumber{std::move(num_str), val};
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
            if (obj.contains(key)) {
                err = "duplicate JSON key " + key;
                return false;
            }
            obj.emplace(std::move(key), std::move(val));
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

std::optional<BackendKind> parse_backend(const std::string& s) {
    if (s == "cuda") return BackendKind::Cuda;
    if (s == "vulkan") return BackendKind::Vulkan;
    if (s == "cpu") return BackendKind::Cpu;
    if (s == "pytorch") return BackendKind::Pytorch;
    if (s == "triton") return BackendKind::Triton;
    return std::nullopt;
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

    const auto invalid = [&](const std::string& key) {
        err = "invalid benchmark report field " + key;
        return false;
    };
    const auto read = [&](const JsonValue& object, const char* key, auto& dest) {
        const auto* value = object.get(key);
        if (!value) return true;
        using T = std::decay_t<decltype(dest)>;
        if constexpr (std::is_same_v<T, std::string>) {
            if (value->is_str()) { dest = value->str(); return true; }
        } else if constexpr (std::is_same_v<T, bool>) {
            if (value->is_bool()) { dest = value->boolean(); return true; }
        } else if constexpr (std::is_same_v<T, BackendKind>) {
            if (const auto backend = parse_backend(value->str())) { dest = *backend; return true; }
        } else if constexpr (std::is_same_v<T, double> || std::is_same_v<T, std::optional<double>>) {
            if (value->is_num()) { dest = value->num(); return true; }
            if constexpr (std::is_same_v<T, std::optional<double>>) {
                if (value->is_null()) return true;
            }
        } else if (value->integer(dest)) {
            return true;
        }
        return invalid(key);
    };
    const auto read_uuid = [&](const JsonValue& object, std::string& uuid) {
        const auto* value = object.get("device_uuid");
        std::string alias;
        const auto* other = object.get("uuid");
        if (value && !value->is_null() && !read(object, "device_uuid", uuid)) return false;
        if (other && !other->is_null() && !read(object, "uuid", alias)) return false;
        if (!uuid.empty() && !alias.empty() && uuid != alias) return invalid("device_uuid/uuid");
        if (uuid.empty()) uuid = std::move(alias);
        return true;
    };
    RunReport report;
    if (!read(root, "generated_at", report.generated_at)) return false;
    if (const auto* tool = root.get("tool")) {
        if (!tool->is_obj() || !read(*tool, "command", report.command_line)) return invalid("tool.command");
    }

    if (const auto* hw = root.get("hardware")) {
        if (!hw->is_obj()) return invalid("hardware");
        if (const auto* host = hw->get("host")) {
            if (!host->is_obj()) return invalid("hardware.host");
            if (!read(*host, "os", report.host.os) || !read(*host, "arch", report.host.arch) ||
                !read(*host, "cpu_model", report.host.cpu_model) || !read(*host, "cpu_cores", report.host.cpu_cores) ||
                !read(*host, "ram_mb", report.host.ram_mb)) return false;
        }
        if (const auto* devices = hw->get("devices")) {
            if (!devices->is_arr()) return invalid("hardware.devices");
            for (const auto& dv : std::get<JsonArray>(devices->data)) {
                DeviceInfo d;
                if (!dv.is_obj()) return invalid("hardware.devices[]");
                if (!read(dv, "index", d.index) || !read_uuid(dv, d.device_uuid) ||
                    !read(dv, "name", d.name) || !read(dv, "backend", d.backend) ||
                    !read(dv, "vendor", d.vendor) || !read(dv, "pci_bus_id", d.pci_bus_id) ||
                    !read(dv, "driver_version", d.driver_version) || !read(dv, "runtime_version", d.runtime_version) ||
                    !read(dv, "compute_capability", d.compute_capability) ||
                    !read(dv, "l2_cache_bytes", d.l2_cache_bytes) ||
                    !read(dv, "shared_mem_per_sm_bytes", d.shared_mem_per_sm_bytes) ||
                    !read(dv, "l2_size_heuristic", d.l2_size_heuristic) ||
                    !read(dv, "vram_total_mb", d.vram_total_mb) || !read(dv, "sm_count", d.sm_count) ||
                    !read(dv, "subgroup_size", d.subgroup_size) ||
                    !read(dv, "cooperative_matrix", d.cooperative_matrix) ||
                    !read(dv, "vk_supports_int_dot", d.vk_supports_int_dot) ||
                    !read(dv, "rebar_host_visible_vram", d.rebar_host_visible_vram) ||
                    !read(dv, "peak_tflops_fp16", d.peak_tflops_fp16) ||
                    !read(dv, "peak_tflops_fp32", d.peak_tflops_fp32) ||
                    !read(dv, "peak_bandwidth_gbps", d.peak_bandwidth_gbps)) return false;
                report.devices.push_back(std::move(d));
            }
        }
    }

    if (const auto* rows = root.get("benchmarks")) {
        if (!rows->is_arr()) return invalid("benchmarks");
        for (const auto& bv : std::get<JsonArray>(rows->data)) {
            BenchmarkEntry e;
            if (!bv.is_obj()) return invalid("benchmarks[]");
            if (!read(bv, "id", e.id) || !read(bv, "suite", e.suite) || !read(bv, "name", e.name) ||
                !read(bv, "backend", e.backend) || !read(bv, "device_index", e.device_index) ||
                !read_uuid(bv, e.device_uuid) || !read(bv, "dtype", e.dtype) || !read(bv, "status", e.status) ||
                !read(bv, "notes", e.notes) || !read(bv, "expected_skip", e.expected_skip) ||
                !read(bv, "skip_reason", e.skip_reason)) return false;
            if (e.status != "pass" && e.status != "fail" && e.status != "skip") return invalid("status");
            if (e.suite == "mmq" && !bv.get("device_index")) return invalid("benchmarks[].device_index");
            const auto add_tag = [&](const std::string& key, const std::string& value) {
                const auto [it, inserted] = e.metrics.extra_strings.emplace(key, value);
                return inserted || it->second == value || invalid("MMQ " + key);
            };
            if (const auto* shape = bv.get("shape"); shape && !shape->is_null()) {
                if (shape->is_obj()) {
                    for (const auto& [key, field] : std::get<JsonObject>(shape->data)) {
                        int64_t value = 0;
                        if (field.integer(value, std::numeric_limits<int64_t>::min())) {
                            e.shape[key] = value;
                        } else if (e.suite == "mmq" && is_mmq_key(key) && field.is_str()) {
                            if (!add_tag(key, field.str())) return false;
                        } else if (e.suite == "mmq" && key == "l2_resident" && field.is_bool()) {
                            e.shape[key] = field.boolean();
                        } else {
                            return invalid("shape." + key);
                        }
                    }
                } else if (shape->is_arr()) {
                    auto& dimensions = e.shape_dimensions.emplace();
                    for (const auto& dimension : std::get<JsonArray>(shape->data)) {
                        int64_t value = 0;
                        if (!dimension.integer(value)) return invalid("shape[]");
                        dimensions.push_back(value);
                    }
                } else return invalid("shape");
            }
            if (const auto* tm = bv.get("timing"); tm && !tm->is_null()) {
                if (!tm->is_obj()) return invalid("timing");
                auto& ts = e.timing.emplace();
                ts.samples_count = 1;
                if (!read(*tm, "unit", ts.unit) || !read(*tm, "samples_count", ts.samples_count) ||
                    !read(*tm, "median", ts.median) || !read(*tm, "iqr", ts.iqr) || !read(*tm, "p95", ts.p95) ||
                    !read(*tm, "p99", ts.p99) || !read(*tm, "mean", ts.mean) || !read(*tm, "min", ts.min) ||
                    !read(*tm, "max", ts.max) || !read(*tm, "std", ts.std)) return false;
            }
            if (const auto* mt = bv.get("metrics")) {
                if (!mt->is_obj()) return invalid("metrics");
                auto& m = e.metrics;
                if (!read(*mt, "achieved_tflops", m.achieved_tflops) || !read(*mt, "achieved_bandwidth_gbps", m.achieved_bandwidth_gbps) ||
                    !read(*mt, "theoretical_ceiling_pct", m.theoretical_ceiling_pct) ||
                    !read(*mt, "arithmetic_intensity_flops_per_byte", m.arithmetic_intensity_flops_per_byte) ||
                    !read(*mt, "decode_tok_per_s", m.decode_tok_per_s) || !read(*mt, "speedup_vs_baseline", m.speedup_vs_baseline)) return false;
                std::string text;
                if (!read(*mt, "bottleneck", text)) return false;
                m.bottleneck = parse_bottleneck(text);
                if (mt->get("bottleneck") && !m.bottleneck) return invalid("metrics.bottleneck");
                if (!read(*mt, "baseline_id", text)) return false;
                if (mt->get("baseline_id")) m.baseline_id = text;
                for (const auto& [key, value] : std::get<JsonObject>(mt->data)) {
                    if (key == "achieved_tflops" || key == "achieved_bandwidth_gbps" || key == "theoretical_ceiling_pct" ||
                        key == "arithmetic_intensity_flops_per_byte" || key == "decode_tok_per_s" ||
                        key == "speedup_vs_baseline" || key == "bottleneck" || key == "baseline_id") continue;
                    if (key == "compute_path" || key == "implementation" || key == "probe" ||
                        (e.suite == "mmq" && is_mmq_key(key))) {
                        if (!value.is_str() || value.str().empty()) return invalid("metrics." + key);
                        if (!add_tag(key, value.str())) return false;
                    } else if (value.is_str()) {
                        m.extra_strings.emplace(key, value.str());
                    } else if (value.is_num()) {
                        m.extra_numbers.emplace(key, value.num());
                    }
                }
            }
            report.benchmarks.push_back(std::move(e));
        }
    }
    if (const auto* summaries = root.get("roofline_by_device")) {
        if (!summaries->is_arr()) return invalid("roofline_by_device");
        std::set<std::pair<BackendKind, int>> seen;
        for (const auto& summary : std::get<JsonArray>(summaries->data)) {
            if (!summary.is_obj()) return invalid("roofline_by_device[]");
            // Legacy summaries do not encode which L2 size was chosen.
            if (!summary.get("l2_size_source")) continue;
            BackendKind backend = BackendKind::Cpu;
            int index = 0;
            std::string uuid, l2_source;
            if (!summary.get("backend") || !summary.get("device_index") ||
                !read(summary, "backend", backend) || !read(summary, "device_index", index) ||
                !read_uuid(summary, uuid) || !read(summary, "l2_size_source", l2_source)) {
                return invalid("roofline_by_device identity");
            }
            const auto same_slot = [&](const auto& d) { return d.backend == backend && d.index == index; };
            const auto device = std::find_if(report.devices.begin(), report.devices.end(), same_slot);
            if (device == report.devices.end() || device->device_uuid != uuid ||
                std::count_if(device + 1, report.devices.end(), same_slot) || !seen.emplace(backend, index).second) {
                return invalid("roofline_by_device identity");
            }
            if (report.device_profiles.empty()) resolve_calibration(report);
            auto& profile = report.device_profiles.at(device - report.devices.begin());
            if (!read(summary, "empirical_l2_bytes", profile.empirical_l2_bytes) ||
                !read(summary, "reported_l2_bytes", profile.reported_l2_bytes) ||
                !read(summary, "heuristic_l2_bytes", profile.heuristic_l2_bytes)) return false;
            uint64_t size = profile.l2_size_bytes();
            bool empirical = profile.empirical_l2_bytes > 0, heuristic = l2_source == "heuristic";
            if (!read(summary, "l2_size_bytes", size) || !read(summary, "l2_size_empirical", empirical) ||
                !read(summary, "l2_size_heuristic", heuristic) || l2_source != profile.l2_size_source() ||
                size != profile.l2_size_bytes() || empirical != (profile.empirical_l2_bytes > 0) ||
                heuristic != (l2_source == "heuristic")) return invalid("roofline_by_device L2 provenance");
            for (const auto& [name, member] : kRooflineCeilings) {
                if (!summary.get(name)) continue;
                std::optional<double> value;
                if (!read(summary, name, value) || (value && *value < 0)) return invalid(name);
                profile.*member = value.value_or(0.0);
            }
        }
    }
    out = std::move(report);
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
    auto read_field = [&](const JsonValue& object, const char* key, auto& dest, bool required = true) {
        const auto* value = object.get(key);
        if (!value && !required) return true;
        using T = std::decay_t<decltype(dest)>;
        if (value) {
            if constexpr (std::is_same_v<T, std::string>) {
                if (value->is_str()) { dest = value->str(); return true; }
            } else if constexpr (std::is_same_v<T, bool>) {
                if (value->is_bool()) { dest = value->boolean(); return true; }
            } else if constexpr (std::is_floating_point_v<T>) {
                if (!required && value->is_null()) return true;
                const double num = value->num(-1.0);
                if (std::isfinite(num) && num >= 0.0) { dest = num; return true; }
            } else if (value->integer(dest)) {
                return true;
            }
        }
        err = std::string("invalid or missing device profile field ") + key;
        return false;
    };
    auto read = [&](const char* key, auto& dest, bool required = true) {
        return read_field(root, key, dest, required);
    };
    DeviceProfile p;
    std::string backend;
    if (!read("backend", backend) || (backend != "cuda" && backend != "vulkan" && backend != "cpu")) {
        err = "invalid device profile backend";
        return false;
    }
    p.backend = *parse_backend(backend);
    if (!read("generated_at", p.generated_at) || !read("device_name", p.device_name) ||
        !read("device_index", p.device_index, false) ||
        !read("device_uuid", p.device_uuid, false) ||
        !read("compute_capability", p.compute_capability) || !read("sm_count", p.sm_count) ||
        !read("vram_total_mb", p.vram_total_mb) || !read("measured_hbm_bw_gbps", p.measured_hbm_bw_gbps) ||
        !read("measured_vram_copy_bw_gbps", p.measured_vram_copy_bw_gbps, false) ||
        !read("measured_l2_bw_gbps", p.measured_l2_bw_gbps) || !read("empirical_l1_kb", p.empirical_l1_kb, false) ||
        !read("empirical_l2_bytes", p.empirical_l2_bytes) || !read("reported_l2_bytes", p.reported_l2_bytes) ||
        !read("heuristic_l2_bytes", p.heuristic_l2_bytes, false) ||
        !read("measured_dp4a_tops", p.measured_dp4a_tops, false) ||
        !read("measured_fp16_tc_tflops", p.measured_fp16_tc_tflops) ||
        !read("measured_int8_tc_tflops", p.measured_int8_tc_tflops) ||
        !read("measured_fp32_tflops", p.measured_fp32_tflops, false) ||
        !read("measured_bf16_tc_tflops", p.measured_bf16_tc_tflops, false) ||
        !read("measured_fp8_tc_tflops", p.measured_fp8_tc_tflops, false) ||
        !read("measured_fp4_tc_tflops", p.measured_fp4_tc_tflops, false) ||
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
        !read("pcie_d2h_gbps", p.pcie_d2h_gbps, false) || !read("pcie_latency_us", p.pcie_latency_us, false) ||
        !read("pcie_h2d_latency_us", p.pcie_h2d_latency_us, false) ||
        !read("pcie_d2h_latency_us", p.pcie_d2h_latency_us, false) ||
        !read("pcie_latency_source", p.pcie_latency_source, false)) return false;
    bool heuristic = false;
    if (!read("l2_size_heuristic", heuristic, false)) return false;
    if (heuristic && !root.get("heuristic_l2_bytes")) {
        p.heuristic_l2_bytes = p.reported_l2_bytes;
        p.reported_l2_bytes = 0;
    }
    const auto* version = root.get("mmq_implementation");
    const auto* measurements = root.get("mmq_measurements");
    if (version || measurements) {
        if (!version || !mmq_candidate_count(version->str()) || p.backend != BackendKind::Cuda || p.device_uuid.empty()) {
            err = "MMQ measurements require a CUDA UUID and a supported mmq_implementation";
            return false;
        }
        if (!measurements || !measurements->is_arr()) {
            err = "invalid or missing device profile field mmq_measurements";
            return false;
        }
        p.mmq_implementation = version->str();
        for (const auto& row : std::get<JsonArray>(measurements->data)) {
            MmqMeasurement sample{};
            if (!read_field(row, "dtype", sample.dtype) || !read_field(row, "m", sample.m) ||
                !read_field(row, "n", sample.n) || !read_field(row, "k", sample.k) ||
                !read_field(row, "shared_bytes", sample.shared_bytes) ||
                !read_field(row, "l2_resident", sample.l2_resident) ||
                !read_field(row, "median_us", sample.median_us)) return false;
            for (const auto* key : {"candidate_id", "stable_candidate_id", "candidate_key"}) {
                const auto* value = row.get(key);
                if (!value) continue;
                if (value->is_str() && !value->str().empty()) {
                    if (sample.stable_candidate_id.empty() || sample.stable_candidate_id == value->str()) {
                        sample.stable_candidate_id = value->str();
                        continue;
                    }
                } else if (std::string_view(key) == "candidate_id" && value->integer(sample.candidate_id) &&
                           sample.candidate_id >= 0) {
                    continue;
                }
                err = std::string("invalid device profile field ") + key;
                return false;
            }
            if (!normalize_mmq_measurement(sample, p.mmq_implementation)) {
                err = "invalid MMQ measurement";
                return false;
            }
            p.mmq_measurements.push_back(std::move(sample));
        }
        remove_conflicting_mmq_measurements(p.mmq_measurements);
    }
    if (const auto* storage = root.get("storage")) {
        if (!storage->is_obj()) {
            err = "invalid device profile field storage";
            return false;
        }
        StorageProfile sp;
        const auto read_opt = [&](const char* key, std::optional<double>& dest) {
            const auto* value = storage->get(key);
            if (!value || value->is_null()) return true;
            if (!value->is_num()) {
                err = std::string("invalid storage field ") + key;
                return false;
            }
            const double num = value->num(-1.0);
            if (!std::isfinite(num) || num < 0.0) {
                err = std::string("invalid storage field ") + key;
                return false;
            }
            dest = num;
            return true;
        };
        if (!read_opt("rand4k_read_us", sp.rand4k_read_us) ||
            !read_opt("concurrent_read_64k_gbps", sp.concurrent_read_64k_gbps) ||
            !read_opt("concurrent_read_256k_gbps", sp.concurrent_read_256k_gbps)) return false;
        if (const auto* pb = storage->get("probe_bytes"); pb && !pb->is_null()) {
            if (!pb->integer(sp.probe_bytes)) {
                err = "invalid storage field probe_bytes";
                return false;
            }
        }
        if (const auto* dio = storage->get("direct_io"); dio && !dio->is_null()) {
            if (!dio->is_bool()) {
                err = "invalid storage field direct_io";
                return false;
            }
            sp.direct_io = dio->boolean();
        }
        p.storage = std::move(sp);
    }
    out = std::move(p);
    return true;
}

DiffReport compute_report_diff(const RunReport& base, const RunReport& target, double threshold_pct) {
    DiffReport diff;
    diff.base_label = base.generated_at.empty() ? "baseline" : base.generated_at;
    diff.target_label = target.generated_at.empty() ? "current" : target.generated_at;

    using Candidate = std::tuple<std::string, int, int, int, bool, int>;
    using Key = std::tuple<BackendKind, std::string, std::string, std::string, std::string,
                           std::map<std::string, int64_t>, std::optional<std::vector<int64_t>>, Candidate>;
    struct IndexedRow {
        const BenchmarkEntry* row;
        std::optional<Key> key;
        int shared_bytes = 0;
    };
    struct Index {
        std::vector<IndexedRow> rows;
        std::map<Key, std::vector<size_t>> groups;
    };
    const auto index = [](const RunReport& report) {
        Index result;
        std::map<std::pair<BackendKind, int>, std::vector<const DeviceInfo*>> devices;
        for (const auto& device : report.devices) devices[{device.backend, device.index}].push_back(&device);
        for (const auto& row : report.benchmarks) {
            if (row.status == "skip") continue;
            auto& item = result.rows.emplace_back(IndexedRow{&row, std::nullopt, 0});
            const auto device = devices.find({row.backend, row.device_index});
            if (device != devices.end() && device->second.size() != 1) continue;
            const auto* hardware = device == devices.end() ? nullptr : device->second.front();
            const auto uuid = !row.device_uuid.empty() ? row.device_uuid : hardware ? hardware->device_uuid : "";
            if (hardware && !hardware->device_uuid.empty() && uuid != hardware->device_uuid) continue;
            std::string tag = "ordinal:" + std::to_string(row.device_index);
            if (!uuid.empty()) {
                tag = "uuid:" + uuid;
            } else if (hardware) {
                tag += ":" + hardware->name + ":" + hardware->pci_bus_id;
            }

            if (row.suite == "mmq") {
                const auto sample = mmq_measurement(row);
                if (uuid.empty() || !sample) continue;
                item.shared_bytes = sample->shared_bytes;
                item.key = Key{row.backend, std::move(tag), row.suite, {}, {}, {}, {}, mmq_candidate_identity(*sample)};
            } else {
                std::string id = row.id;
                const auto prefix = std::string(row.backend == BackendKind::Vulkan ? "vk" : to_string(row.backend)) +
                                    std::to_string(row.device_index) + ".";
                if (id.starts_with(prefix)) id.erase(0, prefix.size());
                item.key = Key{row.backend, std::move(tag), row.suite, row.dtype, std::move(id),
                               row.shape, row.shape_dimensions, {}};
            }
            result.groups[*item.key].push_back(result.rows.size() - 1);
        }
        return result;
    };
    const auto baseline = index(base);
    const auto current = index(target);
    std::vector<bool> seen(baseline.rows.size());
    double log_speedup_sum = 0.0;
    size_t paired = 0;
    const auto emit = [&](const BenchmarkEntry* before, const BenchmarkEntry* after,
                          std::string status = {}) {
        const auto& row = after ? *after : *before;
        DiffRow r;
        r.id = row.id;
        r.device_tag = std::string(to_string(row.backend)) + ":" + std::to_string(row.device_index);
        r.suite = row.suite;
        r.name = row.name;
        r.dtype = row.dtype;
        const auto timing = [](const BenchmarkEntry* entry) -> std::optional<double> {
            if (!entry || !has_valid_measurement(*entry)) return std::nullopt;
            return median_us(*entry->timing);
        };
        r.base_median_us = timing(before);
        r.target_median_us = timing(after);
        r.base_bottleneck = "-";
        r.target_bottleneck = "-";
        r.bottleneck_shift = "-";
        if (before) {
            r.base_bw_gbps = before->metrics.achieved_bandwidth_gbps;
            r.base_tflops = before->metrics.achieved_tflops;
            if (before->metrics.bottleneck) r.base_bottleneck = to_display(*before->metrics.bottleneck);
        }
        if (after) {
            r.target_bw_gbps = after->metrics.achieved_bandwidth_gbps;
            r.target_tflops = after->metrics.achieved_tflops;
            if (after->metrics.bottleneck) r.target_bottleneck = to_display(*after->metrics.bottleneck);
        }
        if (status.empty() && r.base_median_us && r.target_median_us) {
            const double difference = (*r.target_median_us - *r.base_median_us) / *r.base_median_us;
            const double pct = difference * 100.0;
            const double speedup = *r.base_median_us / *r.target_median_us;
            if (std::isfinite(pct) && positive_finite(speedup)) {
                r.delta_pct = pct;
                r.speedup = speedup;
                log_speedup_sum += std::log(speedup);
                ++paired;
                status = pct <= -threshold_pct ? "improved" : pct >= threshold_pct ? "regressed" : "neutral";
            }
        }
        r.status = status.empty() ? "unavailable" : std::move(status);
        if (r.base_bottleneck != "-" && r.target_bottleneck != "-" && r.base_bottleneck != r.target_bottleneck) {
            r.bottleneck_shift = r.base_bottleneck + " -> " + r.target_bottleneck;
        }
        if (r.status == "improved") ++diff.improved_count;
        else if (r.status == "regressed") ++diff.regressed_count;
        else if (r.status == "neutral") ++diff.neutral_count;
        else if (r.status == "added") ++diff.added_count;
        else if (r.status == "removed") ++diff.removed_count;
        else if (r.status == "ambiguous") ++diff.ambiguous_count;
        else ++diff.unavailable_count;
        diff.rows.push_back(std::move(r));
    };

    for (const auto& item : current.rows) {
        if (!item.key) {
            emit(nullptr, item.row, "unavailable");
            continue;
        }
        const auto previous = baseline.groups.find(*item.key);
        if (previous != baseline.groups.end())
            for (const auto i : previous->second) seen[i] = true;
        if (current.groups.at(*item.key).size() > 1 ||
            (previous != baseline.groups.end() && previous->second.size() > 1)) {
            emit(nullptr, item.row, "ambiguous");
        } else if (previous == baseline.groups.end()) {
            emit(nullptr, item.row, "added");
        } else {
            const auto& matched = baseline.rows[previous->second.front()];
            emit(matched.row, item.row, matched.shared_bytes == item.shared_bytes ? "" : "unavailable");
        }
    }
    for (size_t i = 0; i < baseline.rows.size(); ++i) {
        if (seen[i]) continue;
        const auto& item = baseline.rows[i];
        if (!item.key) emit(item.row, nullptr, "unavailable");
        else emit(item.row, nullptr, baseline.groups.at(*item.key).size() > 1 ? "ambiguous" : "removed");
    }
    if (paired) {
        const double speedup = std::exp(log_speedup_sum / static_cast<double>(paired));
        if (positive_finite(speedup)) diff.geomean_speedup = speedup;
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
        << " | ambiguous=" << diff.ambiguous_count << " | unavailable=" << diff.unavailable_count
        << " | geomean speedup=" << (diff.geomean_speedup ? fmt_d(diff.geomean_speedup, 3) + "x" : "-") << "\n\n";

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
    oss << "## Delta Comparison (" << markdown_cell(diff.base_label) << " -> "
        << markdown_cell(diff.target_label) << ")\n\n";
    oss << "- Improved: **" << diff.improved_count << "**, Regressed: **" << diff.regressed_count
        << "**, Neutral: **" << diff.neutral_count << "**, Added: **" << diff.added_count
        << "**, Removed: **" << diff.removed_count
        << "**, Ambiguous: **" << diff.ambiguous_count << "**, Unavailable: **" << diff.unavailable_count
        << "**, Geomean Speedup: **" << (diff.geomean_speedup ? fmt_d(diff.geomean_speedup, 3) + "x" : "-")
        << "**\n\n";
    oss << "| Device | Suite | Case | Base (us) | Curr (us) | Delta % | Speedup | Status | Bottleneck Shift |\n";
    oss << "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |\n";
    for (const auto& r : diff.rows) {
        std::string delta_s = r.delta_pct ? ((*r.delta_pct >= 0.0 ? "+" : "") + fmt_d(r.delta_pct, 1) + "%") : "-";
        std::string sp_s = r.speedup ? (fmt_d(r.speedup, 2) + "x") : "-";
        oss << "| " << markdown_cell(r.device_tag) << " | " << markdown_cell(r.suite) << " | " << markdown_cell(r.name)
            << " | " << fmt_d(r.base_median_us, 2)
            << " | " << fmt_d(r.target_median_us, 2)
            << " | " << delta_s
            << " | " << sp_s
            << " | " << markdown_cell(r.status)
            << " | " << markdown_cell(r.bottleneck_shift) << " |\n";
    }
    return oss.str();
}

} // namespace inferpeak
