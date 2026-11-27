#include "inferpeak/stats.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <numeric>
#include <sstream>

namespace inferpeak {
namespace {

double sorted_quantile(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted[0];
    double idx = q * static_cast<double>(sorted.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = static_cast<size_t>(std::ceil(idx));
    if (lo == hi) return sorted[lo];
    double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

} // namespace

TimingStats compute_timing_stats(
    std::vector<double> samples_us,
    const std::string& unit,
    int bootstrap_resamples,
    uint64_t seed) {
    TimingStats ts;
    ts.unit = unit;
    if (samples_us.empty() || std::any_of(samples_us.begin(), samples_us.end(), [](double value) {
        return !std::isfinite(value) || value < 0.0;
    })) return ts;

    std::vector<double> sorted = samples_us;
    std::sort(sorted.begin(), sorted.end());

    const size_t n = sorted.size();
    ts.samples_count = static_cast<int>(n);
    ts.min = sorted.front();
    ts.max = sorted.back();
    ts.median = sorted_quantile(sorted, 0.50);
    double q25 = sorted_quantile(sorted, 0.25);
    double q75 = sorted_quantile(sorted, 0.75);
    ts.iqr = std::max(0.0, q75 - q25);
    ts.p95 = sorted_quantile(sorted, 0.95);
    ts.p99 = sorted_quantile(sorted, 0.99);

    double sum = std::accumulate(sorted.begin(), sorted.end(), 0.0);
    ts.mean = sum / static_cast<double>(n);

    if (n > 1) {
        double sq_sum = 0.0;
        for (double v : sorted) {
            double d = v - ts.mean;
            sq_sum += d * d;
        }
        ts.std = std::sqrt(sq_sum / static_cast<double>(n - 1));
    } else {
        ts.std = 0.0;
    }

    int R = std::max(1, bootstrap_resamples);
    ts.bootstrap_ci.level = 0.95;
    ts.bootstrap_ci.resamples = R;

    if (n == 1) {
        ts.bootstrap_ci.low = ts.median;
        ts.bootstrap_ci.high = ts.median;
    } else {
        std::vector<double> boot_medians;
        boot_medians.reserve(static_cast<size_t>(R));
        std::vector<double> resample(n);
        uint64_t rng = seed;
        for (int r = 0; r < R; ++r) {
            for (size_t i = 0; i < n; ++i) {
                size_t idx = static_cast<size_t>(splitmix64(rng) % n);
                resample[i] = sorted[idx];
            }
            std::nth_element(resample.begin(), resample.begin() + n / 2, resample.end());
            double med = resample[n / 2];
            if ((n % 2) == 0) {
                auto max_lo = *std::max_element(resample.begin(), resample.begin() + n / 2);
                med = 0.5 * (med + max_lo);
            }
            boot_medians.push_back(med);
        }
        std::sort(boot_medians.begin(), boot_medians.end());
        ts.bootstrap_ci.low = sorted_quantile(boot_medians, 0.025);
        ts.bootstrap_ci.high = sorted_quantile(boot_medians, 0.975);
    }

    return ts;
}

std::pair<double, double> fit_transfer_model(
    const std::vector<std::pair<uint64_t, double>>& size_bytes_and_median_us) {
    if (size_bytes_and_median_us.empty()) return {0.0, 0.0};
    if (size_bytes_and_median_us.size() == 1) {
        auto [b, t] = size_bytes_and_median_us[0];
        double bw = (t > 0.0) ? (static_cast<double>(b) / (t * 1000.0)) : 0.0;
        return {t, bw};
    }

    // Standard OLS over (x = size_bytes, y = time_us): y = t0 + slope * x
    // Weighted by 1 / max(y, 1.0) so small transfers constrain t0 without letting large sizes dominate,
    // while large transfers still determine slope accurately.
    double sw = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (const auto& [bytes, t_us] : size_bytes_and_median_us) {
        if (t_us <= 0.0) continue;
        double x = static_cast<double>(bytes);
        double y = t_us;
        double w = 1.0 / std::max(y, 1.0);
        sw += w;
        sx += w * x;
        sy += w * y;
        sxx += w * x * x;
        sxy += w * x * y;
    }

    double denom = sw * sxx - sx * sx;
    if (std::abs(denom) < 1e-18 || sw <= 0.0) {
        return {0.0, 0.0};
    }
    double slope = (sw * sxy - sx * sy) / denom; // us / byte
    double t0 = (sy - slope * sx) / sw;

    if (t0 < 0.0) {
        // Clamp startup latency >= 0 using smallest point, re-estimate slope from largest point
        t0 = size_bytes_and_median_us.front().second;
        auto [b_max, t_max] = size_bytes_and_median_us.back();
        double dt = std::max(1e-6, t_max - t0);
        double bw_gbps = static_cast<double>(b_max) / (dt * 1000.0);
        return {t0, bw_gbps};
    }

    double bw_gbps = (slope > 0.0) ? (1.0 / (slope * 1000.0)) : 0.0;
    return {t0, bw_gbps};
}

BottleneckKind classify_bottleneck(
    double time_us,
    double launch_floor_us,
    double arithmetic_intensity,
    double ridge_point_flops_per_byte) {
    if (launch_floor_us > 0.0 && time_us <= launch_floor_us * 2.5) {
        return BottleneckKind::LaunchBound;
    }
    if (ridge_point_flops_per_byte <= 0.0 || arithmetic_intensity <= 0.0) {
        return BottleneckKind::BandwidthBound;
    }
    double ratio = arithmetic_intensity / ridge_point_flops_per_byte;
    if (ratio >= 1.15) return BottleneckKind::ComputeBound;
    if (ratio <= 0.85) return BottleneckKind::BandwidthBound;
    return BottleneckKind::Balanced;
}

std::string utc_now_iso8601() {
    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_utc{};
#ifdef _WIN32
    gmtime_s(&tm_utc, &tt);
#else
    gmtime_r(&tt, &tm_utc);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_utc, "%Y-%m-%dT%H:%M:%SZ");
    return oss.str();
}

} // namespace inferpeak
