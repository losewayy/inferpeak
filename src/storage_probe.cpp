#include "storage_probe.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <malloc.h>
#else
#include <cstdlib>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace inferpeak {
namespace {

constexpr uint64_t kAlign = 4096;
constexpr uint64_t kSector = 4096;
constexpr uint64_t kChunk64k = 64ULL * 1024;
constexpr uint64_t kChunk256k = 256ULL * 1024;

uint64_t round_up(uint64_t value, uint64_t align) {
    return align ? ((value + align - 1) / align) * align : value;
}

uint64_t xorshift64(uint64_t& state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

void fill_pattern(uint8_t* buf, size_t size, uint64_t& state) {
    size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        const uint64_t value = xorshift64(state);
        std::memcpy(buf + i, &value, 8);
    }
    for (; i < size; ++i) buf[i] = static_cast<uint8_t>(xorshift64(state) | 1u);
}

std::string make_nonce() {
    std::ostringstream oss;
    oss << std::hex << std::chrono::steady_clock::now().time_since_epoch().count();
    return oss.str();
}

std::string probe_file_name() {
    return "inferpeak_storage_probe_" + std::to_string(static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count() & 0xFFFFFFFFull)) + "_" + make_nonce() + ".tmp";
}

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    return n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

} // namespace

#ifdef _WIN32
namespace {

struct TempFileGuard {
    std::filesystem::path path;
    HANDLE handle = INVALID_HANDLE_VALUE;
    ~TempFileGuard() {
        if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

struct AlignedBuffer {
    void* ptr = nullptr;
    explicit AlignedBuffer(size_t size) { ptr = _aligned_malloc(size, static_cast<size_t>(kAlign)); }
    ~AlignedBuffer() { if (ptr) _aligned_free(ptr); }
    uint8_t* data() { return static_cast<uint8_t*>(ptr); }
};

double qpc_seconds(LARGE_INTEGER a, LARGE_INTEGER b, LARGE_INTEGER freq) {
    return static_cast<double>(b.QuadPart - a.QuadPart) / static_cast<double>(freq.QuadPart);
}

} // namespace

StorageProfile run_storage_probe(const std::string& dir, uint64_t probe_bytes, int rand4k_ops, int bw_passes) {
    namespace fs = std::filesystem;
    StorageProfile profile;

    fs::path target = dir.empty() ? fs::temp_directory_path() : fs::path(dir);
    std::error_code ec;
    if (!target.empty()) fs::create_directories(target, ec);
    const fs::path file_path = target / probe_file_name();

    const uint64_t file_size = std::max<uint64_t>(round_up(probe_bytes, kAlign), kAlign * 8);
    profile.probe_bytes = file_size;

    TempFileGuard guard;
    guard.path = file_path;

    {
        HANDLE wh = CreateFileW(file_path.wstring().c_str(), GENERIC_WRITE, 0, nullptr,
                                CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (wh == INVALID_HANDLE_VALUE) throw std::runtime_error("storage probe: cannot create temp file");
        const size_t chunk = 1u << 20;
        std::vector<uint8_t> buf(chunk);
        uint64_t state = 0x9E3779B97F4A7C15ull;
        uint64_t remaining = file_size;
        bool ok = true;
        while (remaining > 0) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(remaining, chunk));
            fill_pattern(buf.data(), n, state);
            DWORD written = 0;
            if (!WriteFile(wh, buf.data(), static_cast<DWORD>(n), &written, nullptr) || written != n) {
                ok = false;
                break;
            }
            remaining -= n;
        }
        FlushFileBuffers(wh);
        CloseHandle(wh);
        if (!ok) throw std::runtime_error("storage probe: failed writing temp file");
    }

    DWORD flags = FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
    HANDLE rh = CreateFileW(file_path.wstring().c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, flags, nullptr);
    if (rh == INVALID_HANDLE_VALUE) {
        flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
        rh = CreateFileW(file_path.wstring().c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                         OPEN_EXISTING, flags, nullptr);
        profile.direct_io = false;
    } else {
        profile.direct_io = true;
    }
    if (rh == INVALID_HANDLE_VALUE) throw std::runtime_error("storage probe: cannot open temp file for reading");
    guard.handle = rh;

    LARGE_INTEGER freq{};
    QueryPerformanceFrequency(&freq);
    const uint64_t max_offset = file_size - kSector;

    std::vector<double> latencies;
    latencies.reserve(static_cast<size_t>(std::max(1, rand4k_ops)));
    {
        AlignedBuffer buf(static_cast<size_t>(kSector));
        HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!buf.ptr || !ev) {
            if (ev) CloseHandle(ev);
            throw std::runtime_error("storage probe: failed to allocate aligned read buffer");
        }
        uint64_t rng = 0x123456789ABCDEF1ull ^ file_size;
        const uint64_t sectors = max_offset / kSector;
        for (int i = 0; i < std::max(1, rand4k_ops); ++i) {
            const uint64_t off = (xorshift64(rng) % (sectors + 1)) * kSector;
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>(off >> 32);
            ov.hEvent = ev;
            LARGE_INTEGER t0{}, t1{};
            QueryPerformanceCounter(&t0);
            ReadFile(rh, buf.data(), static_cast<DWORD>(kSector), nullptr, &ov);
            WaitForSingleObject(ev, INFINITE);
            DWORD transferred = 0;
            if (GetOverlappedResult(rh, &ov, &transferred, FALSE) &&
                static_cast<uint64_t>(transferred) == kSector) {
                QueryPerformanceCounter(&t1);
                latencies.push_back(qpc_seconds(t0, t1, freq) * 1e6);
            }
            ResetEvent(ev);
        }
        CloseHandle(ev);
    }
    if (!latencies.empty()) profile.rand4k_read_us = median(latencies);

    const auto measure_bw = [&](uint64_t chunk_bytes) -> std::optional<double> {
        const uint64_t chunks = file_size / chunk_bytes;
        if (chunks == 0) return std::nullopt;
        const uint64_t bytes_per_pass = chunks * chunk_bytes;
        const unsigned workers = static_cast<unsigned>(std::min<uint64_t>(8, std::max<uint64_t>(1, chunks)));
        double best = 0.0;
        for (int pass = 0; pass < std::max(1, bw_passes); ++pass) {
            std::atomic<uint64_t> next_index{0};
            std::atomic<bool> failed{false};
            const auto start = std::chrono::steady_clock::now();
            std::vector<std::thread> threads;
            threads.reserve(workers);
            for (unsigned w = 0; w < workers; ++w) {
                threads.emplace_back([&]() {
                    AlignedBuffer buf(static_cast<size_t>(chunk_bytes));
                    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                    if (!buf.ptr || !ev) {
                        failed = true;
                        if (ev) CloseHandle(ev);
                        return;
                    }
                    while (!failed.load()) {
                        const uint64_t idx = next_index.fetch_add(1);
                        if (idx >= chunks) break;
                        const uint64_t off = idx * chunk_bytes;
                        OVERLAPPED ov{};
                        ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFull);
                        ov.OffsetHigh = static_cast<DWORD>(off >> 32);
                        ov.hEvent = ev;
                        if (!ReadFile(rh, buf.data(), static_cast<DWORD>(chunk_bytes), nullptr, &ov) &&
                            GetLastError() != ERROR_IO_PENDING) {
                            failed = true;
                            break;
                        }
                        if (WaitForSingleObject(ev, INFINITE) != WAIT_OBJECT_0) {
                            failed = true;
                            break;
                        }
                        DWORD transferred = 0;
                        if (!GetOverlappedResult(rh, &ov, &transferred, FALSE) ||
                            static_cast<uint64_t>(transferred) != chunk_bytes) {
                            failed = true;
                            break;
                        }
                        ResetEvent(ev);
                    }
                    CloseHandle(ev);
                });
            }
            for (auto& t : threads) t.join();
            const auto finish = std::chrono::steady_clock::now();
            if (failed.load()) return std::nullopt;
            const double seconds = std::chrono::duration<double>(finish - start).count();
            if (seconds <= 0.0) continue;
            const double gbps = static_cast<double>(bytes_per_pass) / 1e9 / seconds;
            best = std::max(best, gbps);
        }
        if (best <= 0.0) return std::nullopt;
        return best;
    };

    profile.concurrent_read_64k_gbps = measure_bw(kChunk64k);
    profile.concurrent_read_256k_gbps = measure_bw(kChunk256k);
    return profile;
}

#else // POSIX

namespace {

struct TempFileGuard {
    std::filesystem::path path;
    int fd = -1;
    ~TempFileGuard() {
        if (fd >= 0) ::close(fd);
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

struct AlignedBuffer {
    void* ptr = nullptr;
    explicit AlignedBuffer(size_t size) {
        if (posix_memalign(&ptr, static_cast<size_t>(kAlign), size) != 0) ptr = nullptr;
    }
    ~AlignedBuffer() { if (ptr) std::free(ptr); }
    uint8_t* data() { return static_cast<uint8_t*>(ptr); }
};

} // namespace

StorageProfile run_storage_probe(const std::string& dir, uint64_t probe_bytes, int rand4k_ops, int bw_passes) {
    namespace fs = std::filesystem;
    StorageProfile profile;

    fs::path target = dir.empty() ? fs::temp_directory_path() : fs::path(dir);
    std::error_code ec;
    if (!target.empty()) fs::create_directories(target, ec);
    const fs::path file_path = target / probe_file_name();

    const uint64_t file_size = std::max<uint64_t>(round_up(probe_bytes, kAlign), kAlign * 8);
    profile.probe_bytes = file_size;

    TempFileGuard guard;
    guard.path = file_path;

    {
        const int wfd = ::open(file_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (wfd < 0) throw std::runtime_error("storage probe: cannot create temp file");
        const size_t chunk = 1u << 20;
        std::vector<uint8_t> buf(chunk);
        uint64_t state = 0x9E3779B97F4A7C15ull;
        uint64_t remaining = file_size;
        bool ok = true;
        while (remaining > 0) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(remaining, chunk));
            fill_pattern(buf.data(), n, state);
            size_t done = 0;
            while (done < n) {
                const ssize_t written = ::write(wfd, buf.data() + done, n - done);
                if (written <= 0) {
                    ok = false;
                    break;
                }
                done += static_cast<size_t>(written);
            }
            if (!ok) break;
            remaining -= n;
        }
        ::fsync(wfd);
        ::close(wfd);
        if (!ok) throw std::runtime_error("storage probe: failed writing temp file");
    }

    int rfd = ::open(file_path.c_str(), O_RDONLY | O_DIRECT);
    if (rfd < 0) {
        rfd = ::open(file_path.c_str(), O_RDONLY);
        profile.direct_io = false;
    } else {
        profile.direct_io = true;
    }
    if (rfd < 0) throw std::runtime_error("storage probe: cannot open temp file for reading");
    guard.fd = rfd;

    const uint64_t max_offset = file_size - kSector;

    std::vector<double> latencies;
    latencies.reserve(static_cast<size_t>(std::max(1, rand4k_ops)));
    {
        AlignedBuffer buf(static_cast<size_t>(kSector));
        if (!buf.ptr) throw std::runtime_error("storage probe: failed to allocate aligned read buffer");
        uint64_t rng = 0x123456789ABCDEF1ull ^ file_size;
        const uint64_t sectors = max_offset / kSector;
        for (int i = 0; i < std::max(1, rand4k_ops); ++i) {
            const uint64_t off = (xorshift64(rng) % (sectors + 1)) * kSector;
            const auto start = std::chrono::steady_clock::now();
            const ssize_t got = ::pread(rfd, buf.data(), static_cast<size_t>(kSector), static_cast<off_t>(off));
            const auto finish = std::chrono::steady_clock::now();
            if (got == static_cast<ssize_t>(kSector)) {
                latencies.push_back(std::chrono::duration<double, std::micro>(finish - start).count());
            }
        }
    }
    if (!latencies.empty()) profile.rand4k_read_us = median(latencies);

    const auto measure_bw = [&](uint64_t chunk_bytes) -> std::optional<double> {
        const uint64_t chunks = file_size / chunk_bytes;
        if (chunks == 0) return std::nullopt;
        const uint64_t bytes_per_pass = chunks * chunk_bytes;
        const unsigned workers = static_cast<unsigned>(std::min<uint64_t>(8, std::max<uint64_t>(1, chunks)));
        double best = 0.0;
        for (int pass = 0; pass < std::max(1, bw_passes); ++pass) {
            std::atomic<uint64_t> next_index{0};
            std::atomic<bool> failed{false};
            const auto start = std::chrono::steady_clock::now();
            std::vector<std::thread> threads;
            threads.reserve(workers);
            for (unsigned w = 0; w < workers; ++w) {
                threads.emplace_back([&]() {
                    AlignedBuffer buf(static_cast<size_t>(chunk_bytes));
                    if (!buf.ptr) {
                        failed = true;
                        return;
                    }
                    while (!failed.load()) {
                        const uint64_t idx = next_index.fetch_add(1);
                        if (idx >= chunks) break;
                        const uint64_t off = idx * chunk_bytes;
                        const ssize_t got = ::pread(rfd, buf.data(), static_cast<size_t>(chunk_bytes),
                                                    static_cast<off_t>(off));
                        if (got != static_cast<ssize_t>(chunk_bytes)) {
                            failed = true;
                            break;
                        }
                    }
                });
            }
            for (auto& t : threads) t.join();
            const auto finish = std::chrono::steady_clock::now();
            if (failed.load()) return std::nullopt;
            const double seconds = std::chrono::duration<double>(finish - start).count();
            if (seconds <= 0.0) continue;
            const double gbps = static_cast<double>(bytes_per_pass) / 1e9 / seconds;
            best = std::max(best, gbps);
        }
        if (best <= 0.0) return std::nullopt;
        return best;
    };

    profile.concurrent_read_64k_gbps = measure_bw(kChunk64k);
    profile.concurrent_read_256k_gbps = measure_bw(kChunk256k);
    return profile;
}

#endif

} // namespace inferpeak
