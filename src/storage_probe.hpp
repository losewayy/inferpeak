#pragma once

#include "inferpeak/common.hpp"

#include <cstdint>
#include <string>

namespace inferpeak {

// Measures NVMe storage latency and concurrent read bandwidth with a
// temporary probe file in `dir` (or the system temp directory when empty).
StorageProfile run_storage_probe(const std::string& dir,
                                 uint64_t probe_bytes = 64ULL * 1024 * 1024,
                                 int rand4k_ops = 256,
                                 int bw_passes = 2);

} // namespace inferpeak
