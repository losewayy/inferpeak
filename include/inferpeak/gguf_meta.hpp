#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace inferpeak {

struct DeviceProfile;

struct GgufTensor {
    std::string name;
    std::vector<uint64_t> dimensions;
    std::string type;
    uint64_t bytes = 0;
};

struct GgufMeta {
    std::string architecture;
    std::map<std::string, std::vector<uint64_t>> parameters;
    std::vector<GgufTensor> tensors;
    std::map<std::string, uint64_t> bytes_by_type;
    uint64_t weight_bytes = 0;
};

struct ModelEstimate {
    uint64_t context = 0;
    uint64_t kv_cache_bytes = 0;
    uint64_t ssm_cache_bytes = 0;
    uint64_t total_bytes = 0;
    bool fits_vram = false;
    double decode_tok_per_s = 0.0;
    std::optional<double> prefill_pp128_tok_per_s;
    std::optional<double> prefill_pp512_tok_per_s;
};

GgufMeta load_gguf_meta(const std::string& path);
ModelEstimate estimate_model(const GgufMeta& model, uint64_t context, const DeviceProfile& profile);

} // namespace inferpeak
