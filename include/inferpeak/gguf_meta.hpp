#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace inferpeak {

struct DeviceProfile;

enum class KvType { F16, Q8_0 };

inline const char* to_string(KvType type) { return type == KvType::Q8_0 ? "q8_0" : "f16"; }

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

struct HybridDecodeTiming {
    double gpu_us = 0.0;
    double host_input_us = 0.0;
    double cpu_experts_us = 0.0;
    double gpu_output_us = 0.0;
};

struct ModelEstimate {
    uint64_t context = 0;
    KvType kv_type = KvType::F16;
    uint64_t active_weight_bytes = 0;
    double active_linear_flops_per_token = 0.0;
    uint64_t kv_cache_bytes = 0;
    uint64_t kv_reserved_bytes = 0;
    uint64_t ssm_cache_bytes = 0;
    uint64_t trunk_layers = 0;
    uint64_t kv_owner_layers = 0;
    uint64_t trunk_weight_bytes = 0;
    uint64_t session_overhead_bytes = 0;
    uint64_t mandatory_resident_bytes = 0;
    uint64_t total_bytes = 0;
    double vram_reserve_mb = 0.0;
    double ram_reserve_mb = 0.0;
    double usable_vram_mb = 0.0;
    double usable_host_ram_mb = 0.0;
    bool fits_vram = false;
    std::string placement = "oom";
    double decode_tok_per_s = 0.0;
    std::optional<HybridDecodeTiming> hybrid_decode_timing;
    bool cuda_online_prefill = false;
    std::optional<double> hybrid_decode_tok_per_s;
    std::optional<double> prefill_pp128_tok_per_s;
    std::optional<double> prefill_pp512_tok_per_s;
    std::optional<double> prefill_context_tok_per_s;
};

GgufMeta load_gguf_meta(const std::string& path);
ModelEstimate estimate_model(const GgufMeta& model, uint64_t context, const DeviceProfile& profile,
                             KvType kv_type = KvType::F16,
                             double vram_reserve_mb = 0.0, double ram_reserve_mb = 0.0);

} // namespace inferpeak
