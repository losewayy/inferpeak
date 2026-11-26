#include "inferpeak/common.hpp"
#include "inferpeak/gguf_meta.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>

namespace inferpeak {
namespace {

uint64_t checked_add(uint64_t a, uint64_t b) {
    if (b > UINT64_MAX - a) throw std::runtime_error("Model estimate exceeds byte count range");
    return a + b;
}

uint64_t checked_mul(uint64_t a, uint64_t b) {
    if (b && a > UINT64_MAX / b) throw std::runtime_error("Model estimate exceeds byte count range");
    return a * b;
}

uint64_t parameter(const GgufMeta& model, const char* key, uint64_t fallback = 0, uint64_t layer = 0) {
    const auto it = model.parameters.find(model.architecture + "." + key);
    if (it == model.parameters.end() || it->second.empty()) return fallback;
    if (it->second.size() == 1) return it->second.front();
    if (layer >= it->second.size()) throw std::runtime_error("Incomplete GGUF model parameter " + it->first);
    return it->second[static_cast<size_t>(layer)];
}

} // namespace

ModelEstimate estimate_model(const GgufMeta& model, uint64_t context, const DeviceProfile& profile) {
    if (!context || !model.weight_bytes || !(profile.measured_hbm_bw_gbps > 0.0)) {
        throw std::runtime_error("Estimate requires a positive context, model size and measured memory bandwidth");
    }
    const auto layers = parameter(model, "block_count");
    const auto embedding = parameter(model, "embedding_length");
    const auto ssm_inner = parameter(model, "ssm.inner_size");
    const auto ssm_state = parameter(model, "ssm.state_size");
    const auto ssm_groups = parameter(model, "ssm.group_count");
    const auto ssm_kernel = parameter(model, "ssm.conv_kernel", 1);
    const auto interval = parameter(model, "full_attention_interval");
    const auto recurrent_mask = model.parameters.find(model.architecture + ".attention.recurrent_layers");

    // Hybrid models can also identify recurrent layers by their tensors.
    std::set<std::string> recurrent_blocks;
    if (ssm_state && !interval && recurrent_mask == model.parameters.end()) {
        for (const auto& tensor : model.tensors) {
            if (tensor.name.compare(0, 4, "blk.") != 0) continue;
            const auto suffix = tensor.name.find('.', 4);
            if (suffix != std::string::npos && tensor.name.compare(suffix, 5, ".ssm_") == 0) {
                recurrent_blocks.insert(tensor.name.substr(0, suffix));
            }
        }
    }

    uint64_t kv_per_token = 0;
    uint64_t ssm_bytes = 0;
    double attention_flops_per_pair = 0.0;
    for (uint64_t layer = 0; layer < layers; ++layer) {
        const bool recurrent = recurrent_mask != model.parameters.end()
            ? parameter(model, "attention.recurrent_layers", 0, layer) != 0
            : ssm_state && (interval ? (layer + 1) % interval != 0
                                    : recurrent_blocks.empty() || recurrent_blocks.count("blk." + std::to_string(layer)));
        if (recurrent) {
            const auto channels = checked_add(ssm_inner, checked_mul(2, checked_mul(ssm_groups, ssm_state)));
            const auto history = checked_mul(ssm_kernel > 0 ? ssm_kernel - 1 : 0, channels);
            const auto state = checked_mul(ssm_inner, ssm_state);
            ssm_bytes = checked_add(ssm_bytes, checked_mul(4, checked_add(history, state)));
        } else {
            const auto heads = parameter(model, "attention.head_count", 0, layer);
            const auto kv_heads = parameter(model, "attention.head_count_kv", heads, layer);
            if (!heads || !kv_heads) continue;
            const auto key = parameter(model, "attention.key_length", embedding / heads, layer);
            const auto value = parameter(model, "attention.value_length", key, layer);
            const auto head_width = checked_add(key, value);
            kv_per_token = checked_add(kv_per_token, checked_mul(2, checked_mul(kv_heads, head_width)));
            attention_flops_per_pair += 2.0 * heads * head_width;
        }
    }

    double linear_flops_per_token = 0.0;
    double tied_output_flops = 0.0;
    bool has_output = false;
    for (const auto& tensor : model.tensors) {
        if (tensor.dimensions.size() < 2 || tensor.name.find(".weight") == std::string::npos) continue;
        double flops = 2.0;
        for (const auto dim : tensor.dimensions) flops *= static_cast<double>(dim);
        if (tensor.name == "token_embd.weight") {
            tied_output_flops = flops;
        } else {
            linear_flops_per_token += flops;
            has_output |= tensor.name == "output.weight";
        }
    }
    if (!has_output) linear_flops_per_token += tied_output_flops;

    ModelEstimate result;
    result.context = context;
    result.kv_cache_bytes = checked_mul(context, kv_per_token);
    result.ssm_cache_bytes = ssm_bytes;
    const auto cache_bytes = checked_add(result.kv_cache_bytes, ssm_bytes);
    result.total_bytes = checked_add(model.weight_bytes, cache_bytes);
    result.fits_vram = result.total_bytes <= profile.vram_total_mb * (1024.0 * 1024.0);
    const double bytes_per_second = profile.measured_hbm_bw_gbps * 1e9;
    result.decode_tok_per_s = bytes_per_second / result.total_bytes;

    const double tflops = profile.backend == BackendKind::Cpu ? profile.measured_fp32_tflops
                                                              : profile.measured_fp16_tc_tflops;
    auto prefill = [&](int tokens) -> std::optional<double> {
        const double flops = linear_flops_per_token + attention_flops_per_pair * (tokens + 1) / 2.0;
        if (tflops <= 0.0 || flops <= 0.0) return std::nullopt;
        // Ideal weight reuse across the prompt, plus KV writes and recurrent state traffic.
        const double bytes = static_cast<double>(model.weight_bytes) / tokens + kv_per_token +
                             2.0 * ssm_bytes / tokens;
        return std::min(tflops * 1e12 / flops, bytes_per_second / bytes);
    };
    result.prefill_pp128_tok_per_s = prefill(128);
    result.prefill_pp512_tok_per_s = prefill(512);
    return result;
}

} // namespace inferpeak
