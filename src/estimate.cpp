#include "inferpeak/common.hpp"
#include "inferpeak/gguf_meta.hpp"

#include <algorithm>
#include <cmath>
#include <charconv>
#include <set>
#include <stdexcept>
#include <string_view>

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

uint64_t kv_row_bytes(uint64_t width, KvType type) {
    if (type == KvType::F16) return checked_mul(width, 2);
    return checked_mul(width / 32 + (width % 32 != 0), 34);
}

bool routed_expert_weight(std::string_view name) {
    if (!name.starts_with("blk.") || !name.ends_with(".weight")) return false;
    name.remove_suffix(7);
    const auto layer_end = name.find('.', 4);
    if (layer_end == std::string_view::npos) return false;
    name.remove_prefix(layer_end + 1);
    if (!name.starts_with("ffn_")) return false;
    if (name.ends_with("_exps")) return true;
    const auto expert_start = name.find('.');
    if (expert_start == std::string_view::npos || name.substr(0, expert_start).find("shared") != std::string_view::npos) {
        return false;
    }
    const auto index = name.substr(expert_start + 1);
    return !index.empty() && index.find_first_not_of("0123456789") == std::string_view::npos;
}

bool quantized_weight(std::string_view type) {
    return type.starts_with("Q") || type.starts_with("IQ") || type.starts_with("TQ") ||
           type == "PQ2_0" || type == "PTQ1_0" ||
           type == "MXFP4" || type == "NVFP4" || type == "I8";
}

} // namespace

ModelEstimate estimate_model(const GgufMeta& model, uint64_t context, const DeviceProfile& profile, KvType kv_type) {
    if (!context || !model.weight_bytes || !(profile.measured_hbm_bw_gbps > 0.0)) {
        throw std::runtime_error("Estimate requires a positive context, model size and measured memory bandwidth");
    }
    const auto blocks = parameter(model, "block_count");
    const bool qwen_nextn = model.architecture == "qwen35" || model.architecture == "qwen35moe" ||
                           model.architecture == "qwen3_5" || model.architecture == "qwen3_5_moe";
    const auto nextn = qwen_nextn ? parameter(model, "nextn_predict_layers") : 0;
    if (nextn && nextn >= blocks) throw std::runtime_error("Invalid GGUF nextn_predict_layers");
    const auto layers = blocks - nextn;
    const auto shared_kv = model.architecture == "gemma4" ? parameter(model, "attention.shared_kv_layers",
        parameter(model, "attention.num_kv_shared_layers", parameter(model, "num_kv_shared_layers"))) : 0;
    if (shared_kv && shared_kv >= layers) throw std::runtime_error("Invalid GGUF shared KV layer count");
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
    uint64_t kv_owners = 0;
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
            const bool owns_kv = layer < layers - shared_kv;
            if (!heads || (owns_kv && !kv_heads)) continue;
            auto key = parameter(model, "attention.key_length", embedding / heads, layer);
            auto value = parameter(model, "attention.value_length", key, layer);
            if (model.architecture == "gemma4" && parameter(model, "attention.sliding_window_pattern", 0, layer)) {
                const auto swa_dim = parameter(model, "attention.head_dim_swa", parameter(model, "head_dim_swa", key), layer);
                key = parameter(model, "attention.key_length_swa", swa_dim, layer);
                value = parameter(model, "attention.value_length_swa", key, layer);
            }
            const auto head_width = checked_add(key, value);
            const auto kv_head_bytes = checked_add(kv_row_bytes(key, kv_type), kv_row_bytes(value, kv_type));
            if (owns_kv) {
                kv_per_token = checked_add(kv_per_token, checked_mul(kv_heads, kv_head_bytes));
                ++kv_owners;
            }
            attention_flops_per_pair += 2.0 * heads * head_width;
        }
    }

    const auto expert_count = parameter(model, "expert_count");
    const auto expert_used = parameter(model, "expert_used_count", expert_count);
    if (expert_count && (!expert_used || expert_used > expert_count)) {
        throw std::runtime_error("Invalid GGUF expert_used_count");
    }
    const double active_ratio = expert_count ? static_cast<double>(expert_used) / expert_count : 1.0;
    uint64_t routed_bytes = 0;
    uint64_t trunk_bytes = model.weight_bytes;
    uint64_t vocab = parameter(model, "vocab_size");
    double float_flops = 0.0, quantized_flops = 0.0;
    double tied_output_flops = 0.0;
    bool tied_output_quantized = false;
    bool has_output = false;
    for (const auto& tensor : model.tensors) {
        if (nextn && tensor.name.starts_with("blk.")) {
            const auto end = tensor.name.find('.', 4);
            uint64_t block = 0;
            if (end != std::string::npos) {
                const auto first = tensor.name.data() + 4, last = tensor.name.data() + end;
                const auto parsed = std::from_chars(first, last, block);
                if (parsed.ec == std::errc{} && parsed.ptr == last && block >= layers) {
                    if (tensor.bytes > trunk_bytes) throw std::runtime_error("Invalid GGUF NextN weight size");
                    trunk_bytes -= tensor.bytes;
                    continue;
                }
            }
        }
        const bool routed = expert_count && routed_expert_weight(tensor.name);
        if (routed) routed_bytes = checked_add(routed_bytes, tensor.bytes);
        if (tensor.dimensions.size() < 2 || !std::string_view(tensor.name).ends_with(".weight")) continue;
        double flops = 2.0;
        for (const auto dim : tensor.dimensions) flops *= static_cast<double>(dim);
        const bool quantized = quantized_weight(tensor.type);
        if (tensor.name == "token_embd.weight") {
            if (!vocab) vocab = tensor.dimensions[1];
            tied_output_flops = flops;
            tied_output_quantized = quantized;
        } else {
            (quantized ? quantized_flops : float_flops) += flops * (routed ? active_ratio : 1.0);
            has_output |= tensor.name == "output.weight";
        }
    }
    if (!has_output) (tied_output_quantized ? quantized_flops : float_flops) += tied_output_flops;
    if (routed_bytes > trunk_bytes) throw std::runtime_error("Invalid GGUF routed weight size");
    const auto shared_bytes = trunk_bytes - routed_bytes;
    uint64_t active_routed_bytes = routed_bytes;
    if (active_ratio < 1.0) {
        const auto remainder = checked_mul(routed_bytes % expert_count, expert_used);
        active_routed_bytes = (routed_bytes / expert_count) * expert_used + remainder / expert_count +
                              (remainder % expert_count != 0);
    }

    ModelEstimate result;
    result.context = context;
    result.kv_type = kv_type;
    result.active_weight_bytes = checked_add(shared_bytes, active_routed_bytes);
    result.active_linear_flops_per_token = float_flops + quantized_flops;
    result.kv_cache_bytes = checked_mul(context, kv_per_token);
    result.trunk_layers = layers;
    result.kv_owner_layers = kv_owners;
    result.trunk_weight_bytes = trunk_bytes;
    result.ssm_cache_bytes = ssm_bytes;
    const auto cache_bytes = checked_add(result.kv_cache_bytes, ssm_bytes);
    result.kv_reserved_bytes = result.kv_cache_bytes;
    if (profile.backend == BackendKind::Cuda && layers) {
        // Match the single-slot page table and persistent decode buffers in fusionrt.
        constexpr uint64_t page_tokens = 128, table_alignment = 256;
        const auto pages = 1 + (context - 1) / page_tokens;
        if (kv_owners) result.kv_reserved_bytes = checked_mul(checked_mul(pages, page_tokens), kv_per_token);
        const auto table = checked_mul(1 + (checked_mul(pages, 8) - 1) / table_alignment, table_alignment);
        const auto work = checked_mul(4, checked_add(checked_add(embedding, vocab), checked_add(context, 3)));
        result.session_overhead_bytes = checked_add(work, checked_mul(kv_owners, table));
    }
    result.mandatory_resident_bytes = checked_add(checked_add(shared_bytes, result.ssm_cache_bytes),
        checked_add(result.kv_reserved_bytes, result.session_overhead_bytes));
    result.total_bytes = checked_add(result.mandatory_resident_bytes, routed_bytes);
    constexpr double mib = 1024.0 * 1024.0;
    const double vram_bytes = profile.vram_total_mb * mib;
    result.fits_vram = result.total_bytes <= vram_bytes;
    const double bytes_per_second = profile.measured_hbm_bw_gbps * 1e9;
    if (result.fits_vram) {
        result.placement = "gpu_resident";
        result.decode_tok_per_s = bytes_per_second / checked_add(result.active_weight_bytes, cache_bytes);
    } else if (profile.backend != BackendKind::Cpu && result.mandatory_resident_bytes <= vram_bytes &&
               result.total_bytes - vram_bytes <= profile.host_ram_mb * mib) {
        result.placement = "hybrid_offload";
        // Place caches, shared weights, then as many routed weights as fit. With no routing
        // histogram, assume the resident and offloaded experts have the same activation rate.
        const double hot_experts = vram_bytes - result.mandatory_resident_bytes;
        const double cold_weights = active_routed_bytes * (1.0 - hot_experts / routed_bytes);
        const double hot_bytes = result.active_weight_bytes + static_cast<double>(cache_bytes) - cold_weights;
        const double pcie_bw = profile.pcie_h2d_gbps;
        const double cold_bw = std::max(profile.cpu_q4_gemv_gbps, pcie_bw);
        if (cold_weights > 0.0 && cold_bw > 0.0) {
            result.recommended_cold_expert_path = profile.cpu_q4_gemv_gbps >= pcie_bw ? "cpu_in_place" : "pcie_stream";
        }
        if (cold_weights == 0.0 || cold_bw > 0.0) {
            double seconds = hot_bytes / bytes_per_second;
            if (cold_weights > 0.0) seconds += cold_weights / (cold_bw * 1e9);
            result.hybrid_decode_tok_per_s = 1.0 / seconds;
            result.decode_tok_per_s = *result.hybrid_decode_tok_per_s;
        }
    }

    const double float_tflops = profile.backend != BackendKind::Cpu && profile.measured_fp16_tc_tflops > 0.0
        ? profile.measured_fp16_tc_tflops : profile.measured_fp32_tflops;
    const double quantized_tflops = profile.backend != BackendKind::Cpu && profile.measured_int8_tc_tflops > 0.0
        ? profile.measured_int8_tc_tflops : float_tflops;
    auto prefill = [&](uint64_t tokens) -> std::optional<double> {
        const double float_work = float_flops + attention_flops_per_pair * (static_cast<double>(tokens) + 1.0) / 2.0;
        if ((float_work > 0.0 && float_tflops <= 0.0) || (quantized_flops > 0.0 && quantized_tflops <= 0.0)) {
            return std::nullopt;
        }
        const double float_time = float_work > 0.0 ? float_work / (float_tflops * 1e12) : 0.0;
        const double quantized_time = quantized_flops > 0.0 ? quantized_flops / (quantized_tflops * 1e12) : 0.0;
        if (float_time + quantized_time == 0.0) return std::nullopt;
        // Ideal weight reuse across the prompt, plus KV writes and recurrent state traffic.
        const double expert_coverage = active_ratio < 1.0 ? -std::expm1(tokens * std::log1p(-active_ratio)) : 1.0;
        const double bytes = (shared_bytes + routed_bytes * expert_coverage + 2.0 * ssm_bytes) / tokens + kv_per_token;
        return std::min(1.0 / (float_time + quantized_time), bytes_per_second / bytes);
    };
    result.prefill_pp128_tok_per_s = prefill(128);
    result.prefill_pp512_tok_per_s = prefill(512);
    result.prefill_context_tok_per_s = prefill(context);
    return result;
}

} // namespace inferpeak
