#include "inferpeak/common.hpp"
#include "inferpeak/gguf_meta.hpp"
#include "calibration.hpp"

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

enum class ComputePath { Fp32, Fp16, Bf16, Quantized };

ComputePath linear_compute_path(std::string_view type) {
    if (type == "F16") return ComputePath::Fp16;
    if (type == "BF16") return ComputePath::Bf16;
    if (quantized_weight(type)) return ComputePath::Quantized;
    return ComputePath::Fp32;
}

} // namespace

ModelEstimate estimate_model(const GgufMeta& model, uint64_t context, const DeviceProfile& profile, KvType kv_type,
                             double vram_reserve_mb, double ram_reserve_mb) {
    if (!context || !model.weight_bytes || !positive_finite(profile.measured_hbm_bw_gbps)) {
        throw std::runtime_error("Estimate requires a positive context, model size and measured memory bandwidth");
    }
    if (!std::isfinite(vram_reserve_mb) || vram_reserve_mb < 0.0 ||
        !std::isfinite(ram_reserve_mb) || ram_reserve_mb < 0.0) {
        throw std::runtime_error("Memory reserve must be finite and >= 0 MiB");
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
    struct AttentionWork {
        double flops_per_pair;
        uint64_t window;
        bool cuda_online;
    };
    std::vector<AttentionWork> attention;
    const bool mla = model.architecture == "deepseek2" || parameter(model, "attention.kv_lora_rank") > 0;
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
            const bool swa = model.architecture == "gemma4" &&
                             parameter(model, "attention.sliding_window_pattern", 0, layer);
            if (swa) {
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
            const auto window = swa ? parameter(model, "attention.sliding_window") : 0;
            const bool online = profile.backend == BackendKind::Cuda && !mla && key == value &&
                (key == 64 || key == 128 || key == 256 || (key == 512 && kv_type == KvType::F16));
            const auto work_width = mla ? checked_add(parameter(model, "attention.key_length_mla", key, layer),
                                                      parameter(model, "attention.value_length_mla", value, layer))
                                        : head_width;
            attention.push_back({2.0 * heads * work_width, window, online});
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
    double fp32_flops = 0.0, fp16_flops = 0.0, bf16_flops = 0.0, quantized_flops = 0.0;
    double tied_output_flops = 0.0;
    auto tied_output_path = ComputePath::Fp32;
    std::set<std::string_view> routed_layers;
    const auto add_work = [&](ComputePath path, double flops) {
        switch (path) {
            case ComputePath::Fp32: fp32_flops += flops; break;
            case ComputePath::Fp16: fp16_flops += flops; break;
            case ComputePath::Bf16: bf16_flops += flops; break;
            case ComputePath::Quantized: quantized_flops += flops; break;
        }
    };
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
        if (routed) {
            routed_bytes = checked_add(routed_bytes, tensor.bytes);
            routed_layers.insert(std::string_view(tensor.name).substr(0, tensor.name.find('.', 4)));
        }
        if (tensor.dimensions.size() < 2 || !std::string_view(tensor.name).ends_with(".weight")) continue;
        double flops = 2.0;
        for (const auto dim : tensor.dimensions) flops *= static_cast<double>(dim);
        const auto path = linear_compute_path(tensor.type);
        if (tensor.name == "token_embd.weight") {
            if (!vocab) vocab = tensor.dimensions[1];
            tied_output_flops = flops;
            tied_output_path = path;
        } else {
            add_work(path, flops * (routed ? active_ratio : 1.0));
            has_output |= tensor.name == "output.weight";
        }
    }
    if (!has_output) add_work(tied_output_path, tied_output_flops);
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
    result.cuda_online_prefill = std::any_of(attention.begin(), attention.end(),
                                            [](const auto& layer) { return layer.cuda_online; });
    result.active_weight_bytes = checked_add(shared_bytes, active_routed_bytes);
    result.active_linear_flops_per_token = fp32_flops + fp16_flops + bf16_flops + quantized_flops;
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
    // profile.vram_total_mb and profile.host_ram_mb are static physical capacities,
    // not live OS/WDDM usable budgets after desktop/driver reserve.
    const double usable_vram_mb = std::max(0.0, profile.vram_total_mb - vram_reserve_mb);
    const double usable_ram_mb = std::max(0.0, profile.host_ram_mb - ram_reserve_mb);
    const double vram_bytes = usable_vram_mb * mib;
    const double host_ram_bytes = usable_ram_mb * mib;
    result.vram_reserve_mb = vram_reserve_mb;
    result.ram_reserve_mb = ram_reserve_mb;
    result.usable_vram_mb = usable_vram_mb;
    result.usable_host_ram_mb = usable_ram_mb;
    result.fits_vram = result.total_bytes <= vram_bytes;
    const double bytes_per_second = profile.measured_hbm_bw_gbps * 1e9;
    if (result.fits_vram) {
        result.placement = "gpu_resident";
        result.decode_tok_per_s = bytes_per_second / checked_add(result.active_weight_bytes, cache_bytes);
    } else if (profile.backend != BackendKind::Cpu && result.mandatory_resident_bytes <= vram_bytes &&
               result.total_bytes - vram_bytes <= host_ram_bytes) {
        result.placement = "hybrid_offload";
        // A uniform placement and routing scenario for CUDA's current-token CPU path.
        const double resident_share = std::clamp((vram_bytes - result.mandatory_resident_bytes) / routed_bytes, 0.0, 1.0);
        const double cold_fraction = 1.0 - resident_share;
        const double cold_weights = active_routed_bytes * cold_fraction;
        const double hot_bytes = result.active_weight_bytes + static_cast<double>(cache_bytes) - cold_weights;
        const double h2d_us = positive_finite(profile.pcie_h2d_latency_us)
            ? profile.pcie_h2d_latency_us : profile.pcie_latency_us;
        const double d2h_us = positive_finite(profile.pcie_d2h_latency_us)
            ? profile.pcie_d2h_latency_us : profile.pcie_latency_us;
        if (profile.backend == BackendKind::Cuda && embedding && positive_finite(profile.pcie_h2d_gbps) &&
            positive_finite(profile.pcie_d2h_gbps) && positive_finite(profile.cpu_q4_gemv_gbps) &&
            positive_finite(h2d_us) && positive_finite(d2h_us)) {
            const double partial_layers = static_cast<double>(routed_layers.size());
            const double cold_layers = partial_layers * -std::expm1(expert_used * std::log1p(-cold_fraction));
            const double activations = 4.0 * embedding;
            const double routes = 8.0 * expert_used; // FP32 weights and int32 indices.
            HybridDecodeTiming timing;
            timing.gpu_us = hot_bytes / (profile.measured_hbm_bw_gbps * 1000);
            timing.host_input_us = partial_layers * (3 * d2h_us + (activations + routes) / (profile.pcie_d2h_gbps * 1000));
            timing.cpu_experts_us = cold_weights / (profile.cpu_q4_gemv_gbps * 1000);
            timing.gpu_output_us = cold_layers * (h2d_us + activations / (profile.pcie_h2d_gbps * 1000));
            const double total_us = timing.gpu_us + timing.host_input_us + timing.cpu_experts_us + timing.gpu_output_us;
            const double rate = 1e6 / total_us;
            if (positive_finite(rate)) {
                result.hybrid_decode_timing = timing;
                result.hybrid_decode_tok_per_s = rate;
                result.decode_tok_per_s = rate;
            }
        }
    }

    const double fp32_tflops = profile.measured_fp32_tflops;
    const bool cpu = profile.backend == BackendKind::Cpu;
    const double fp16_tflops = cpu ? fp32_tflops : profile.measured_fp16_tc_tflops;
    const double bf16_tflops = cpu ? fp32_tflops : profile.measured_bf16_tc_tflops;
    const double quantized_tflops = !cpu && positive_finite(profile.measured_int8_tc_tflops)
        ? profile.measured_int8_tc_tflops : fp16_tflops;
    auto prefill = [&](uint64_t tokens) -> std::optional<double> {
        double fp32_attention = 0.0, fp16_attention = 0.0;
        for (const auto& layer : attention) {
            const auto width = layer.window ? std::min(layer.window, tokens) : tokens;
            const double visible_pairs_per_token = static_cast<double>(width) *
                (1.0 - static_cast<double>(width - 1) / (2.0 * tokens));
            const double work = layer.flops_per_pair * visible_pairs_per_token;
            if (tokens >= 512 && layer.cuda_online) fp16_attention += work;
            else fp32_attention += work;
        }
        double compute_time = 0.0;
        for (const auto& [work, rate] : {std::pair{fp32_flops + fp32_attention, fp32_tflops},
                                        std::pair{fp16_flops + fp16_attention, fp16_tflops},
                                        std::pair{bf16_flops, bf16_tflops},
                                        std::pair{quantized_flops, quantized_tflops}}) {
            if (work <= 0.0) continue;
            if (!positive_finite(rate)) return std::nullopt;
            compute_time += work / (rate * 1e12);
        }
        if (!positive_finite(compute_time)) return std::nullopt;
        // Ideal weight reuse across the prompt, plus KV writes and recurrent state traffic.
        const double expert_coverage = active_ratio < 1.0 ? -std::expm1(tokens * std::log1p(-active_ratio)) : 1.0;
        const double bytes = (shared_bytes + routed_bytes * expert_coverage + 2.0 * ssm_bytes) / tokens + kv_per_token;
        return std::min(1.0 / compute_time, bytes_per_second / bytes);
    };
    result.prefill_pp128_tok_per_s = prefill(128);
    result.prefill_pp512_tok_per_s = prefill(512);
    result.prefill_context_tok_per_s = prefill(context);
    return result;
}

} // namespace inferpeak
