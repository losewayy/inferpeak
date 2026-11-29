#pragma once

#include <cstdint>
#include <iterator>

namespace inferpeak {

struct GgmlType { const char* name; uint32_t block, bytes; };
// GGML type IDs index the table. Empty slots are retired encodings.
inline constexpr GgmlType kStandardGgmlTypes[] = {
    {"F32", 1, 4}, {"F16", 1, 2}, {"Q4_0", 32, 18}, {"Q4_1", 32, 20}, {}, {},
    {"Q5_0", 32, 22}, {"Q5_1", 32, 24}, {"Q8_0", 32, 34}, {"Q8_1", 32, 36},
    {"Q2_K", 256, 84}, {"Q3_K", 256, 110}, {"Q4_K", 256, 144}, {"Q5_K", 256, 176},
    {"Q6_K", 256, 210}, {"Q8_K", 256, 292}, {"IQ2_XXS", 256, 66}, {"IQ2_XS", 256, 74},
    {"IQ3_XXS", 256, 98}, {"IQ1_S", 256, 50}, {"IQ4_NL", 32, 18}, {"IQ3_S", 256, 110},
    {"IQ2_S", 256, 82}, {"IQ4_XS", 256, 136}, {"I8", 1, 1}, {"I16", 1, 2}, {"I32", 1, 4},
    {"I64", 1, 8}, {"F64", 1, 8}, {"IQ1_M", 256, 56}, {"BF16", 1, 2}, {}, {}, {},
    {"TQ1_0", 256, 54}, {"TQ2_0", 256, 66}, {}, {}, {}, {"MXFP4", 32, 17},
    {"NVFP4", 64, 36}, {"Q1_0", 128, 18}, {"Q2_0", 64, 18}, {"F8_E4M3", 1, 1},
};
// Custom GGUF IDs registered by FusionRT's weight codec formats.
inline constexpr struct GgmlExtension {
    uint32_t id;
    GgmlType type;
} kGgmlExtensions[] = {
    {142, {"PQ2_0", 128, 34}},
    {143, {"PTQ1_0", 128, 28}},
};

constexpr GgmlType ggml_type(uint64_t id) {
    if (id < std::size(kStandardGgmlTypes)) return kStandardGgmlTypes[id];
    for (const auto& extension : kGgmlExtensions) {
        if (extension.id == id) return extension.type;
    }
    return {};
}

} // namespace inferpeak
