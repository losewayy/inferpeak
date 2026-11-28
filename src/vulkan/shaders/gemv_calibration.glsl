layout(local_size_x = 128) in;
layout(constant_id = 0) const uint ROWS_PER_WG = 1u;

const uint N = 4096u;
const uint K = 4096u;

layout(std430, binding = 0) readonly buffer Weights { uint W[]; };
layout(std430, binding = 1) readonly buffer Scales { uint S[]; };
layout(std430, binding = 2) readonly buffer Activation { uint X[]; };
layout(std430, binding = 3) writeonly buffer Output { float Y[]; };
layout(push_constant) uniform Push { uint M; } pc;

uint signed_q4_bytes(uint nibbles) {
    return (nibbles & 0x07070707u) | (((nibbles & 0x08080808u) * 31u) ^ 0xf8f8f8f8u);
}

int dot4(uint a, uint b) {
#ifdef USE_INTEGER_DOT
    return dotPacked4x8EXT(int(a), int(b));
#else
    int sum = 0;
    for (int shift = 0; shift < 32; shift += 8) {
        sum += bitfieldExtract(int(a), shift, 8) * bitfieldExtract(int(b), shift, 8);
    }
    return sum;
#endif
}

void main() {
    uint batch = min(pc.M, 4u);
    uint token = gl_WorkGroupID.y * batch;
    for (uint r = gl_SubgroupID; r < ROWS_PER_WG; r += gl_NumSubgroups) {
        uint row = gl_WorkGroupID.x * ROWS_PER_WG + r;
        float acc[4] = float[4](0, 0, 0, 0);
        for (uint word = gl_SubgroupInvocationID; word < K / 8u; word += gl_SubgroupSize) {
            uint w = W[row * (K / 8u) + word];
            uint lo = signed_q4_bytes(w & 0x0f0f0f0fu);
            uint hi = signed_q4_bytes((w >> 4u) & 0x0f0f0f0fu);
            uint scale_index = row * (K / 32u) + word / 4u;
            float scale = unpackHalf2x16(S[scale_index / 2u])[scale_index % 2u];
            for (uint m = 0u; m < batch; ++m) {
                uint x = (token + m) * (K / 4u) + (word / 4u) * 8u + word % 4u;
                acc[m] += scale * float(dot4(lo, X[x]) + dot4(hi, X[x + 4u]));
            }
        }
        for (uint m = 0u; m < batch; ++m) {
            float sum = subgroupAdd(acc[m]);
            if (subgroupElect()) Y[(token + m) * N + row] = sum;
        }
    }
}
