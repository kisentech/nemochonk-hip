#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace nemochonk {

// E2M1 4-bit MXFP4 lookup table (bit 3 = sign)
inline constexpr float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Fast bit-level conversions
inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float ue8m0_to_f32(uint8_t e) {
    if (e == 0) return 0.0f;
    uint32_t u = static_cast<uint32_t>(e) << 23;
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint8_t f32_pow2_to_ue8m0(float s) {
    uint32_t u;
    __builtin_memcpy(&u, &s, sizeof(u));
    return static_cast<uint8_t>((u >> 23) & 0xFFu);
}

// IEEE/OCP FP8 E4M3FN (max = 448.0, bias = 7, no inf, 0x7F/0xFF = NaN)
uint8_t f32_to_fp8_e4m3fn(float x);
float   fp8_e4m3fn_to_f32(uint8_t q);

// CPU reference dequantization of MXFP4 [N, K/2] + ue8m0 [N, K/32] -> float32 [N, K]
void dequant_mxfp4_cpu(const uint8_t * w_u8,
                       const uint8_t * scale_u8,
                       float * out_f32,
                       int N,
                       int K);

// Load-time packing: BF16 [N, K] + F32 qscale_weight [N, K/32] -> FP8 e4m3fn [N, K] + ue8m0 [N, K/32]
void pack_bf16_qscale_to_fp8(const uint16_t * w_bf16,
                              const float * qscale_f32,
                              uint8_t * out_fp8,
                              uint8_t * out_e8m0,
                              int N,
                              int K);

// Load-time packing without qscale_weight: derives per-32-block upward power-of-two ue8m0 scale from amax
void pack_bf16_auto_to_fp8(const uint16_t * w_bf16,
                           uint8_t * out_fp8,
                           uint8_t * out_e8m0,
                           int N,
                           int K);

// CPU reference dequantization of FP8 e4m3fn [N, K] + ue8m0 [N, K/32] -> float32 [N, K]
void dequant_fp8_e8m0_cpu(const uint8_t * w_fp8,
                          const uint8_t * scale_e8m0,
                          float * out_f32,
                          int N,
                          int K);

// Two-tier Host MoE Arena allocator (PLAN.md §1 & §2.4):
//   Arena 1: hipHostMallocMapped (GTT pinned, accessible by CPU H1 and GPU 1 Gen4 x16 DMA)
//   Arena 2: mmap(MAP_ANONYMOUS | MAP_PRIVATE | MAP_POPULATE) (RAM-resident, CPU H1 only, outside GTT budget)
struct HostArena {
    void * ptr           = nullptr;
    size_t bytes         = 0;
    bool   is_gtt        = false;
    bool   is_registered = false;

    bool alloc_gtt_mapped(size_t nbytes);
    bool alloc_anon_ram(size_t nbytes);
    void free();
};

} // namespace nemochonk
