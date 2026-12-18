#include "nemochonk/wtile_mxfp4.hpp"

#include "nemochonk/hip_utils.hpp"

#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace nemochonk {

uint8_t f32_to_fp8_e4m3fn(float x) {
    if (std::isnan(x)) return 0x7Fu;
    uint8_t sign = (x < 0.0f || std::signbit(x)) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (ax == 0.0f) return sign;

    // Subnormal range: < 2^-6 = 0.015625, step = 2^-9 = 1/512
    if (ax < (1.0f / 64.0f)) {
        float scaled = ax * 512.0f;
        int m = static_cast<int>(std::nearbyint(scaled));
        if (m <= 0) return sign;
        if (m >= 8) return static_cast<uint8_t>(sign | 0x08u); // rounded up to smallest normal
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }

    uint32_t u;
    __builtin_memcpy(&u, &ax, sizeof(u));
    // Round to nearest even at bit 20 (3 mantissa bits)
    uint32_t lsb = (u >> 20) & 1u;
    u = (u + 0x7FFFFu + lsb) & 0xFFF00000u;

    int exp_f32 = static_cast<int>((u >> 23) & 0xFFu) - 127;
    int mant    = static_cast<int>((u >> 20) & 0x7u);
    int exp_fp8 = exp_f32 + 7;
    if (exp_fp8 <= 0) return sign;
    if (exp_fp8 >= 15) {
        if (exp_fp8 > 15 || mant >= 7) return static_cast<uint8_t>(sign | 0x7Eu); // clamp to 448.0
    }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(exp_fp8) << 3) | static_cast<uint8_t>(mant));
}

float fp8_e4m3fn_to_f32(uint8_t q) {
    uint8_t sign = q & 0x80u;
    uint8_t exp  = (q >> 3) & 0x0Fu;
    uint8_t mant = q & 0x07u;
    if (exp == 15 && mant == 7) return NAN;
    float val = 0.0f;
    if (exp == 0) {
        val = static_cast<float>(mant) * (1.0f / 512.0f);
    } else {
        uint32_t u = (static_cast<uint32_t>(exp - 7 + 127) << 23) | (static_cast<uint32_t>(mant) << 20);
        __builtin_memcpy(&val, &u, sizeof(val));
    }
    return sign ? -val : val;
}

void dequant_mxfp4_cpu(const uint8_t * w_u8,
                       const uint8_t * scale_u8,
                       float * out_f32,
                       int N,
                       int K) {
    const int K_half   = K / 2;
    const int K_groups = K / 32;
    for (int n = 0; n < N; ++n) {
        const uint8_t * w_row = w_u8 + static_cast<size_t>(n) * K_half;
        const uint8_t * s_row = scale_u8 + static_cast<size_t>(n) * K_groups;
        float * dst = out_f32 + static_cast<size_t>(n) * K;
        for (int g = 0; g < K_groups; ++g) {
            const float sc = ue8m0_to_f32(s_row[g]);
            const uint8_t * gp = w_row + g * 16;
            float * dp = dst + g * 32;
            for (int i = 0; i < 16; ++i) {
                uint8_t byte = gp[i];
                dp[2 * i]     = kE2M1Lut[byte & 0x0Fu] * sc;
                dp[2 * i + 1] = kE2M1Lut[(byte >> 4) & 0x0Fu] * sc;
            }
        }
    }
}

void pack_bf16_qscale_to_fp8(const uint16_t * w_bf16,
                              const float * qscale_f32,
                              uint8_t * out_fp8,
                              uint8_t * out_e8m0,
                              int N,
                              int K) {
    const int K_groups = K / 32;
    for (int n = 0; n < N; ++n) {
        const uint16_t * w_row = w_bf16 + static_cast<size_t>(n) * K;
        const float *    s_row = qscale_f32 + static_cast<size_t>(n) * K_groups;
        uint8_t *        q_row = out_fp8 + static_cast<size_t>(n) * K;
        uint8_t *        e_row = out_e8m0 + static_cast<size_t>(n) * K_groups;
        for (int g = 0; g < K_groups; ++g) {
            const float sc = s_row[g];
            e_row[g] = f32_pow2_to_ue8m0(sc);
            const float inv_sc = (sc == 0.0f) ? 0.0f : (1.0f / sc);
            for (int i = 0; i < 32; ++i) {
                float v = bf16_to_f32(w_row[g * 32 + i]) * inv_sc;
                q_row[g * 32 + i] = f32_to_fp8_e4m3fn(v);
            }
        }
    }
}

void pack_bf16_auto_to_fp8(const uint16_t * w_bf16,
                           uint8_t * out_fp8,
                           uint8_t * out_e8m0,
                           int N,
                           int K) {
    const int K_groups = K / 32;
    for (int n = 0; n < N; ++n) {
        const uint16_t * w_row = w_bf16 + static_cast<size_t>(n) * K;
        uint8_t *        q_row = out_fp8 + static_cast<size_t>(n) * K;
        uint8_t *        e_row = out_e8m0 + static_cast<size_t>(n) * K_groups;
        for (int g = 0; g < K_groups; ++g) {
            const uint16_t * src = w_row + g * 32;
            float amax = 0.0f;
            float vals[32];
            for (int i = 0; i < 32; ++i) {
                float v = bf16_to_f32(src[i]);
                vals[i] = v;
                float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            if (amax == 0.0f) {
                e_row[g] = 0;
                for (int i = 0; i < 32; ++i) q_row[g * 32 + i] = 0;
                continue;
            }
            float raw_sc = amax * (1.0f / 448.0f);
            uint32_t u;
            __builtin_memcpy(&u, &raw_sc, sizeof(u));
            uint32_t exp = (u >> 23) & 0xFFu;
            if ((u & 0x7FFFFFu) != 0u) ++exp;
            if (exp == 0u) exp = 1u;
            if (exp > 254u) exp = 254u;
            e_row[g] = static_cast<uint8_t>(exp);
            const float inv_sc = 1.0f / ue8m0_to_f32(e_row[g]);
            for (int i = 0; i < 32; ++i) {
                q_row[g * 32 + i] = f32_to_fp8_e4m3fn(vals[i] * inv_sc);
            }
        }
    }
}

void dequant_fp8_e8m0_cpu(const uint8_t * w_fp8,
                          const uint8_t * scale_e8m0,
                          float * out_f32,
                          int N,
                          int K) {
    const int K_groups = K / 32;
    for (int n = 0; n < N; ++n) {
        const uint8_t * q_row = w_fp8 + static_cast<size_t>(n) * K;
        const uint8_t * e_row = scale_e8m0 + static_cast<size_t>(n) * K_groups;
        float *         dst   = out_f32 + static_cast<size_t>(n) * K;
        for (int g = 0; g < K_groups; ++g) {
            const float sc = ue8m0_to_f32(e_row[g]);
            for (int i = 0; i < 32; ++i) {
                dst[g * 32 + i] = fp8_e4m3fn_to_f32(q_row[g * 32 + i]) * sc;
            }
        }
    }
}

bool HostArena::alloc_gtt_mapped(size_t nbytes) {
    free();
    if (nbytes == 0) return true;
    hipError_t err = hipHostMalloc(&ptr, nbytes, hipHostMallocMapped);
    if (err != hipSuccess) {
        std::fprintf(stderr, "HostArena::alloc_gtt_mapped(%zu MiB) failed: %s\n",
                     nbytes / (1024 * 1024), hipGetErrorString(err));
        ptr = nullptr;
        return false;
    }
    bytes         = nbytes;
    is_gtt        = true;
    is_registered = false;
    return true;
}

bool HostArena::alloc_anon_ram(size_t nbytes) {
    free();
    if (nbytes == 0) return true;
    void * p = mmap(nullptr, nbytes, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (p == MAP_FAILED) {
        std::fprintf(stderr, "HostArena::alloc_anon_ram(%zu MiB) failed\n",
                     nbytes / (1024 * 1024));
        return false;
    }
    madvise(p, nbytes, MADV_HUGEPAGE);
    ptr           = p;
    bytes         = nbytes;
    is_gtt        = false;
    is_registered = false;
    return true;
}

void HostArena::free() {
    if (!ptr) return;
    if (is_registered) {
        (void)hipHostUnregister(ptr);
        munmap(ptr, bytes);
    } else if (is_gtt) {
        (void)hipHostFree(ptr);
    } else {
        munmap(ptr, bytes);
    }
    ptr           = nullptr;
    bytes         = 0;
    is_gtt        = false;
    is_registered = false;
}

} // namespace nemochonk
