#include "nemochonk/kernels.hpp"

#include <cmath>

namespace nemochonk {

namespace {

__device__ __forceinline__ float d_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t d_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ uint8_t d_f32_to_fp8_e4m3fn(float x) {
    uint32_t sign = (x < 0.0f) ? 0x80u : 0u;
    float ax = fabsf(x);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (ax == 0.0f) return static_cast<uint8_t>(sign);
    if (ax < (1.0f / 64.0f)) {
        int m = static_cast<int>(rintf(ax * 512.0f));
        if (m <= 0) return static_cast<uint8_t>(sign);
        if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint32_t>(m));
    }
    uint32_t u = __float_as_uint(ax);
    uint32_t lsb = (u >> 20) & 1u;
    u = (u + 0x7FFFFu + lsb) & 0xFFF00000u;
    int exp_f32 = static_cast<int>((u >> 23) & 0xFFu) - 127;
    int mant    = static_cast<int>((u >> 20) & 0x7u);
    int exp_fp8 = exp_f32 + 7;
    if (exp_fp8 <= 0) return static_cast<uint8_t>(sign);
    if (exp_fp8 >= 15 && (exp_fp8 > 15 || mant >= 7)) return static_cast<uint8_t>(sign | 0x7Eu);
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp_fp8) << 3) | static_cast<uint32_t>(mant));
}

__device__ __forceinline__ float d_fp8_e4m3fn_to_f32(uint8_t q) {
    uint32_t sign = (q & 0x80u) ? 0x80000000u : 0u;
    uint32_t exp  = (q >> 3) & 0x0Fu;
    uint32_t mant = q & 0x07u;
    if (exp == 0) {
        float v = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ float d_ue8m0_upward_scale(float amax, float floor_val) {
    amax = fmaxf(amax, floor_val);
    float s = amax / 448.0f;
    uint32_t bits = (__float_as_uint(s) + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

// Write FP8 KV cache row (528 bytes): [K e4m3 (256) | V e4m3 (256) | 4 fp32 scales]
// 1 block (128 threads) per (token, part_group in 0..3)
__global__ void dsa_kv_write_fp8_kernel(const uint16_t * __restrict__ k_bf16,
                                        const uint16_t * __restrict__ v_bf16,
                                        uint8_t * __restrict__ kv_cache,
                                        int pos0,
                                        const int32_t * __restrict__ pos0_ptr) {
    if (pos0_ptr) pos0 = *pos0_ptr;
    const int t   = blockIdx.x;
    const int grp = blockIdx.y; // 0: K[0..127], 1: K[128..255], 2: V[0..127], 3: V[128..255]
    const int tid = threadIdx.x; // 0..127

    const uint16_t * src = (grp < 2) ? (k_bf16 + static_cast<size_t>(t) * 256 + (grp & 1) * 128)
                                     : (v_bf16 + static_cast<size_t>(t) * 256 + (grp & 1) * 128);
    const float val = d_bf16_to_f32(src[tid]);

    __shared__ float sh_max[128];
    sh_max[tid] = fabsf(val);
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) sh_max[tid] = fmaxf(sh_max[tid], sh_max[tid + s]);
        __syncthreads();
    }
    const float scale = d_ue8m0_upward_scale(sh_max[0], 0.0f);
    const float inv_s = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    uint8_t * row = kv_cache + static_cast<size_t>(pos0 + t) * 528;
    row[grp * 128 + tid] = d_f32_to_fp8_e4m3fn(val * inv_s);
    if (tid == 0) {
        reinterpret_cast<float *>(row + 512)[grp] = scale;
    }
}

__global__ void dsa_kv_write_bf16_kernel(const uint16_t * __restrict__ k_bf16,
                                         const uint16_t * __restrict__ v_bf16,
                                         uint16_t * __restrict__ kv_cache,
                                         int T, int pos0) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * 256) return;
    const int t = idx / 256;
    const int d = idx % 256;
    uint16_t * row = kv_cache + static_cast<size_t>(pos0 + t) * 512;
    row[d]       = k_bf16[idx];
    row[256 + d] = v_bf16[idx];
}

// Indexer K LayerNorm + FP8 quant + write 132-byte row [128 fp8 | 1 f32 scale]
__global__ void dsa_indexer_k_write_kernel(const uint16_t * __restrict__ k_raw,
                                           const uint16_t * __restrict__ w,
                                           const uint16_t * __restrict__ b,
                                           uint8_t * __restrict__ idx_k_cache,
                                           int pos0, float eps,
                                           const int32_t * __restrict__ pos0_ptr) {
    if (pos0_ptr) pos0 = *pos0_ptr;
    const int t   = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const float x = d_bf16_to_f32(k_raw[static_cast<size_t>(t) * 128 + tid]);

    __shared__ float sh[128];
    sh[tid] = x;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    const float mean = sh[0] / 128.0f;
    __syncthreads();

    const float diff = x - mean;
    sh[tid] = diff * diff;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    const float inv_std = rsqrtf(sh[0] / 128.0f + eps);
    float normed = diff * inv_std * d_bf16_to_f32(w[tid]) + d_bf16_to_f32(b[tid]);
    normed = d_bf16_to_f32(d_f32_to_bf16(normed));
    __syncthreads();

    sh[tid] = fabsf(normed);
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = fmaxf(sh[tid], sh[tid + s]);
        __syncthreads();
    }
    const float scale = d_ue8m0_upward_scale(sh[0], 1e-10f);
    const float inv_s = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    uint8_t * row = idx_k_cache + static_cast<size_t>(pos0 + t) * 132;
    row[tid] = d_f32_to_fp8_e4m3fn(normed * inv_s);
    if (tid == 0) {
        *reinterpret_cast<float *>(row + 128) = scale;
    }
}

// Compute indexer scores [T, total_kv] for 4-head FP8 ReLU dot product.
// Supports fixed-grid / grid-stride mode (pos0_ptr != nullptr) for HIP Graph capture at pos >= 2048!
__global__ void dsa_indexer_scores_kernel(const uint16_t * __restrict__ q_idx,
                                          const uint16_t * __restrict__ w_idx,
                                          const uint8_t * __restrict__ idx_k_cache,
                                          float * __restrict__ scores_out,
                                          int pos0, int total_kv,
                                          const int32_t * __restrict__ pos0_ptr) {
    if (pos0_ptr) {
        pos0     = *pos0_ptr;
        total_kv = pos0 + 1;
    }
    const int t = blockIdx.x;

    // Quantize q_idx[t, 0..3, 0..127] to FP8 then cache dequantized FP32 in LDS (2 KiB)
    __shared__ float sh_q[4][128];
    __shared__ float sh_weff[4];

    if (threadIdx.x < 128) {
        const int d = threadIdx.x;
        constexpr float kWScale = 0.04419417382415922f; // 128^-0.5 * 4^-0.5
        __shared__ float sh_tmp[128];
        for (int h = 0; h < 4; ++h) {
            float v = d_bf16_to_f32(q_idx[(static_cast<size_t>(t) * 4 + h) * 128 + d]);
            sh_tmp[d] = fabsf(v);
            __syncthreads();
            for (int r = 64; r > 0; r >>= 1) {
                if (d < r) sh_tmp[d] = fmaxf(sh_tmp[d], sh_tmp[d + r]);
                __syncthreads();
            }
            float q_sc = d_ue8m0_upward_scale(sh_tmp[0], 1e-10f);
            float inv  = (q_sc == 0.0f) ? 0.0f : (1.0f / q_sc);
            sh_q[h][d] = d_fp8_e4m3fn_to_f32(d_f32_to_fp8_e4m3fn(v * inv));
            if (d == 0) {
                sh_weff[h] = d_bf16_to_f32(w_idx[static_cast<size_t>(t) * 4 + h]) * q_sc * kWScale;
            }
            __syncthreads();
        }
    } else {
        for (int h = 0; h < 4; ++h) {
            __syncthreads();
            for (int r = 64; r > 0; r >>= 1) __syncthreads();
            __syncthreads();
        }
    }

    const int stride = gridDim.y * blockDim.x;
    for (int s = blockIdx.y * blockDim.x + threadIdx.x; s < total_kv; s += stride) {
        if (s > pos0 + t) {
            scores_out[static_cast<size_t>(t) * total_kv + s] = -INFINITY;
            continue;
        }

        const uint8_t * k_row = idx_k_cache + static_cast<size_t>(s) * 132;
        const uint32_t * k32  = reinterpret_cast<const uint32_t *>(k_row);
        const float k_sc      = *reinterpret_cast<const float *>(k_row + 128);

        float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
        #pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            const uint32_t p = k32[j];
            const float k0 = d_fp8_e4m3fn_to_f32( p        & 0xFFu);
            const float k1 = d_fp8_e4m3fn_to_f32((p >>  8) & 0xFFu);
            const float k2 = d_fp8_e4m3fn_to_f32((p >> 16) & 0xFFu);
            const float k3 = d_fp8_e4m3fn_to_f32((p >> 24) & 0xFFu);
            const int d = j * 4;
            dot0 = fmaf(sh_q[0][d + 0], k0, fmaf(sh_q[0][d + 1], k1, fmaf(sh_q[0][d + 2], k2, fmaf(sh_q[0][d + 3], k3, dot0))));
            dot1 = fmaf(sh_q[1][d + 0], k0, fmaf(sh_q[1][d + 1], k1, fmaf(sh_q[1][d + 2], k2, fmaf(sh_q[1][d + 3], k3, dot1))));
            dot2 = fmaf(sh_q[2][d + 0], k0, fmaf(sh_q[2][d + 1], k1, fmaf(sh_q[2][d + 2], k2, fmaf(sh_q[2][d + 3], k3, dot2))));
            dot3 = fmaf(sh_q[3][d + 0], k0, fmaf(sh_q[3][d + 1], k1, fmaf(sh_q[3][d + 2], k2, fmaf(sh_q[3][d + 3], k3, dot3))));
        }
        float total = fmaf(sh_weff[0], fmaxf(0.0f, dot0),
                      fmaf(sh_weff[1], fmaxf(0.0f, dot1),
                      fmaf(sh_weff[2], fmaxf(0.0f, dot2),
                           sh_weff[3] * fmaxf(0.0f, dot3))));
        scores_out[static_cast<size_t>(t) * total_kv + s] = k_sc * total;
    }
}

// Fast 100% deterministic parallel top-K selector on GPU (called when total_kv > 2048).
// P4: 1024 threads/block + 3-pass 256-bin histogram narrowing (16.7M x narrowing in 3 passes!)
// + early-exit binary search + 1024-thread parallel deterministic gather.
__global__ void dsa_indexer_topk_kernel(const float * __restrict__ scores,
                                        int32_t * __restrict__ topk_indices,
                                        int pos0, int total_kv, int K_top,
                                        const int32_t * __restrict__ pos0_ptr) {
    if (pos0_ptr) {
        pos0     = *pos0_ptr;
        total_kv = pos0 + 1;
    }
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..1023
    const int causal_len = pos0 + t + 1;
    const float * sc = scores + static_cast<size_t>(t) * total_kv;
    int32_t * dst = topk_indices + static_cast<size_t>(t) * K_top;

    if (causal_len <= K_top) {
        for (int i = tid; i < K_top; i += blockDim.x) {
            dst[i] = (i < causal_len) ? i : -1;
        }
        return;
    }

    // 1. Find min/max score over [0..causal_len-1]
    float local_lo = INFINITY, local_hi = -INFINITY;
    for (int i = tid; i < causal_len; i += blockDim.x) {
        float v = sc[i];
        local_lo = fminf(local_lo, v);
        local_hi = fmaxf(local_hi, v);
    }
    __shared__ float sh_lo[1024], sh_hi[1024];
    sh_lo[tid] = local_lo;
    sh_hi[tid] = local_hi;
    __syncthreads();
    for (int s = 512; s > 0; s >>= 1) {
        if (tid < s) {
            sh_lo[tid] = fminf(sh_lo[tid], sh_lo[tid + s]);
            sh_hi[tid] = fmaxf(sh_hi[tid], sh_hi[tid + s]);
        }
        __syncthreads();
    }
    float lo = sh_lo[0], hi = sh_hi[0];

    __shared__ int32_t sh_hist[256];
    __shared__ int32_t sh_above;
    __shared__ float   sh_range[2];

    // 2. Three-pass 256-bin histogram narrowing (narrows [lo, hi] by ~16.7Mx in 3 passes!)
    for (int pass = 0; pass < 3; ++pass) {
        if (hi <= lo) break;
        if (tid < 256) sh_hist[tid] = 0;
        if (tid == 0)  sh_above = 0;
        __syncthreads();

        const float inv_span = 256.0f / (hi - lo);
        for (int i = tid; i < causal_len; i += blockDim.x) {
            float v = sc[i];
            if (v > hi) {
                atomicAdd(&sh_above, 1);
            } else if (v >= lo) {
                int b = static_cast<int>((v - lo) * inv_span);
                if (b < 0) b = 0;
                else if (b > 255) b = 255;
                atomicAdd(&sh_hist[b], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int acc = sh_above;
            int target_b = 0;
            for (int b = 255; b >= 0; --b) {
                acc += sh_hist[b];
                if (acc >= K_top) {
                    target_b = b;
                    break;
                }
            }
            float step = (hi - lo) * (1.0f / 256.0f);
            float new_lo = (target_b == 0)   ? lo : (lo + (static_cast<float>(target_b) - 0.5f) * step);
            float new_hi = (target_b == 255) ? hi : (lo + (static_cast<float>(target_b) + 1.5f) * step);
            sh_range[0] = new_lo;
            sh_range[1] = new_hi;
        }
        __syncthreads();
        lo = sh_range[0];
        hi = sh_range[1];
    }

    // 3. Refine with early-exit binary search (usually 0-2 iterations after 3 histogram passes!)
    __shared__ int32_t sh_cnt[1024];
    for (int iter = 0; iter < 14; ++iter) {
        float mid = 0.5f * (lo + hi);
        if (mid == lo || mid == hi) break;
        int cnt = 0;
        for (int i = tid; i < causal_len; i += blockDim.x) {
            if (sc[i] > mid) ++cnt;
        }
        sh_cnt[tid] = cnt;
        __syncthreads();
        for (int s = 512; s > 0; s >>= 1) {
            if (tid < s) sh_cnt[tid] += sh_cnt[tid + s];
            __syncthreads();
        }
        if (sh_cnt[0] == K_top) {
            lo = hi = mid;
            break;
        }
        if (sh_cnt[0] > K_top) lo = mid;
        else                   hi = mid;
        __syncthreads();
    }
    const float thresh = hi;

    // 4. 1024-thread parallel deterministic gather (exact ascending index order)
    const int c_beg = (causal_len * tid) / 1024;
    const int c_end = (causal_len * (tid + 1)) / 1024;
    int my_gt = 0, my_eq = 0;
    for (int i = c_beg; i < c_end; ++i) {
        float v = sc[i];
        if (v > thresh) ++my_gt;
        else if (v >= lo) ++my_eq;
    }

    __shared__ int32_t sh_gt[1025];
    __shared__ int32_t sh_eq[1025];
    sh_gt[tid] = my_gt;
    sh_eq[tid] = my_eq;
    __syncthreads();

    if (tid == 0) {
        int s_gt = 0, s_eq = 0;
        for (int i = 0; i < 1024; ++i) {
            int g = sh_gt[i];
            int e = sh_eq[i];
            sh_gt[i] = s_gt;
            sh_eq[i] = s_eq;
            s_gt += g;
            s_eq += e;
        }
        sh_gt[1024] = s_gt;
        sh_eq[1024] = s_eq;
    }
    __syncthreads();

    const int total_gt = sh_gt[1024];
    int p_gt = sh_gt[tid];
    int p_eq = total_gt + sh_eq[tid];
    for (int i = c_beg; i < c_end; ++i) {
        float v = sc[i];
        if (v > thresh) {
            if (p_gt < K_top) dst[p_gt++] = i;
        } else if (v >= lo) {
            if (p_eq < K_top) dst[p_eq++] = i;
        }
    }

    const int total_filled = total_gt + sh_eq[1024];
    if (total_filled < K_top) {
        for (int i = total_filled + tid; i < K_top; i += blockDim.x) {
            dst[i] = -1;
        }
    }
}

// Fast Wave32 (32 lanes x 8 dims = 256, ZERO __syncthreads(), 64-bit loads) Sparse MQA forward kernel!
template <bool FP8_KV>
__global__ void dsa_mqa_fwd_kernel(const uint16_t * __restrict__ q_bf16,
                                   const void * __restrict__ kv_cache_void,
                                   const int32_t * __restrict__ topk_indices,
                                   uint16_t * __restrict__ out_bf16,
                                   int H, int pos0, int K_top,
                                   const int32_t * __restrict__ pos0_ptr) {
    if (pos0_ptr) pos0 = *pos0_ptr;
    const int th   = blockIdx.x;
    const int t    = th / H;
    const int h    = th % H;
    const int lane = threadIdx.x; // 0..31, handles dims [8*lane .. 8*lane+7]

    const uint4 qv4 = *reinterpret_cast<const uint4 *>(q_bf16 + (static_cast<size_t>(t) * H + h) * 256 + lane * 8);
    float qv[8] = {
        d_bf16_to_f32(qv4.x & 0xFFFFu), d_bf16_to_f32(qv4.x >> 16),
        d_bf16_to_f32(qv4.y & 0xFFFFu), d_bf16_to_f32(qv4.y >> 16),
        d_bf16_to_f32(qv4.z & 0xFFFFu), d_bf16_to_f32(qv4.z >> 16),
        d_bf16_to_f32(qv4.w & 0xFFFFu), d_bf16_to_f32(qv4.w >> 16)
    };

    const int n_steps = (topk_indices == nullptr) ? (pos0 + t + 1) : K_top;
    const int32_t * idx_row = (topk_indices == nullptr) ? nullptr : (topk_indices + static_cast<size_t>(t) * K_top);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_val = -INFINITY;
    float l_val = 0.0f;
    constexpr float kScale = 0.0625f; // 1 / sqrt(256)
    const int g = (lane * 8) >> 7;    // 0 for [0..127], 1 for [128..255]

    for (int step = 0; step < n_steps; ++step) {
        const int kv_pos = (idx_row == nullptr) ? step : idx_row[step];
        if (kv_pos < 0 || kv_pos > pos0 + t) continue;

        float kv[8], vv[8];
        if constexpr (FP8_KV) {
            const uint8_t * row = static_cast<const uint8_t *>(kv_cache_void) + static_cast<size_t>(kv_pos) * 528;
            const float * scales = reinterpret_cast<const float *>(row + 512);
            const float k_sc = scales[g];
            const float v_sc = scales[2 + g];
            const uint2 kr = *reinterpret_cast<const uint2 *>(row + lane * 8);
            const uint2 vr = *reinterpret_cast<const uint2 *>(row + 256 + lane * 8);
            kv[0] = d_fp8_e4m3fn_to_f32( kr.x        & 0xFFu) * k_sc;
            kv[1] = d_fp8_e4m3fn_to_f32((kr.x >>  8) & 0xFFu) * k_sc;
            kv[2] = d_fp8_e4m3fn_to_f32((kr.x >> 16) & 0xFFu) * k_sc;
            kv[3] = d_fp8_e4m3fn_to_f32((kr.x >> 24) & 0xFFu) * k_sc;
            kv[4] = d_fp8_e4m3fn_to_f32( kr.y        & 0xFFu) * k_sc;
            kv[5] = d_fp8_e4m3fn_to_f32((kr.y >>  8) & 0xFFu) * k_sc;
            kv[6] = d_fp8_e4m3fn_to_f32((kr.y >> 16) & 0xFFu) * k_sc;
            kv[7] = d_fp8_e4m3fn_to_f32((kr.y >> 24) & 0xFFu) * k_sc;

            vv[0] = d_fp8_e4m3fn_to_f32( vr.x        & 0xFFu) * v_sc;
            vv[1] = d_fp8_e4m3fn_to_f32((vr.x >>  8) & 0xFFu) * v_sc;
            vv[2] = d_fp8_e4m3fn_to_f32((vr.x >> 16) & 0xFFu) * v_sc;
            vv[3] = d_fp8_e4m3fn_to_f32((vr.x >> 24) & 0xFFu) * v_sc;
            vv[4] = d_fp8_e4m3fn_to_f32( vr.y        & 0xFFu) * v_sc;
            vv[5] = d_fp8_e4m3fn_to_f32((vr.y >>  8) & 0xFFu) * v_sc;
            vv[6] = d_fp8_e4m3fn_to_f32((vr.y >> 16) & 0xFFu) * v_sc;
            vv[7] = d_fp8_e4m3fn_to_f32((vr.y >> 24) & 0xFFu) * v_sc;
        } else {
            const uint16_t * row = static_cast<const uint16_t *>(kv_cache_void) + static_cast<size_t>(kv_pos) * 512;
            const uint4 kr = *reinterpret_cast<const uint4 *>(row + lane * 8);
            const uint4 vr = *reinterpret_cast<const uint4 *>(row + 256 + lane * 8);
            kv[0] = d_bf16_to_f32(kr.x & 0xFFFFu); kv[1] = d_bf16_to_f32(kr.x >> 16);
            kv[2] = d_bf16_to_f32(kr.y & 0xFFFFu); kv[3] = d_bf16_to_f32(kr.y >> 16);
            kv[4] = d_bf16_to_f32(kr.z & 0xFFFFu); kv[5] = d_bf16_to_f32(kr.z >> 16);
            kv[6] = d_bf16_to_f32(kr.w & 0xFFFFu); kv[7] = d_bf16_to_f32(kr.w >> 16);
            vv[0] = d_bf16_to_f32(vr.x & 0xFFFFu); vv[1] = d_bf16_to_f32(vr.x >> 16);
            vv[2] = d_bf16_to_f32(vr.y & 0xFFFFu); vv[3] = d_bf16_to_f32(vr.y >> 16);
            vv[4] = d_bf16_to_f32(vr.z & 0xFFFFu); vv[5] = d_bf16_to_f32(vr.z >> 16);
            vv[6] = d_bf16_to_f32(vr.w & 0xFFFFu); vv[7] = d_bf16_to_f32(vr.w >> 16);
        }

        float dot = fmaf(qv[0], kv[0], fmaf(qv[1], kv[1], fmaf(qv[2], kv[2], fmaf(qv[3], kv[3],
                    fmaf(qv[4], kv[4], fmaf(qv[5], kv[5], fmaf(qv[6], kv[6], qv[7] * kv[7])))))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);

        const float score = dot * kScale;
        const float m_new = fmaxf(m_val, score);
        const float alpha = expf(m_val - m_new);
        const float p     = expf(score - m_new);
        l_val = l_val * alpha + p;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(acc[i], alpha, p * vv[i]);
        }
        m_val = m_new;
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    uint16_t * dst = out_bf16 + (static_cast<size_t>(t) * H + h) * 256 + lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[i] = d_f32_to_bf16(acc[i] * inv_l);
    }
}

// Split-KV FlashDecoding Stage 1 (T=1, FP8 KV, N_SPLITS=16):
// grid = (H, N_SPLITS), block = (32) -> 160 waves on GPU 0, 96 waves on GPU 1, ZERO __syncthreads()!
// Each split writes [m_val, l_val, acc[0..255]] (258 floats) into split_buf[(h * N_SPLITS + s) * 258].
static constexpr int kDsaSplitK = 16;

__global__ void dsa_mqa_splitk_fp8_kernel(const uint16_t * __restrict__ q_bf16,
                                          const uint8_t * __restrict__ kv_cache_u8,
                                          const int32_t * __restrict__ topk_indices,
                                          float * __restrict__ split_buf,
                                          int pos0, int K_top,
                                          const int32_t * __restrict__ pos0_ptr) {
    if (pos0_ptr) pos0 = *pos0_ptr;
    const int h    = blockIdx.x;
    const int s    = blockIdx.y; // 0..kDsaSplitK-1
    const int lane = threadIdx.x; // 0..31

    const uint4 qv4 = *reinterpret_cast<const uint4 *>(q_bf16 + static_cast<size_t>(h) * 256 + lane * 8);
    float qv[8] = {
        d_bf16_to_f32(qv4.x & 0xFFFFu), d_bf16_to_f32(qv4.x >> 16),
        d_bf16_to_f32(qv4.y & 0xFFFFu), d_bf16_to_f32(qv4.y >> 16),
        d_bf16_to_f32(qv4.z & 0xFFFFu), d_bf16_to_f32(qv4.z >> 16),
        d_bf16_to_f32(qv4.w & 0xFFFFu), d_bf16_to_f32(qv4.w >> 16)
    };

    const int n_steps = (topk_indices == nullptr) ? (pos0 + 1) : K_top;
    const int s_beg   = (n_steps * s) / kDsaSplitK;
    const int s_end   = (n_steps * (s + 1)) / kDsaSplitK;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_val = -INFINITY;
    float l_val = 0.0f;
    constexpr float kScale = 0.0625f;
    const int g = (lane * 8) >> 7;

    for (int step = s_beg; step < s_end; ++step) {
        const int kv_pos = (topk_indices == nullptr) ? step : topk_indices[step];
        if (kv_pos < 0 || kv_pos > pos0) continue;

        const uint8_t * row = kv_cache_u8 + static_cast<size_t>(kv_pos) * 528;
        const float * scales = reinterpret_cast<const float *>(row + 512);
        const float k_sc = scales[g];
        const float v_sc = scales[2 + g];
        const uint2 kr = *reinterpret_cast<const uint2 *>(row + lane * 8);
        const uint2 vr = *reinterpret_cast<const uint2 *>(row + 256 + lane * 8);

        float kv[8] = {
            d_fp8_e4m3fn_to_f32( kr.x        & 0xFFu) * k_sc,
            d_fp8_e4m3fn_to_f32((kr.x >>  8) & 0xFFu) * k_sc,
            d_fp8_e4m3fn_to_f32((kr.x >> 16) & 0xFFu) * k_sc,
            d_fp8_e4m3fn_to_f32((kr.x >> 24) & 0xFFu) * k_sc,
            d_fp8_e4m3fn_to_f32( kr.y        & 0xFFu) * k_sc,
            d_fp8_e4m3fn_to_f32((kr.y >>  8) & 0xFFu) * k_sc,
            d_fp8_e4m3fn_to_f32((kr.y >> 16) & 0xFFu) * k_sc,
            d_fp8_e4m3fn_to_f32((kr.y >> 24) & 0xFFu) * k_sc
        };
        float vv[8] = {
            d_fp8_e4m3fn_to_f32( vr.x        & 0xFFu) * v_sc,
            d_fp8_e4m3fn_to_f32((vr.x >>  8) & 0xFFu) * v_sc,
            d_fp8_e4m3fn_to_f32((vr.x >> 16) & 0xFFu) * v_sc,
            d_fp8_e4m3fn_to_f32((vr.x >> 24) & 0xFFu) * v_sc,
            d_fp8_e4m3fn_to_f32( vr.y        & 0xFFu) * v_sc,
            d_fp8_e4m3fn_to_f32((vr.y >>  8) & 0xFFu) * v_sc,
            d_fp8_e4m3fn_to_f32((vr.y >> 16) & 0xFFu) * v_sc,
            d_fp8_e4m3fn_to_f32((vr.y >> 24) & 0xFFu) * v_sc
        };

        float dot = fmaf(qv[0], kv[0], fmaf(qv[1], kv[1], fmaf(qv[2], kv[2], fmaf(qv[3], kv[3],
                    fmaf(qv[4], kv[4], fmaf(qv[5], kv[5], fmaf(qv[6], kv[6], qv[7] * kv[7])))))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);

        const float score = dot * kScale;
        const float m_new = fmaxf(m_val, score);
        const float alpha = expf(m_val - m_new);
        const float p     = expf(score - m_new);
        l_val = l_val * alpha + p;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(acc[i], alpha, p * vv[i]);
        }
        m_val = m_new;
    }

    float * dst = split_buf + static_cast<size_t>(h * kDsaSplitK + s) * 258;
    if (lane == 0) {
        dst[0] = m_val;
        dst[1] = l_val;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[2 + lane * 8 + i] = acc[i];
    }
}

// Split-KV FlashDecoding Stage 2: deterministic fixed-order reduction over s = 0..kDsaSplitK-1!
__global__ void dsa_mqa_reduce_kernel(const float * __restrict__ split_buf,
                                      uint16_t * __restrict__ out_bf16) {
    const int h    = blockIdx.x;
    const int lane = threadIdx.x; // 0..31

    float m_max = -INFINITY;
    #pragma unroll
    for (int s = 0; s < kDsaSplitK; ++s) {
        float ms = split_buf[static_cast<size_t>(h * kDsaSplitK + s) * 258 + 0];
        m_max = fmaxf(m_max, ms);
    }

    float l_tot = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int s = 0; s < kDsaSplitK; ++s) {
        const float * src = split_buf + static_cast<size_t>(h * kDsaSplitK + s) * 258;
        const float ms = src[0];
        const float ls = src[1];
        if (ls > 0.0f) {
            const float w = expf(ms - m_max);
            l_tot = fmaf(ls, w, l_tot);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] = fmaf(src[2 + lane * 8 + i], w, acc[i]);
            }
        }
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    uint16_t * dst = out_bf16 + static_cast<size_t>(h) * 256 + lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[i] = d_f32_to_bf16(acc[i] * inv_l);
    }
}

} // namespace

void launch_dsa_kv_write_fp8(const uint16_t * k_bf16,
                             const uint16_t * v_bf16,
                             uint8_t * kv_cache_u8,
                             int T, int pos0, hipStream_t stream,
                             const int32_t * pos0_ptr) {
    hipLaunchKernelGGL(dsa_kv_write_fp8_kernel, dim3(T, 4), dim3(128), 0, stream,
                       k_bf16, v_bf16, kv_cache_u8, pos0, pos0_ptr);
}

void launch_dsa_kv_write_bf16(const uint16_t * k_bf16,
                              const uint16_t * v_bf16,
                              uint16_t * kv_cache_bf16,
                              int T, int pos0, hipStream_t stream) {
    int total = T * 256;
    hipLaunchKernelGGL(dsa_kv_write_bf16_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                       k_bf16, v_bf16, kv_cache_bf16, T, pos0);
}

void launch_dsa_indexer_k_write(const uint16_t * k_raw,
                                const uint16_t * k_norm_w,
                                const uint16_t * k_norm_b,
                                uint8_t * idx_k_cache,
                                int T, int pos0, float eps, hipStream_t stream,
                                const int32_t * pos0_ptr) {
    hipLaunchKernelGGL(dsa_indexer_k_write_kernel, dim3(T), dim3(128), 0, stream,
                       k_raw, k_norm_w, k_norm_b, idx_k_cache, pos0, eps, pos0_ptr);
}

void launch_dsa_indexer_scores(const uint16_t * q_idx,
                               const uint16_t * w_idx,
                               const uint8_t * idx_k_cache,
                               float * scores_out,
                               int T, int pos0, int total_kv, hipStream_t stream,
                               const int32_t * pos0_ptr) {
    const int grid_y = pos0_ptr ? 128 : ((total_kv + 255) / 256);
    hipLaunchKernelGGL(dsa_indexer_scores_kernel, dim3(T, grid_y), dim3(256), 0, stream,
                       q_idx, w_idx, idx_k_cache, scores_out, pos0, total_kv, pos0_ptr);
}

void launch_dsa_indexer_topk(const float * scores,
                             int32_t * topk_indices,
                             int T, int pos0, int total_kv, int K_top, hipStream_t stream,
                             const int32_t * pos0_ptr) {
    hipLaunchKernelGGL(dsa_indexer_topk_kernel, dim3(T), dim3(1024), 0, stream,
                       scores, topk_indices, pos0, total_kv, K_top, pos0_ptr);
}

void launch_dsa_mqa_fwd_fp8(const uint16_t * q_bf16,
                            const uint8_t * kv_cache_u8,
                            const int32_t * topk_indices,
                            uint16_t * out_bf16,
                            int T, int H, int pos0, int K_top, hipStream_t stream,
                            const int32_t * pos0_ptr,
                            float * split_buf) {
    if (T == 1 && split_buf != nullptr && (topk_indices != nullptr || (pos0_ptr == nullptr && pos0 >= 256))) {
        hipLaunchKernelGGL(dsa_mqa_splitk_fp8_kernel, dim3(H, kDsaSplitK), dim3(32), 0, stream,
                           q_bf16, kv_cache_u8, topk_indices, split_buf, pos0, K_top, pos0_ptr);
        hipLaunchKernelGGL(dsa_mqa_reduce_kernel, dim3(H), dim3(32), 0, stream,
                           split_buf, out_bf16);
        return;
    }
    hipLaunchKernelGGL(dsa_mqa_fwd_kernel<true>, dim3(T * H), dim3(32), 0, stream,
                       q_bf16, kv_cache_u8, topk_indices, out_bf16, H, pos0, K_top, pos0_ptr);
}

void launch_dsa_mqa_fwd_bf16(const uint16_t * q_bf16,
                             const uint16_t * kv_cache_bf16,
                             const int32_t * topk_indices,
                             uint16_t * out_bf16,
                             int T, int H, int pos0, int K_top, hipStream_t stream) {
    hipLaunchKernelGGL(dsa_mqa_fwd_kernel<false>, dim3(T * H), dim3(32), 0, stream,
                       q_bf16, kv_cache_bf16, topk_indices, out_bf16, H, pos0, K_top, nullptr);
}

} // namespace nemochonk
