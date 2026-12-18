#include "nemochonk/kernels.hpp"

#include <cmath>

namespace nemochonk {

namespace {

__device__ __constant__ float kMoeE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

__device__ __forceinline__ float d_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t d_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float d_ue8m0_to_f32(uint8_t e) {
    return (e == 0) ? 0.0f : __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Deterministic sigmoid + router_biases top-K routing (1 block = 512 threads per token).
__global__ void moe_router_topk_kernel(const float * __restrict__ logits,
                                       const float * __restrict__ biases,
                                       int32_t * __restrict__ out_ids,
                                       float * __restrict__ out_weights,
                                       int E, int K_top, float routed_scale) {
    const int t = blockIdx.x;
    const int e = threadIdx.x; // 0..511

    __shared__ float sh_scores[512];
    __shared__ float sh_keys[512];

    if (e < E) {
        float sc = d_sigmoid(logits[static_cast<size_t>(t) * E + e]);
        sh_scores[e] = sc;
        sh_keys[e]   = sc + biases[e];
    }
    __syncthreads();

    if (e == 0) {
        int32_t * dst_ids = out_ids + static_cast<size_t>(t) * K_top;
        float *   dst_w   = out_weights + static_cast<size_t>(t) * K_top;
        float sum_w = 0.0f;
        for (int k = 0; k < K_top; ++k) {
            int best_e = 0;
            float best_k = -INFINITY;
            for (int i = 0; i < E; ++i) {
                float ki = sh_keys[i];
                if (ki > best_k) {
                    best_k = ki;
                    best_e = i;
                }
            }
            dst_ids[k] = best_e;
            float w = sh_scores[best_e];
            dst_w[k] = w;
            sum_w += w;
            sh_keys[best_e] = -INFINITY;
        }
        const float mul = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
        for (int k = 0; k < K_top; ++k) {
            dst_w[k] *= mul;
        }
    }
}

// Stage 1: w1 [I_exp, H_lat/2] + clamped_relu2 -> scratch_h [T, K_top, I_exp] (BF16).
// 1 wave (32 lanes) per output row i in [0..I_exp-1] for (t, k_i).
__global__ void mxfp4_moe_w1_act_kernel(const uint16_t * __restrict__ latent,
                                        const int32_t * __restrict__ topk_ids,
                                        const uint8_t * __restrict__ w1_all,
                                        const uint8_t * __restrict__ s1_all,
                                        uint16_t * __restrict__ scratch_h,
                                        int T, int K_top, int k_start, int k_cnt, int H_lat, int I_exp) {
    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..7
    const int i    = blockIdx.x * blockDim.y + warp;
    const int idx  = blockIdx.y;  // t * k_cnt + (k_i - k_start)
    if (i >= I_exp || idx >= T * k_cnt) return;

    const int t   = idx / k_cnt;
    const int k_i = k_start + (idx % k_cnt);
    const int tk  = t * K_top + k_i;
    const int eid = topk_ids[tk];

    const size_t w_stride = static_cast<size_t>(I_exp) * (H_lat / 2);
    const size_t s_stride = static_cast<size_t>(I_exp) * (H_lat / 32);
    const int K_groups    = H_lat / 32; // 24

    const uint8_t * w_row = w1_all + static_cast<size_t>(eid) * w_stride + static_cast<size_t>(i) * (H_lat / 2);
    const uint8_t * s_row = s1_all + static_cast<size_t>(eid) * s_stride + static_cast<size_t>(i) * K_groups;
    const uint16_t * x_row = latent + static_cast<size_t>(t) * H_lat;

    float acc = 0.0f;
    for (int g = lane; g < K_groups; g += 32) {
        const float sc = d_ue8m0_to_f32(s_row[g]);
        const uint4 raw = *reinterpret_cast<const uint4 *>(w_row + g * 16);
        const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
        const uint4 * x8 = reinterpret_cast<const uint4 *>(x_row + g * 32);
        float gsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t w4 = ws[j];
            uint4 xv = x8[j];
            gsum = fmaf(d_bf16_to_f32(xv.x & 0xFFFFu), kMoeE2M1Lut[ w4        & 0xFu], gsum);
            gsum = fmaf(d_bf16_to_f32(xv.x >> 16),      kMoeE2M1Lut[(w4 >>  4) & 0xFu], gsum);
            gsum = fmaf(d_bf16_to_f32(xv.y & 0xFFFFu), kMoeE2M1Lut[(w4 >>  8) & 0xFu], gsum);
            gsum = fmaf(d_bf16_to_f32(xv.y >> 16),      kMoeE2M1Lut[(w4 >> 12) & 0xFu], gsum);
            gsum = fmaf(d_bf16_to_f32(xv.z & 0xFFFFu), kMoeE2M1Lut[(w4 >> 16) & 0xFu], gsum);
            gsum = fmaf(d_bf16_to_f32(xv.z >> 16),      kMoeE2M1Lut[(w4 >> 20) & 0xFu], gsum);
            gsum = fmaf(d_bf16_to_f32(xv.w & 0xFFFFu), kMoeE2M1Lut[(w4 >> 24) & 0xFu], gsum);
            gsum = fmaf(d_bf16_to_f32(xv.w >> 16),      kMoeE2M1Lut[(w4 >> 28) & 0xFu], gsum);
        }
        acc = fmaf(gsum, sc, acc);
    }

    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) {
        float c = 16.0f * tanhf(acc * 0.0625f);
        float c_bf16 = d_bf16_to_f32(d_f32_to_bf16(c));
        float r = fmaxf(0.0f, c_bf16);
        scratch_h[static_cast<size_t>(tk) * I_exp + i] = d_f32_to_bf16(r * r);
    }
}

// Stage 2: w2 [H_lat, I_exp/2] + deterministic weighted sum over k_i = 0..K_top-1 -> out_bf16 [T, H_lat].
// Zero float atomicAdd: 1 wave computes 1 output dimension d across all K_top experts in fixed order!
__global__ void mxfp4_moe_w2_sum_kernel(const uint16_t * __restrict__ scratch_h,
                                        const int32_t * __restrict__ topk_ids,
                                        const float * __restrict__ topk_w,
                                        const uint8_t * __restrict__ w2_all,
                                        const uint8_t * __restrict__ s2_all,
                                        uint16_t * __restrict__ out_bf16,
                                        int T, int K_top, int k_start, int k_end, int H_lat, int I_exp) {
    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..7
    const int d    = blockIdx.x * blockDim.y + warp;
    const int t    = blockIdx.y;
    if (d >= H_lat || t >= T) return;

    const size_t w_stride = static_cast<size_t>(H_lat) * (I_exp / 2);
    const size_t s_stride = static_cast<size_t>(H_lat) * (I_exp / 32);
    const int K_groups    = I_exp / 32; // 128

    float total = 0.0f;
    for (int k_i = k_start; k_i < k_end; ++k_i) {
        const int tk  = t * K_top + k_i;
        const int eid = topk_ids[tk];
        const float wt = topk_w[tk];

        const uint8_t * w_row = w2_all + static_cast<size_t>(eid) * w_stride + static_cast<size_t>(d) * (I_exp / 2);
        const uint8_t * s_row = s2_all + static_cast<size_t>(eid) * s_stride + static_cast<size_t>(d) * K_groups;
        const uint16_t * h_row = scratch_h + static_cast<size_t>(tk) * I_exp;

        float acc = 0.0f;
        for (int g = lane; g < K_groups; g += 32) {
            const float sc = d_ue8m0_to_f32(s_row[g]);
            const uint4 raw = *reinterpret_cast<const uint4 *>(w_row + g * 16);
            const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
            const uint4 * h8 = reinterpret_cast<const uint4 *>(h_row + g * 32);
            float gsum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t w4 = ws[j];
                uint4 hv = h8[j];
                gsum = fmaf(d_bf16_to_f32(hv.x & 0xFFFFu), kMoeE2M1Lut[ w4        & 0xFu], gsum);
                gsum = fmaf(d_bf16_to_f32(hv.x >> 16),      kMoeE2M1Lut[(w4 >>  4) & 0xFu], gsum);
                gsum = fmaf(d_bf16_to_f32(hv.y & 0xFFFFu), kMoeE2M1Lut[(w4 >>  8) & 0xFu], gsum);
                gsum = fmaf(d_bf16_to_f32(hv.y >> 16),      kMoeE2M1Lut[(w4 >> 12) & 0xFu], gsum);
                gsum = fmaf(d_bf16_to_f32(hv.z & 0xFFFFu), kMoeE2M1Lut[(w4 >> 16) & 0xFu], gsum);
                gsum = fmaf(d_bf16_to_f32(hv.z >> 16),      kMoeE2M1Lut[(w4 >> 20) & 0xFu], gsum);
                gsum = fmaf(d_bf16_to_f32(hv.w & 0xFFFFu), kMoeE2M1Lut[(w4 >> 24) & 0xFu], gsum);
                gsum = fmaf(d_bf16_to_f32(hv.w >> 16),      kMoeE2M1Lut[(w4 >> 28) & 0xFu], gsum);
            }
            acc = fmaf(gsum, sc, acc);
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
        total = fmaf(wt, acc, total);
    }

    if (lane == 0) {
        out_bf16[static_cast<size_t>(t) * H_lat + d] = d_f32_to_bf16(total);
    }
}

// ---------------------------------------------------------------------------
// Expert-Grouped Batched MXFP4 MoE for Prefill (T >= 8):
// Groups all (t, k) pairs by expert id [0..511] so each expert's weights are
// read ONCE per up to 8 tokens instead of once per token (5-8x less bandwidth!),
// with 100% deterministic reduction (zero float atomicAdd!).
// ---------------------------------------------------------------------------
__global__ void moe_group_tokens_kernel(const int32_t * __restrict__ topk_ids,
                                        int32_t * __restrict__ exp_offsets,
                                        int32_t * __restrict__ tk_list,
                                        int T, int K_top, int k_start, int k_end) {
    // Single-block 512-thread exact grouping (total pairs <= 2560, < 5 us!)
    const int e = threadIdx.x; // 0..511
    __shared__ int32_t sh_cnt[512];
    __shared__ int32_t sh_off[513];

    int cnt = 0;
    for (int t = 0; t < T; ++t) {
        for (int k = k_start; k < k_end; ++k) {
            if (topk_ids[t * K_top + k] == e) ++cnt;
        }
    }
    sh_cnt[e] = cnt;
    __syncthreads();

    if (e == 0) {
        int sum = 0;
        for (int i = 0; i < 512; ++i) {
            sh_off[i] = sum;
            sum += sh_cnt[i];
        }
        sh_off[512] = sum;
    }
    __syncthreads();

    exp_offsets[e] = sh_off[e];
    if (e == 0) exp_offsets[512] = sh_off[512];

    int pos = sh_off[e];
    for (int t = 0; t < T; ++t) {
        for (int k = k_start; k < k_end; ++k) {
            int tk = t * K_top + k;
            if (topk_ids[tk] == e) {
                tk_list[pos++] = tk;
            }
        }
    }
}

__global__ void mxfp4_moe_w1_grouped_kernel(const uint16_t * __restrict__ latent,
                                            const int32_t * __restrict__ exp_offsets,
                                            const int32_t * __restrict__ tk_list,
                                            const uint8_t * __restrict__ w1_all,
                                            const uint8_t * __restrict__ s1_all,
                                            uint16_t * __restrict__ scratch_h,
                                            int K_top, int H_lat, int I_exp) {
    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..7
    const int i    = blockIdx.x * blockDim.y + warp;
    const int eid  = blockIdx.y;  // 0..511
    if (i >= I_exp) return;

    const int beg = exp_offsets[eid];
    const int end = exp_offsets[eid + 1];
    if (beg >= end) return;

    const size_t w_stride = static_cast<size_t>(I_exp) * (H_lat / 2);
    const size_t s_stride = static_cast<size_t>(I_exp) * (H_lat / 32);
    const int K_groups    = H_lat / 32; // 24

    const uint8_t * w_row = w1_all + static_cast<size_t>(eid) * w_stride + static_cast<size_t>(i) * (H_lat / 2);
    const uint8_t * s_row = s1_all + static_cast<size_t>(eid) * s_stride + static_cast<size_t>(i) * K_groups;

    for (int base = beg; base < end; base += 8) {
        const int n_tok = min(8, end - base);
        int tks[8];
        int ts[8];
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int tk = (u < n_tok) ? tk_list[base + u] : 0;
            tks[u] = tk;
            ts[u]  = tk / K_top;
        }

        for (int g = lane; g < K_groups; g += 32) {
            const float sc = d_ue8m0_to_f32(s_row[g]);
            const uint4 raw = *reinterpret_cast<const uint4 *>(w_row + g * 16);
            const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};

            float wf[32];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t w4 = ws[j];
                wf[8 * j + 0] = kMoeE2M1Lut[ w4        & 0xFu];
                wf[8 * j + 1] = kMoeE2M1Lut[(w4 >>  4) & 0xFu];
                wf[8 * j + 2] = kMoeE2M1Lut[(w4 >>  8) & 0xFu];
                wf[8 * j + 3] = kMoeE2M1Lut[(w4 >> 12) & 0xFu];
                wf[8 * j + 4] = kMoeE2M1Lut[(w4 >> 16) & 0xFu];
                wf[8 * j + 5] = kMoeE2M1Lut[(w4 >> 20) & 0xFu];
                wf[8 * j + 6] = kMoeE2M1Lut[(w4 >> 24) & 0xFu];
                wf[8 * j + 7] = kMoeE2M1Lut[(w4 >> 28) & 0xFu];
            }

            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (u < n_tok) {
                    const uint4 * x8 = reinterpret_cast<const uint4 *>(latent + static_cast<size_t>(ts[u]) * H_lat + g * 32);
                    float gsum = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint4 xv = x8[j];
                        gsum = fmaf(d_bf16_to_f32(xv.x & 0xFFFFu), wf[8 * j + 0], gsum);
                        gsum = fmaf(d_bf16_to_f32(xv.x >> 16),      wf[8 * j + 1], gsum);
                        gsum = fmaf(d_bf16_to_f32(xv.y & 0xFFFFu), wf[8 * j + 2], gsum);
                        gsum = fmaf(d_bf16_to_f32(xv.y >> 16),      wf[8 * j + 3], gsum);
                        gsum = fmaf(d_bf16_to_f32(xv.z & 0xFFFFu), wf[8 * j + 4], gsum);
                        gsum = fmaf(d_bf16_to_f32(xv.z >> 16),      wf[8 * j + 5], gsum);
                        gsum = fmaf(d_bf16_to_f32(xv.w & 0xFFFFu), wf[8 * j + 6], gsum);
                        gsum = fmaf(d_bf16_to_f32(xv.w >> 16),      wf[8 * j + 7], gsum);
                    }
                    acc[u] = fmaf(gsum, sc, acc[u]);
                }
            }
        }

        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (u < n_tok) {
                float v = acc[u];
                for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
                if (lane == 0) {
                    float c = 16.0f * tanhf(v * 0.0625f);
                    float c_bf16 = d_bf16_to_f32(d_f32_to_bf16(c));
                    float r = fmaxf(0.0f, c_bf16);
                    scratch_h[static_cast<size_t>(tks[u]) * I_exp + i] = d_f32_to_bf16(r * r);
                }
            }
        }
    }
}

__global__ void mxfp4_moe_w2_grouped_kernel(const uint16_t * __restrict__ scratch_h,
                                            const int32_t * __restrict__ exp_offsets,
                                            const int32_t * __restrict__ tk_list,
                                            const float * __restrict__ topk_w,
                                            const uint8_t * __restrict__ w2_all,
                                            const uint8_t * __restrict__ s2_all,
                                            float * __restrict__ grp_y,
                                            int H_lat, int I_exp) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int d    = blockIdx.x * blockDim.y + warp;
    const int eid  = blockIdx.y;
    if (d >= H_lat) return;

    const int beg = exp_offsets[eid];
    const int end = exp_offsets[eid + 1];
    if (beg >= end) return;

    const size_t w_stride = static_cast<size_t>(H_lat) * (I_exp / 2);
    const size_t s_stride = static_cast<size_t>(H_lat) * (I_exp / 32);
    const int K_groups    = I_exp / 32;

    const uint8_t * w_row = w2_all + static_cast<size_t>(eid) * w_stride + static_cast<size_t>(d) * (I_exp / 2);
    const uint8_t * s_row = s2_all + static_cast<size_t>(eid) * s_stride + static_cast<size_t>(d) * K_groups;

    for (int base = beg; base < end; base += 8) {
        const int n_tok = min(8, end - base);
        int tks[8];
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int u = 0; u < 8; ++u) tks[u] = (u < n_tok) ? tk_list[base + u] : 0;

        for (int g = lane; g < K_groups; g += 32) {
            const float sc = d_ue8m0_to_f32(s_row[g]);
            const uint4 raw = *reinterpret_cast<const uint4 *>(w_row + g * 16);
            const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};

            float wf[32];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t w4 = ws[j];
                wf[8 * j + 0] = kMoeE2M1Lut[ w4        & 0xFu];
                wf[8 * j + 1] = kMoeE2M1Lut[(w4 >>  4) & 0xFu];
                wf[8 * j + 2] = kMoeE2M1Lut[(w4 >>  8) & 0xFu];
                wf[8 * j + 3] = kMoeE2M1Lut[(w4 >> 12) & 0xFu];
                wf[8 * j + 4] = kMoeE2M1Lut[(w4 >> 16) & 0xFu];
                wf[8 * j + 5] = kMoeE2M1Lut[(w4 >> 20) & 0xFu];
                wf[8 * j + 6] = kMoeE2M1Lut[(w4 >> 24) & 0xFu];
                wf[8 * j + 7] = kMoeE2M1Lut[(w4 >> 28) & 0xFu];
            }

            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (u < n_tok) {
                    const uint4 * h8 = reinterpret_cast<const uint4 *>(scratch_h + static_cast<size_t>(tks[u]) * I_exp + g * 32);
                    float gsum = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint4 hv = h8[j];
                        gsum = fmaf(d_bf16_to_f32(hv.x & 0xFFFFu), wf[8 * j + 0], gsum);
                        gsum = fmaf(d_bf16_to_f32(hv.x >> 16),      wf[8 * j + 1], gsum);
                        gsum = fmaf(d_bf16_to_f32(hv.y & 0xFFFFu), wf[8 * j + 2], gsum);
                        gsum = fmaf(d_bf16_to_f32(hv.y >> 16),      wf[8 * j + 3], gsum);
                        gsum = fmaf(d_bf16_to_f32(hv.z & 0xFFFFu), wf[8 * j + 4], gsum);
                        gsum = fmaf(d_bf16_to_f32(hv.z >> 16),      wf[8 * j + 5], gsum);
                        gsum = fmaf(d_bf16_to_f32(hv.w & 0xFFFFu), wf[8 * j + 6], gsum);
                        gsum = fmaf(d_bf16_to_f32(hv.w >> 16),      wf[8 * j + 7], gsum);
                    }
                    acc[u] = fmaf(gsum, sc, acc[u]);
                }
            }
        }

        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (u < n_tok) {
                float v = acc[u];
                for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
                if (lane == 0) {
                    grp_y[static_cast<size_t>(tks[u]) * H_lat + d] = topk_w[tks[u]] * v;
                }
            }
        }
    }
}

__global__ void moe_reduce_topk_kernel(const float * __restrict__ grp_y,
                                       uint16_t * __restrict__ out_bf16,
                                       int T, int K_top, int k_start, int k_end, int H_lat) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= H_lat || t >= T) return;
    float total = 0.0f;
    for (int k = k_start; k < k_end; ++k) {
        total += grp_y[static_cast<size_t>(t * K_top + k) * H_lat + d];
    }
    out_bf16[static_cast<size_t>(t) * H_lat + d] = d_f32_to_bf16(total);
}

} // namespace

void launch_moe_router_topk(const float * logits_f32,
                            const float * router_biases,
                            int32_t * out_ids,
                            float * out_weights,
                            int T, int E, int K_top, float routed_scale, hipStream_t stream) {
    hipLaunchKernelGGL(moe_router_topk_kernel, dim3(T), dim3(512), 0, stream,
                       logits_f32, router_biases, out_ids, out_weights, E, K_top, routed_scale);
}

void launch_mxfp4_moe_gpu(const uint16_t * latent_bf16,
                          const int32_t * topk_ids,
                          const float * topk_w,
                          const uint8_t * w1_all,
                          const uint8_t * s1_all,
                          const uint8_t * w2_all,
                          const uint8_t * s2_all,
                          uint16_t * scratch_h,
                          uint16_t * out_bf16,
                          int T, int K_top, int H_lat, int I_exp, hipStream_t stream,
                          int k_start, int k_end,
                          int32_t * grp_offsets,
                          int32_t * grp_tks,
                          float * grp_y) {
    if (k_end < 0) k_end = K_top;
    const int k_cnt = k_end - k_start;
    if (k_cnt <= 0) return;

    if (T >= 2 && grp_offsets && grp_tks && grp_y) {
        hipLaunchKernelGGL(moe_group_tokens_kernel, dim3(1), dim3(512), 0, stream,
                           topk_ids, grp_offsets, grp_tks, T, K_top, k_start, k_end);
        dim3 block(32, 8);
        hipLaunchKernelGGL(mxfp4_moe_w1_grouped_kernel, dim3((I_exp + 7) / 8, 512), block, 0, stream,
                           latent_bf16, grp_offsets, grp_tks, w1_all, s1_all, scratch_h, K_top, H_lat, I_exp);
        hipLaunchKernelGGL(mxfp4_moe_w2_grouped_kernel, dim3((H_lat + 7) / 8, 512), block, 0, stream,
                           scratch_h, grp_offsets, grp_tks, topk_w, w2_all, s2_all, grp_y, H_lat, I_exp);
        hipLaunchKernelGGL(moe_reduce_topk_kernel, dim3((H_lat + 255) / 256, T), dim3(256), 0, stream,
                           grp_y, out_bf16, T, K_top, k_start, k_end, H_lat);
        return;
    }

    dim3 block(32, 8);
    dim3 grid1((I_exp + 7) / 8, T * k_cnt);
    hipLaunchKernelGGL(mxfp4_moe_w1_act_kernel, grid1, block, 0, stream,
                       latent_bf16, topk_ids, w1_all, s1_all, scratch_h, T, K_top, k_start, k_cnt, H_lat, I_exp);

    dim3 grid2((H_lat + 7) / 8, T);
    hipLaunchKernelGGL(mxfp4_moe_w2_sum_kernel, grid2, block, 0, stream,
                       scratch_h, topk_ids, topk_w, w2_all, s2_all, out_bf16, T, K_top, k_start, k_end, H_lat, I_exp);
}

} // namespace nemochonk
