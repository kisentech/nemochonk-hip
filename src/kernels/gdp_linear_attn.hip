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

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

// Causal Conv1d (kernel=4, no bias) + SiLU.
// 1 thread per channel c in [0..C-1], iterates sequentially over t in [0..T-1] and updates conv_state [C, 3].
__global__ void gdp_conv1d_silu_kernel(const uint16_t * __restrict__ inp,
                                       const uint16_t * __restrict__ conv_w,
                                       uint16_t * __restrict__ conv_state,
                                       uint16_t * __restrict__ out,
                                       int T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float w0 = d_bf16_to_f32(conv_w[c * 4 + 0]);
    const float w1 = d_bf16_to_f32(conv_w[c * 4 + 1]);
    const float w2 = d_bf16_to_f32(conv_w[c * 4 + 2]);
    const float w3 = d_bf16_to_f32(conv_w[c * 4 + 3]);

    uint16_t * st = conv_state + c * 3;
    float s0 = d_bf16_to_f32(st[0]);
    float s1 = d_bf16_to_f32(st[1]);
    float s2 = d_bf16_to_f32(st[2]);

    for (int t = 0; t < T; ++t) {
        const uint16_t x_raw = inp[static_cast<size_t>(t) * C + c];
        const float x = d_bf16_to_f32(x_raw);
        const float acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        out[static_cast<size_t>(t) * C + c] = d_f32_to_bf16(d_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    st[0] = d_f32_to_bf16(s0);
    st[1] = d_f32_to_bf16(s1);
    st[2] = d_f32_to_bf16(s2);
}

// Strided input version for fused QKV+Gate+Decay+Beta buffer: reads inp[t * in_stride + c] -> out[t * C + c]
__global__ void gdp_conv1d_silu_strided_kernel(const uint16_t * __restrict__ inp, int in_stride,
                                               const uint16_t * __restrict__ conv_w,
                                               uint16_t * __restrict__ conv_state,
                                               uint16_t * __restrict__ out,
                                               int T, int C,
                                               uint16_t * __restrict__ conv_snap_4) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float w0 = d_bf16_to_f32(conv_w[c * 4 + 0]);
    const float w1 = d_bf16_to_f32(conv_w[c * 4 + 1]);
    const float w2 = d_bf16_to_f32(conv_w[c * 4 + 2]);
    const float w3 = d_bf16_to_f32(conv_w[c * 4 + 3]);

    uint16_t * st = conv_state + c * 3;
    float s0 = d_bf16_to_f32(st[0]);
    float s1 = d_bf16_to_f32(st[1]);
    float s2 = d_bf16_to_f32(st[2]);

    for (int t = 0; t < T; ++t) {
        const float x = d_bf16_to_f32(inp[static_cast<size_t>(t) * in_stride + c]);
        const float acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        out[static_cast<size_t>(t) * C + c] = d_f32_to_bf16(d_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (conv_snap_4 && t < 4) {
            uint16_t * sp = conv_snap_4 + (static_cast<size_t>(t) * C + c) * 3;
            sp[0] = d_f32_to_bf16(s0);
            sp[1] = d_f32_to_bf16(s1);
            sp[2] = d_f32_to_bf16(s2);
        }
    }

    st[0] = d_f32_to_bf16(s0);
    st[1] = d_f32_to_bf16(s1);
    st[2] = d_f32_to_bf16(s2);
}

// Fused 3-Householder Gated DeltaProduct recurrence + RMSNormGated(group=64, silu) in ONE kernel!
// Eliminates intermediate gdp_o_f32 global memory write/read and saves 64 kernel launches/token!
__global__ void gdp_recurrence_fused_norm_kernel(const uint16_t * __restrict__ qkv_conv,
                                                 const uint16_t * __restrict__ qkv_gdb,
                                                 const float * __restrict__ A_log,
                                                 const float * __restrict__ dt_bias,
                                                 const uint16_t * __restrict__ o_norm_w,
                                                 float * __restrict__ state,
                                                 uint16_t * __restrict__ out_onorm,
                                                 int T, int H, float eps,
                                                 float * __restrict__ state_snap_4) {
    const int h   = blockIdx.x;
    const int vid = threadIdx.x; // 0..63
    if (h >= H || vid >= 64) return;

    const float a_exp = expf(A_log[h]);
    const float dt_b  = dt_bias[h];
    const float norm_w = d_bf16_to_f32(o_norm_w[h * 64 + vid]);
    constexpr float kQScale = 0.08838834764831844f;

    const int conv_stride = H * 704; // Q(128) + K(384) + V(192)
    const int gdb_stride  = H * 772; // QKV(704) + Gate(64) + Decay(1) + Beta(3)
    const int q_off       = h * 128;
    const int k_off       = H * 128 + h * 384;
    const int v_off       = H * 512 + h * 192;
    const int gate_off    = H * 704 + h * 64;
    const int decay_off   = H * 768 + h;
    const int beta_off    = H * 769 + h * 3;

    float * s_row_ptr = state + (static_cast<size_t>(h) * 64 + vid) * 128;
    float S[128];
    #pragma unroll
    for (int i = 0; i < 128; ++i) S[i] = s_row_ptr[i];

    __shared__ float sh_q[128];
    __shared__ float sh_k[3][128];
    __shared__ float sh_sq[64];

    for (int t = 0; t < T; ++t) {
        const uint16_t * c_row = qkv_conv + static_cast<size_t>(t) * conv_stride;
        const uint16_t * g_row = qkv_gdb  + static_cast<size_t>(t) * gdb_stride;

        const uint16_t * q_ptr = c_row + q_off;
        sh_q[vid]      = d_bf16_to_f32(q_ptr[vid]);
        sh_q[vid + 64] = d_bf16_to_f32(q_ptr[vid + 64]);

        const uint16_t * k_ptr = c_row + k_off;
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            sh_k[u][vid]      = d_bf16_to_f32(k_ptr[u * 128 + vid]);
            sh_k[u][vid + 64] = d_bf16_to_f32(k_ptr[u * 128 + vid + 64]);
        }
        __syncthreads();

        if (vid < 4) {
            float * vec = (vid == 0) ? sh_q : sh_k[vid - 1];
            float sq = 0.0f;
            for (int i = 0; i < 128; ++i) sq = fmaf(vec[i], vec[i], sq);
            float inv = rsqrtf(sq + 1e-6f) * ((vid == 0) ? kQScale : 1.0f);
            for (int i = 0; i < 128; ++i) vec[i] *= inv;
        }
        __syncthreads();

        const float d_raw = d_bf16_to_f32(g_row[decay_off]);
        const float decay_mul = expf(-a_exp * d_softplus(d_raw + dt_b));
        #pragma unroll
        for (int i = 0; i < 128; ++i) S[i] *= decay_mul;

        const uint16_t * v_ptr    = c_row + v_off;
        const uint16_t * beta_ptr = g_row + beta_off;
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            float v_pred = 0.0f;
            #pragma unroll
            for (int i = 0; i < 128; ++i) v_pred = fmaf(S[i], sh_k[u][i], v_pred);
            const float beta  = d_sigmoid(d_bf16_to_f32(beta_ptr[u]));
            const float v_t   = d_bf16_to_f32(v_ptr[u * 64 + vid]);
            const float delta = beta * (v_t - v_pred);
            #pragma unroll
            for (int i = 0; i < 128; ++i) S[i] = fmaf(delta, sh_k[u][i], S[i]);
        }

        float o_val = 0.0f;
        #pragma unroll
        for (int i = 0; i < 128; ++i) o_val = fmaf(S[i], sh_q[i], o_val);

        // Fused RMSNormGated(group=64, silu) right in registers + shared memory!
        const float gated = o_val * d_silu(d_bf16_to_f32(g_row[gate_off + vid]));
        sh_sq[vid] = gated * gated;
        __syncthreads();
        for (int stride = 32; stride > 0; stride >>= 1) {
            if (vid < stride) sh_sq[vid] += sh_sq[vid + stride];
            __syncthreads();
        }
        const float inv_rms = rsqrtf(sh_sq[0] * (1.0f / 64.0f) + eps);
        out_onorm[(static_cast<size_t>(t) * H + h) * 64 + vid] = d_f32_to_bf16(gated * inv_rms * norm_w);
        if (state_snap_4 && t < 4) {
            float * sp = state_snap_4 + ((static_cast<size_t>(t) * H + h) * 64 + vid) * 128;
            #pragma unroll
            for (int i = 0; i < 128; ++i) sp[i] = S[i];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 128; ++i) s_row_ptr[i] = S[i];
}

// 3-Householder Gated DeltaProduct recurrence kernel.
// 1 block (64 threads = 2 waves, 1 thread per v_dim in [0..63]) per head h in [0..H-1]!
// Each thread holds 1 row of S[h][v_idx][0..127] (128 floats) in registers across all 3 Householder updates
// and across all T tokens — zero global state reloads between Householder steps!
__global__ void gdp_recurrence_kernel(const uint16_t * __restrict__ q,
                                      const uint16_t * __restrict__ k,
                                      const uint16_t * __restrict__ v,
                                      const uint16_t * __restrict__ decay_raw,
                                      const uint16_t * __restrict__ beta_raw,
                                      const float * __restrict__ A_log,
                                      const float * __restrict__ dt_bias,
                                      float * __restrict__ state,
                                      float * __restrict__ out,
                                      int T, int H) {
    const int h   = blockIdx.x;
    const int vid = threadIdx.x; // 0..63
    if (h >= H || vid >= 64) return;

    const float a_exp = expf(A_log[h]);
    const float dt_b  = dt_bias[h];
    constexpr float kQScale = 0.08838834764831844f; // 1 / sqrt(128)

    float * s_row_ptr = state + (static_cast<size_t>(h) * 64 + vid) * 128;
    float S[128];
    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        S[i] = s_row_ptr[i];
    }

    __shared__ float sh_q[128];
    __shared__ float sh_k[3][128];

    for (int t = 0; t < T; ++t) {
        // Load & L2-normalize q (128 floats) and k[0..2] (3x128 floats) collaboratively using 64 threads
        const uint16_t * q_ptr = q + (static_cast<size_t>(t) * H + h) * 128;
        sh_q[vid]      = d_bf16_to_f32(q_ptr[vid]);
        sh_q[vid + 64] = d_bf16_to_f32(q_ptr[vid + 64]);

        const uint16_t * k_ptr = k + (static_cast<size_t>(t) * H + h) * (3 * 128);
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            sh_k[u][vid]      = d_bf16_to_f32(k_ptr[u * 128 + vid]);
            sh_k[u][vid + 64] = d_bf16_to_f32(k_ptr[u * 128 + vid + 64]);
        }
        __syncthreads();

        // Thread 0..3 normalize q and k[0..2] (tiny 128-element L2 norm)
        if (vid < 4) {
            float * vec = (vid == 0) ? sh_q : sh_k[vid - 1];
            float sq = 0.0f;
            for (int i = 0; i < 128; ++i) sq = fmaf(vec[i], vec[i], sq);
            float inv = rsqrtf(sq + 1e-6f) * ((vid == 0) ? kQScale : 1.0f);
            for (int i = 0; i < 128; ++i) vec[i] *= inv;
        }
        __syncthreads();

        // Decay on step 0 only
        const float d_raw = d_bf16_to_f32(decay_raw[static_cast<size_t>(t) * H + h]);
        const float g_val = -a_exp * d_softplus(d_raw + dt_b);
        const float decay_mul = expf(g_val);
        #pragma unroll
        for (int i = 0; i < 128; ++i) S[i] *= decay_mul;

        // 3 Householder delta-rule updates
        const uint16_t * v_ptr    = v + (static_cast<size_t>(t) * H + h) * (3 * 64);
        const uint16_t * beta_ptr = beta_raw + (static_cast<size_t>(t) * H + h) * 3;
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            float v_pred = 0.0f;
            #pragma unroll
            for (int i = 0; i < 128; ++i) {
                v_pred = fmaf(S[i], sh_k[u][i], v_pred);
            }
            const float beta = d_sigmoid(d_bf16_to_f32(beta_ptr[u]));
            const float v_t  = d_bf16_to_f32(v_ptr[u * 64 + vid]);
            const float delta = beta * (v_t - v_pred);
            #pragma unroll
            for (int i = 0; i < 128; ++i) {
                S[i] = fmaf(delta, sh_k[u][i], S[i]);
            }
        }

        // Output readout with q after final Householder update
        float o_val = 0.0f;
        #pragma unroll
        for (int i = 0; i < 128; ++i) {
            o_val = fmaf(S[i], sh_q[i], o_val);
        }
        out[(static_cast<size_t>(t) * H + h) * 64 + vid] = o_val;
        __syncthreads();
    }

    // Write final state back once
    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        s_row_ptr[i] = S[i];
    }
}

// RMSNormGated(group_size=64, eps=1e-5, norm_before_gate=False, activation="silu")
// 1 block (64 threads) per (t, h)
__global__ void gdp_rms_norm_gated_kernel(const float * __restrict__ o_f32,
                                          const uint16_t * __restrict__ gate,
                                          const uint16_t * __restrict__ o_norm_w,
                                          uint16_t * __restrict__ out,
                                          int H, int V_dim, float eps) {
    const int th  = blockIdx.x;
    const int t   = th / H;
    const int h   = th % H;
    const int d   = threadIdx.x; // 0..63
    if (d >= V_dim) return;

    const size_t idx = (static_cast<size_t>(t) * H + h) * V_dim + d;
    const float gated = o_f32[idx] * d_silu(d_bf16_to_f32(gate[idx]));

    __shared__ float sh_sq[64];
    sh_sq[d] = gated * gated;
    __syncthreads();

    // Deterministic tree reduction across 64 threads
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (d < stride) sh_sq[d] += sh_sq[d + stride];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(sh_sq[0] / static_cast<float>(V_dim) + eps);
    const float w = d_bf16_to_f32(o_norm_w[h * V_dim + d]);
    out[idx] = d_f32_to_bf16(gated * inv_rms * w);
}

} // namespace

void launch_gdp_conv1d_silu_strided(const uint16_t * inp, int in_stride,
                                    const uint16_t * conv_w,
                                    uint16_t * conv_state,
                                    uint16_t * out,
                                    int T, int C, hipStream_t stream,
                                    uint16_t * conv_snap_4) {
    hipLaunchKernelGGL(gdp_conv1d_silu_strided_kernel, dim3((C + 255) / 256), dim3(256), 0, stream,
                       inp, in_stride, conv_w, conv_state, out, T, C, conv_snap_4);
}

void launch_gdp_recurrence_fused_norm(const uint16_t * qkv_conv_out,
                                      const uint16_t * qkv_gdb_raw,
                                      const float * A_log,
                                      const float * dt_bias,
                                      const uint16_t * o_norm_w,
                                      float * state,
                                      uint16_t * out_onorm_bf16,
                                      int T, int H, float eps, hipStream_t stream,
                                      float * state_snap_4) {
    hipLaunchKernelGGL(gdp_recurrence_fused_norm_kernel, dim3(H), dim3(64), 0, stream,
                       qkv_conv_out, qkv_gdb_raw, A_log, dt_bias, o_norm_w, state, out_onorm_bf16, T, H, eps, state_snap_4);
}

void launch_gdp_conv1d_silu(const uint16_t * inp,
                            const uint16_t * conv_w,
                            uint16_t * conv_state,
                            uint16_t * out,
                            int T, int C, hipStream_t stream) {
    hipLaunchKernelGGL(gdp_conv1d_silu_kernel, dim3((C + 255) / 256), dim3(256), 0, stream,
                       inp, conv_w, conv_state, out, T, C);
}

void launch_gdp_recurrence(const uint16_t * q,
                           const uint16_t * k,
                           const uint16_t * v,
                           const uint16_t * decay_raw,
                           const uint16_t * beta_raw,
                           const float * A_log,
                           const float * dt_bias,
                           float * state,
                           float * out,
                           int T, int H, hipStream_t stream) {
    hipLaunchKernelGGL(gdp_recurrence_kernel, dim3(H), dim3(64), 0, stream,
                       q, k, v, decay_raw, beta_raw, A_log, dt_bias, state, out, T, H);
}

void launch_gdp_rms_norm_gated(const float * o_f32,
                               const uint16_t * gate_bf16,
                               const uint16_t * o_norm_w_bf16,
                               uint16_t * out_bf16,
                               int T, int H, int V_dim, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(gdp_rms_norm_gated_kernel, dim3(T * H), dim3(64), 0, stream,
                       o_f32, gate_bf16, o_norm_w_bf16, out_bf16, H, V_dim, eps);
}

} // namespace nemochonk
