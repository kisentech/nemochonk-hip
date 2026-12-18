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

__device__ __forceinline__ float d_ue8m0_to_f32(uint8_t e) {
    return (e == 0) ? 0.0f : __uint_as_float(static_cast<uint32_t>(e) << 23);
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

// Fast Wave32 BF16 GEMV for M=1..4 using 128-bit (uint4 = 8 BF16) loads!
// Each wave computes 1 output row n; 8 waves per block.
template <bool F32_OUT, int M_FIXED>
__global__ void gemv_bf16_vec8_kernel(const uint16_t * __restrict__ x,
                                      const uint16_t * __restrict__ w,
                                      void * __restrict__ y_void,
                                      int N, int K) {
    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..7
    const int n    = blockIdx.x * blockDim.y + warp;
    if (n >= N) return;

    const int K8 = K >> 3;
    const uint4 * w8 = reinterpret_cast<const uint4 *>(w + static_cast<size_t>(n) * K);

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    for (int k8 = lane; k8 < K8; k8 += 32) {
        uint4 wv = w8[k8];
        float wf0 = d_bf16_to_f32(wv.x & 0xFFFFu);
        float wf1 = d_bf16_to_f32(wv.x >> 16);
        float wf2 = d_bf16_to_f32(wv.y & 0xFFFFu);
        float wf3 = d_bf16_to_f32(wv.y >> 16);
        float wf4 = d_bf16_to_f32(wv.z & 0xFFFFu);
        float wf5 = d_bf16_to_f32(wv.z >> 16);
        float wf6 = d_bf16_to_f32(wv.w & 0xFFFFu);
        float wf7 = d_bf16_to_f32(wv.w >> 16);

        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            const uint4 * x8 = reinterpret_cast<const uint4 *>(x + static_cast<size_t>(m) * K);
            uint4 xv = x8[k8];
            acc[m] = fmaf(d_bf16_to_f32(xv.x & 0xFFFFu), wf0, acc[m]);
            acc[m] = fmaf(d_bf16_to_f32(xv.x >> 16),      wf1, acc[m]);
            acc[m] = fmaf(d_bf16_to_f32(xv.y & 0xFFFFu), wf2, acc[m]);
            acc[m] = fmaf(d_bf16_to_f32(xv.y >> 16),      wf3, acc[m]);
            acc[m] = fmaf(d_bf16_to_f32(xv.z & 0xFFFFu), wf4, acc[m]);
            acc[m] = fmaf(d_bf16_to_f32(xv.z >> 16),      wf5, acc[m]);
            acc[m] = fmaf(d_bf16_to_f32(xv.w & 0xFFFFu), wf6, acc[m]);
            acc[m] = fmaf(d_bf16_to_f32(xv.w >> 16),      wf7, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        float v = acc[m];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0) {
            const size_t idx = static_cast<size_t>(m) * N + n;
            if constexpr (F32_OUT) static_cast<float *>(y_void)[idx] = v;
            else                   static_cast<uint16_t *>(y_void)[idx] = d_f32_to_bf16(v);
        }
    }
}

// Tiled BF16 GEMM for prefill (M > 4): 4 M-rows per block-y, 8 N-rows per block-x
template <bool F32_OUT>
__global__ void gemm_bf16_tiled_kernel(const uint16_t * __restrict__ x,
                                       const uint16_t * __restrict__ w,
                                       void * __restrict__ y_void,
                                       int M, int N, int K) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int n    = blockIdx.x * blockDim.y + warp;
    const int m0   = blockIdx.y * 8;
    if (n >= N || m0 >= M) return;

    const int m_cnt = min(8, M - m0);
    const int K8 = K >> 3;
    const uint4 * w8 = reinterpret_cast<const uint4 *>(w + static_cast<size_t>(n) * K);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k8 = lane; k8 < K8; k8 += 32) {
        uint4 wv = w8[k8];
        float wf0 = d_bf16_to_f32(wv.x & 0xFFFFu);
        float wf1 = d_bf16_to_f32(wv.x >> 16);
        float wf2 = d_bf16_to_f32(wv.y & 0xFFFFu);
        float wf3 = d_bf16_to_f32(wv.y >> 16);
        float wf4 = d_bf16_to_f32(wv.z & 0xFFFFu);
        float wf5 = d_bf16_to_f32(wv.z >> 16);
        float wf6 = d_bf16_to_f32(wv.w & 0xFFFFu);
        float wf7 = d_bf16_to_f32(wv.w >> 16);

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < m_cnt) {
                const uint4 * x8 = reinterpret_cast<const uint4 *>(x + static_cast<size_t>(m0 + m) * K);
                uint4 xv = x8[k8];
                acc[m] = fmaf(d_bf16_to_f32(xv.x & 0xFFFFu), wf0, acc[m]);
                acc[m] = fmaf(d_bf16_to_f32(xv.x >> 16),      wf1, acc[m]);
                acc[m] = fmaf(d_bf16_to_f32(xv.y & 0xFFFFu), wf2, acc[m]);
                acc[m] = fmaf(d_bf16_to_f32(xv.y >> 16),      wf3, acc[m]);
                acc[m] = fmaf(d_bf16_to_f32(xv.z & 0xFFFFu), wf4, acc[m]);
                acc[m] = fmaf(d_bf16_to_f32(xv.z >> 16),      wf5, acc[m]);
                acc[m] = fmaf(d_bf16_to_f32(xv.w & 0xFFFFu), wf6, acc[m]);
                acc[m] = fmaf(d_bf16_to_f32(xv.w >> 16),      wf7, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < m_cnt) {
            float v = acc[m];
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
            if (lane == 0) {
                const size_t idx = static_cast<size_t>(m0 + m) * N + n;
                if constexpr (F32_OUT) static_cast<float *>(y_void)[idx] = v;
                else                   static_cast<uint16_t *>(y_void)[idx] = d_f32_to_bf16(v);
            }
        }
    }
}

// Fast Wave32 FP8 (e4m3fn + block-32 ue8m0) GEMV/GEMM with 128-bit weight & activation loads
template <bool F32_OUT, int M_TILE, bool FUSE_CLAMP_RELU2 = false>
__global__ void gemm_fp8_vec16_kernel(const uint16_t * __restrict__ x,
                                      const uint8_t * __restrict__ w_fp8,
                                      const uint8_t * __restrict__ w_e8m0,
                                      void * __restrict__ y_void,
                                      int M, int N, int K) {
    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..7
    const int n    = blockIdx.x * blockDim.y + warp;
    const int m0   = blockIdx.y * M_TILE;
    if (n >= N || m0 >= M) return;

    const int m_cnt = min(M_TILE, M - m0);
    const int K_groups = K >> 5; // K / 32
    const uint4 * w16 = reinterpret_cast<const uint4 *>(w_fp8 + static_cast<size_t>(n) * K);
    const uint8_t * e_row = w_e8m0 + static_cast<size_t>(n) * K_groups;

    float acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    for (int g = lane; g < K_groups; g += 32) {
        const float sc = d_ue8m0_to_f32(e_row[g]);
        const uint4 q_lo = w16[g * 2 + 0]; // 16 bytes = elements 0..15
        const uint4 q_hi = w16[g * 2 + 1]; // 16 bytes = elements 16..31

        float wf[32];
        const uint32_t qs[8] = {q_lo.x, q_lo.y, q_lo.z, q_lo.w, q_hi.x, q_hi.y, q_hi.z, q_hi.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t p = qs[j];
            wf[4 * j + 0] = d_fp8_e4m3fn_to_f32( p        & 0xFFu);
            wf[4 * j + 1] = d_fp8_e4m3fn_to_f32((p >>  8) & 0xFFu);
            wf[4 * j + 2] = d_fp8_e4m3fn_to_f32((p >> 16) & 0xFFu);
            wf[4 * j + 3] = d_fp8_e4m3fn_to_f32((p >> 24) & 0xFFu);
        }

        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (m < m_cnt) {
                const uint4 * x8 = reinterpret_cast<const uint4 *>(x + static_cast<size_t>(m0 + m) * K + g * 32);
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
                acc[m] = fmaf(gsum, sc, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        if (m < m_cnt) {
            float v = acc[m];
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
            if (lane == 0) {
                const size_t idx = static_cast<size_t>(m0 + m) * N + n;
                if constexpr (F32_OUT) {
                    static_cast<float *>(y_void)[idx] = v;
                } else if constexpr (FUSE_CLAMP_RELU2) {
                    float vb = d_bf16_to_f32(d_f32_to_bf16(v));
                    float c  = 16.0f * tanhf(vb * 0.0625f);
                    float cb = d_bf16_to_f32(d_f32_to_bf16(c));
                    float r  = fmaxf(0.0f, cb);
                    static_cast<uint16_t *>(y_void)[idx] = d_f32_to_bf16(r * r);
                } else {
                    static_cast<uint16_t *>(y_void)[idx] = d_f32_to_bf16(v);
                }
            }
        }
    }
}

__global__ void clamped_relu2_bf16_kernel(uint16_t * __restrict__ x, int n, float clamp_scale, float inv_scale) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = d_bf16_to_f32(x[idx]);
    float c = clamp_scale * tanhf(v * inv_scale);
    float c_bf16 = d_bf16_to_f32(d_f32_to_bf16(c));
    float r = fmaxf(0.0f, c_bf16);
    x[idx] = d_f32_to_bf16(r * r);
}

} // namespace

// LDS-tiled 64x64x32 BF16 GEMM for Prefill (M >= 16, K % 32 == 0): 16x16 threads, 4x4 register tile
template <bool F32_OUT>
__global__ void gemm_bf16_lds64_kernel(const uint16_t * __restrict__ x,
                                       const uint16_t * __restrict__ w,
                                       void * __restrict__ y_void,
                                       int M, int N, int K) {
    __shared__ float sh_A[64][33];
    __shared__ float sh_B[64][33];

    const int tx = threadIdx.x; // 0..15
    const int ty = threadIdx.y; // 0..15
    const int tid = ty * 16 + tx; // 0..255
    const int m_base = blockIdx.y * 64;
    const int n_base = blockIdx.x * 64;

    const int load_r = tid >> 2;        // 0..63
    const int load_k = (tid & 3) << 3;  // 0, 8, 16, 24

    float c[4][4] = {};

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (m_base + load_r < M) {
            const uint4 xv = *reinterpret_cast<const uint4 *>(x + static_cast<size_t>(m_base + load_r) * K + k0 + load_k);
            sh_A[load_r][load_k + 0] = d_bf16_to_f32(xv.x & 0xFFFFu);
            sh_A[load_r][load_k + 1] = d_bf16_to_f32(xv.x >> 16);
            sh_A[load_r][load_k + 2] = d_bf16_to_f32(xv.y & 0xFFFFu);
            sh_A[load_r][load_k + 3] = d_bf16_to_f32(xv.y >> 16);
            sh_A[load_r][load_k + 4] = d_bf16_to_f32(xv.z & 0xFFFFu);
            sh_A[load_r][load_k + 5] = d_bf16_to_f32(xv.z >> 16);
            sh_A[load_r][load_k + 6] = d_bf16_to_f32(xv.w & 0xFFFFu);
            sh_A[load_r][load_k + 7] = d_bf16_to_f32(xv.w >> 16);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sh_A[load_r][load_k + i] = 0.0f;
        }

        if (n_base + load_r < N) {
            const uint4 wv = *reinterpret_cast<const uint4 *>(w + static_cast<size_t>(n_base + load_r) * K + k0 + load_k);
            sh_B[load_r][load_k + 0] = d_bf16_to_f32(wv.x & 0xFFFFu);
            sh_B[load_r][load_k + 1] = d_bf16_to_f32(wv.x >> 16);
            sh_B[load_r][load_k + 2] = d_bf16_to_f32(wv.y & 0xFFFFu);
            sh_B[load_r][load_k + 3] = d_bf16_to_f32(wv.y >> 16);
            sh_B[load_r][load_k + 4] = d_bf16_to_f32(wv.z & 0xFFFFu);
            sh_B[load_r][load_k + 5] = d_bf16_to_f32(wv.z >> 16);
            sh_B[load_r][load_k + 6] = d_bf16_to_f32(wv.w & 0xFFFFu);
            sh_B[load_r][load_k + 7] = d_bf16_to_f32(wv.w >> 16);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sh_B[load_r][load_k + i] = 0.0f;
        }
        __syncthreads();

        const int tm = ty * 4;
        const int tn = tx * 4;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float a0 = sh_A[tm + 0][k], a1 = sh_A[tm + 1][k], a2 = sh_A[tm + 2][k], a3 = sh_A[tm + 3][k];
            float b0 = sh_B[tn + 0][k], b1 = sh_B[tn + 1][k], b2 = sh_B[tn + 2][k], b3 = sh_B[tn + 3][k];
            c[0][0] = fmaf(a0, b0, c[0][0]); c[0][1] = fmaf(a0, b1, c[0][1]); c[0][2] = fmaf(a0, b2, c[0][2]); c[0][3] = fmaf(a0, b3, c[0][3]);
            c[1][0] = fmaf(a1, b0, c[1][0]); c[1][1] = fmaf(a1, b1, c[1][1]); c[1][2] = fmaf(a1, b2, c[1][2]); c[1][3] = fmaf(a1, b3, c[1][3]);
            c[2][0] = fmaf(a2, b0, c[2][0]); c[2][1] = fmaf(a2, b1, c[2][1]); c[2][2] = fmaf(a2, b2, c[2][2]); c[2][3] = fmaf(a2, b3, c[2][3]);
            c[3][0] = fmaf(a3, b0, c[3][0]); c[3][1] = fmaf(a3, b1, c[3][1]); c[3][2] = fmaf(a3, b2, c[3][2]); c[3][3] = fmaf(a3, b3, c[3][3]);
        }
        __syncthreads();
    }

    const int tm = m_base + ty * 4;
    const int tn = n_base + tx * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (tm + i < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (tn + j < N) {
                    const size_t idx = static_cast<size_t>(tm + i) * N + (tn + j);
                    if constexpr (F32_OUT) static_cast<float *>(y_void)[idx] = c[i][j];
                    else                   static_cast<uint16_t *>(y_void)[idx] = d_f32_to_bf16(c[i][j]);
                }
            }
        }
    }
}

// LDS-tiled 64x64x32 FP8 (e4m3fn + block-32 ue8m0) GEMM for Prefill (M >= 16, K % 32 == 0)
template <bool F32_OUT, bool FUSE_CLAMP_RELU2 = false>
__global__ void gemm_fp8_lds64_kernel(const uint16_t * __restrict__ x,
                                      const uint8_t * __restrict__ w_fp8,
                                      const uint8_t * __restrict__ w_e8m0,
                                      void * __restrict__ y_void,
                                      int M, int N, int K) {
    __shared__ float sh_A[64][33];
    __shared__ float sh_B[64][33];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int m_base = blockIdx.y * 64;
    const int n_base = blockIdx.x * 64;
    const int K_groups = K >> 5;

    const int load_r = tid >> 2;
    const int load_k = (tid & 3) << 3;

    float c[4][4] = {};

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (m_base + load_r < M) {
            const uint4 xv = *reinterpret_cast<const uint4 *>(x + static_cast<size_t>(m_base + load_r) * K + k0 + load_k);
            sh_A[load_r][load_k + 0] = d_bf16_to_f32(xv.x & 0xFFFFu);
            sh_A[load_r][load_k + 1] = d_bf16_to_f32(xv.x >> 16);
            sh_A[load_r][load_k + 2] = d_bf16_to_f32(xv.y & 0xFFFFu);
            sh_A[load_r][load_k + 3] = d_bf16_to_f32(xv.y >> 16);
            sh_A[load_r][load_k + 4] = d_bf16_to_f32(xv.z & 0xFFFFu);
            sh_A[load_r][load_k + 5] = d_bf16_to_f32(xv.z >> 16);
            sh_A[load_r][load_k + 6] = d_bf16_to_f32(xv.w & 0xFFFFu);
            sh_A[load_r][load_k + 7] = d_bf16_to_f32(xv.w >> 16);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sh_A[load_r][load_k + i] = 0.0f;
        }

        if (n_base + load_r < N) {
            const float sc = d_ue8m0_to_f32(w_e8m0[static_cast<size_t>(n_base + load_r) * K_groups + (k0 >> 5)]);
            const uint2 qv = *reinterpret_cast<const uint2 *>(w_fp8 + static_cast<size_t>(n_base + load_r) * K + k0 + load_k);
            sh_B[load_r][load_k + 0] = d_fp8_e4m3fn_to_f32( qv.x        & 0xFFu) * sc;
            sh_B[load_r][load_k + 1] = d_fp8_e4m3fn_to_f32((qv.x >>  8) & 0xFFu) * sc;
            sh_B[load_r][load_k + 2] = d_fp8_e4m3fn_to_f32((qv.x >> 16) & 0xFFu) * sc;
            sh_B[load_r][load_k + 3] = d_fp8_e4m3fn_to_f32((qv.x >> 24) & 0xFFu) * sc;
            sh_B[load_r][load_k + 4] = d_fp8_e4m3fn_to_f32( qv.y        & 0xFFu) * sc;
            sh_B[load_r][load_k + 5] = d_fp8_e4m3fn_to_f32((qv.y >>  8) & 0xFFu) * sc;
            sh_B[load_r][load_k + 6] = d_fp8_e4m3fn_to_f32((qv.y >> 16) & 0xFFu) * sc;
            sh_B[load_r][load_k + 7] = d_fp8_e4m3fn_to_f32((qv.y >> 24) & 0xFFu) * sc;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sh_B[load_r][load_k + i] = 0.0f;
        }
        __syncthreads();

        const int tm = ty * 4;
        const int tn = tx * 4;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float a0 = sh_A[tm + 0][k], a1 = sh_A[tm + 1][k], a2 = sh_A[tm + 2][k], a3 = sh_A[tm + 3][k];
            float b0 = sh_B[tn + 0][k], b1 = sh_B[tn + 1][k], b2 = sh_B[tn + 2][k], b3 = sh_B[tn + 3][k];
            c[0][0] = fmaf(a0, b0, c[0][0]); c[0][1] = fmaf(a0, b1, c[0][1]); c[0][2] = fmaf(a0, b2, c[0][2]); c[0][3] = fmaf(a0, b3, c[0][3]);
            c[1][0] = fmaf(a1, b0, c[1][0]); c[1][1] = fmaf(a1, b1, c[1][1]); c[1][2] = fmaf(a1, b2, c[1][2]); c[1][3] = fmaf(a1, b3, c[1][3]);
            c[2][0] = fmaf(a2, b0, c[2][0]); c[2][1] = fmaf(a2, b1, c[2][1]); c[2][2] = fmaf(a2, b2, c[2][2]); c[2][3] = fmaf(a2, b3, c[2][3]);
            c[3][0] = fmaf(a3, b0, c[3][0]); c[3][1] = fmaf(a3, b1, c[3][1]); c[3][2] = fmaf(a3, b2, c[3][2]); c[3][3] = fmaf(a3, b3, c[3][3]);
        }
        __syncthreads();
    }

    const int tm = m_base + ty * 4;
    const int tn = n_base + tx * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (tm + i < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (tn + j < N) {
                    const size_t idx = static_cast<size_t>(tm + i) * N + (tn + j);
                    if constexpr (F32_OUT) {
                        static_cast<float *>(y_void)[idx] = c[i][j];
                    } else if constexpr (FUSE_CLAMP_RELU2) {
                        float vb = d_bf16_to_f32(d_f32_to_bf16(c[i][j]));
                        float cv = 16.0f * tanhf(vb * 0.0625f);
                        float cb = d_bf16_to_f32(d_f32_to_bf16(cv));
                        float r  = fmaxf(0.0f, cb);
                        static_cast<uint16_t *>(y_void)[idx] = d_f32_to_bf16(r * r);
                    } else {
                        static_cast<uint16_t *>(y_void)[idx] = d_f32_to_bf16(c[i][j]);
                    }
                }
            }
        }
    }
}

void launch_gemm_bf16(const uint16_t * x, const uint16_t * w, uint16_t * y,
                      int M, int N, int K, hipStream_t stream) {
    if (M >= 16 && (K & 31) == 0) {
        hipLaunchKernelGGL((gemm_bf16_lds64_kernel<false>), dim3((N + 63) / 64, (M + 63) / 64), dim3(16, 16), 0, stream, x, w, y, M, N, K);
        return;
    }
    dim3 block(32, 8);
    if (M == 1) {
        hipLaunchKernelGGL((gemv_bf16_vec8_kernel<false, 1>), dim3((N + 7) / 8), block, 0, stream, x, w, y, N, K);
    } else if (M == 4) {
        hipLaunchKernelGGL((gemv_bf16_vec8_kernel<false, 4>), dim3((N + 7) / 8), block, 0, stream, x, w, y, N, K);
    } else {
        hipLaunchKernelGGL((gemm_bf16_tiled_kernel<false>), dim3((N + 7) / 8, (M + 7) / 8), block, 0, stream, x, w, y, M, N, K);
    }
}

void launch_gemm_bf16_f32out(const uint16_t * x, const uint16_t * w, float * y,
                             int M, int N, int K, hipStream_t stream) {
    if (M >= 16 && (K & 31) == 0) {
        hipLaunchKernelGGL((gemm_bf16_lds64_kernel<true>), dim3((N + 63) / 64, (M + 63) / 64), dim3(16, 16), 0, stream, x, w, y, M, N, K);
        return;
    }
    dim3 block(32, 8);
    if (M == 1) {
        hipLaunchKernelGGL((gemv_bf16_vec8_kernel<true, 1>), dim3((N + 7) / 8), block, 0, stream, x, w, y, N, K);
    } else if (M == 4) {
        hipLaunchKernelGGL((gemv_bf16_vec8_kernel<true, 4>), dim3((N + 7) / 8), block, 0, stream, x, w, y, N, K);
    } else {
        hipLaunchKernelGGL((gemm_bf16_tiled_kernel<true>), dim3((N + 7) / 8, (M + 7) / 8), block, 0, stream, x, w, y, M, N, K);
    }
}

void launch_gemm_fp8(const uint16_t * x,
                     const uint8_t * w_fp8,
                     const uint8_t * w_e8m0,
                     uint16_t * y,
                     int M, int N, int K, hipStream_t stream) {
    if (M >= 16 && (K & 31) == 0) {
        hipLaunchKernelGGL((gemm_fp8_lds64_kernel<false, false>), dim3((N + 63) / 64, (M + 63) / 64), dim3(16, 16), 0, stream, x, w_fp8, w_e8m0, y, M, N, K);
        return;
    }
    dim3 block(32, 8);
    if (M == 1) {
        hipLaunchKernelGGL((gemm_fp8_vec16_kernel<false, 1, false>), dim3((N + 7) / 8), block, 0, stream, x, w_fp8, w_e8m0, y, M, N, K);
    } else if (M <= 4) {
        hipLaunchKernelGGL((gemm_fp8_vec16_kernel<false, 4, false>), dim3((N + 7) / 8, (M + 3) / 4), block, 0, stream, x, w_fp8, w_e8m0, y, M, N, K);
    } else {
        hipLaunchKernelGGL((gemm_fp8_vec16_kernel<false, 8, false>), dim3((N + 7) / 8, (M + 7) / 8), block, 0, stream, x, w_fp8, w_e8m0, y, M, N, K);
    }
}

void launch_gemm_fp8_clamp_relu2(const uint16_t * x,
                                 const uint8_t * w_fp8,
                                 const uint8_t * w_e8m0,
                                 uint16_t * y,
                                 int M, int N, int K, hipStream_t stream) {
    if (M >= 16 && (K & 31) == 0) {
        hipLaunchKernelGGL((gemm_fp8_lds64_kernel<false, true>), dim3((N + 63) / 64, (M + 63) / 64), dim3(16, 16), 0, stream, x, w_fp8, w_e8m0, y, M, N, K);
        return;
    }
    dim3 block(32, 8);
    if (M == 1) {
        hipLaunchKernelGGL((gemm_fp8_vec16_kernel<false, 1, true>), dim3((N + 7) / 8), block, 0, stream, x, w_fp8, w_e8m0, y, M, N, K);
    } else if (M <= 4) {
        hipLaunchKernelGGL((gemm_fp8_vec16_kernel<false, 4, true>), dim3((N + 7) / 8, (M + 3) / 4), block, 0, stream, x, w_fp8, w_e8m0, y, M, N, K);
    } else {
        hipLaunchKernelGGL((gemm_fp8_vec16_kernel<false, 8, true>), dim3((N + 7) / 8, (M + 7) / 8), block, 0, stream, x, w_fp8, w_e8m0, y, M, N, K);
    }
}

void launch_gemm_fp8_f32out(const uint16_t * x,
                            const uint8_t * w_fp8,
                            const uint8_t * w_e8m0,
                            float * y,
                            int M, int N, int K, hipStream_t stream) {
    if (M >= 16 && (K & 31) == 0) {
        hipLaunchKernelGGL((gemm_fp8_lds64_kernel<true>), dim3((N + 63) / 64, (M + 63) / 64), dim3(16, 16), 0, stream, x, w_fp8, w_e8m0, y, M, N, K);
        return;
    }
    dim3 block(32, 8);
    if (M == 1) {
        hipLaunchKernelGGL((gemm_fp8_vec16_kernel<true, 1>), dim3((N + 7) / 8), block, 0, stream, x, w_fp8, w_e8m0, y, M, N, K);
    } else if (M <= 4) {
        hipLaunchKernelGGL((gemm_fp8_vec16_kernel<true, 4>), dim3((N + 7) / 8, (M + 3) / 4), block, 0, stream, x, w_fp8, w_e8m0, y, M, N, K);
    } else {
        hipLaunchKernelGGL((gemm_fp8_vec16_kernel<true, 8>), dim3((N + 7) / 8, (M + 7) / 8), block, 0, stream, x, w_fp8, w_e8m0, y, M, N, K);
    }
}

void launch_clamped_relu2_bf16(uint16_t * x, int n, float clamp_scale, hipStream_t stream) {
    hipLaunchKernelGGL(clamped_relu2_bf16_kernel, dim3((n + 255) / 256), dim3(256), 0, stream,
                       x, n, clamp_scale, 1.0f / clamp_scale);
}

} // namespace nemochonk
