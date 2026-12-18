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

__device__ __forceinline__ float warp_sum32(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__global__ void wide_init_streams_kernel(const uint16_t * __restrict__ emb,
                                         uint16_t * __restrict__ streams,
                                         int T, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * D;
    if (idx >= total) return;
    const int t = idx / D;
    const int d = idx % D;
    const uint16_t v = emb[idx];
    uint16_t * dst = streams + static_cast<size_t>(t) * 3 * D;
    dst[0 * D + d] = v;
    dst[1 * D + d] = v;
    dst[2 * D + d] = v;
}

__global__ void wide_read_rmsnorm_kernel(const uint16_t * __restrict__ streams,
                                         float f0, float f1, float f2,
                                         const uint16_t * __restrict__ norm_w,
                                         uint16_t * __restrict__ out,
                                         int D, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const uint16_t * s0 = streams + static_cast<size_t>(t) * 3 * D;
    const uint16_t * s1 = s0 + D;
    const uint16_t * s2 = s1 + D;

    float sq_sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float mix = f0 * d_bf16_to_f32(s0[d]) +
                    f1 * d_bf16_to_f32(s1[d]) +
                    f2 * d_bf16_to_f32(s2[d]);
        float x = d_bf16_to_f32(d_f32_to_bf16(mix));
        sq_sum += x * x;
    }

    sq_sum = warp_sum32(sq_sum);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = sq_sum;
    __syncthreads();

    float total_sq = (tid < 8) ? smem[tid] : 0.0f;
    if (tid < 32) {
        for (int off = 4; off > 0; off >>= 1) total_sq += __shfl_xor(total_sq, off, 32);
        if (tid == 0) smem[0] = rsqrtf(total_sq / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    uint16_t * dst = out + static_cast<size_t>(t) * D;
    for (int d = tid; d < D; d += blockDim.x) {
        float mix = f0 * d_bf16_to_f32(s0[d]) +
                    f1 * d_bf16_to_f32(s1[d]) +
                    f2 * d_bf16_to_f32(s2[d]);
        float x = d_bf16_to_f32(d_f32_to_bf16(mix));
        dst[d] = d_f32_to_bf16(x * inv_rms * d_bf16_to_f32(norm_w[d]));
    }
}

__global__ void wide_write_kernel(uint16_t * __restrict__ streams,
                                  const uint16_t * __restrict__ update,
                                  float w0, float w1, float w2,
                                  float r0, float r1, float r2,
                                  int T, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * D;
    if (idx >= total) return;
    const int t = idx / D;
    const int d = idx % D;
    const float upd = d_bf16_to_f32(update[idx]);
    uint16_t * base = streams + static_cast<size_t>(t) * 3 * D;
    base[0 * D + d] = d_f32_to_bf16(d_bf16_to_f32(base[0 * D + d]) * r0 + upd * w0);
    base[1 * D + d] = d_f32_to_bf16(d_bf16_to_f32(base[1 * D + d]) * r1 + upd * w1);
    base[2 * D + d] = d_f32_to_bf16(d_bf16_to_f32(base[2 * D + d]) * r2 + upd * w2);
}

// Single-block coherent AllReduce for small decode payloads (n_elems <= 4*3072)
__global__ void ar_bf16_single_kernel(const uint16_t * __restrict__ local_bf16,
                                      uint16_t * __restrict__ self_mapped,
                                      const uint16_t * __restrict__ peer_mapped,
                                      uint32_t * __restrict__ flag_self,
                                      const uint32_t * __restrict__ flag_peer,
                                      uint32_t seq,
                                      const uint32_t * __restrict__ seq_base_ptr,
                                      int dev_id,
                                      uint16_t * __restrict__ out_bf16,
                                      int n_elems) {
    const int tid = threadIdx.x;
    for (int i = tid; i < n_elems; i += blockDim.x) {
        self_mapped[i] = local_bf16[i];
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t real_seq = seq_base_ptr ? (*seq_base_ptr + seq) : seq;
        __threadfence_system();
        __hip_atomic_store(flag_self, real_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(flag_peer, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < real_seq) {}
    }
    __syncthreads();
    for (int i = tid; i < n_elems; i += blockDim.x) {
        float a = d_bf16_to_f32(local_bf16[i]);
        float b = d_bf16_to_f32(peer_mapped[i]);
        float sum = (dev_id == 0) ? (a + b) : (b + a);
        out_bf16[i] = d_f32_to_bf16(sum);
    }
}

// Multi-block copy + barrier + sum for large prefill payloads
__global__ void ar_copy_to_mapped_kernel(const uint16_t * __restrict__ src,
                                         uint16_t * __restrict__ dst,
                                         int n_elems) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elems) dst[idx] = src[idx];
}

__global__ void ar_barrier_kernel(uint32_t * __restrict__ flag_self,
                                  const uint32_t * __restrict__ flag_peer,
                                  uint32_t seq) {
    __threadfence_system();
    __hip_atomic_store(flag_self, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    while (__hip_atomic_load(flag_peer, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
}

__global__ void ar_sum_bf16_kernel(const uint16_t * __restrict__ local_bf16,
                                   const uint16_t * __restrict__ peer_mapped,
                                   uint16_t * __restrict__ out_bf16,
                                   int dev_id, int n_elems) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    float a = d_bf16_to_f32(local_bf16[idx]);
    float b = d_bf16_to_f32(peer_mapped[idx]);
    out_bf16[idx] = d_f32_to_bf16((dev_id == 0) ? (a + b) : (b + a));
}

// Fused single-block Coherent AllReduce + optional extra_update + WideResidual Write (decode T <= 4)
__global__ void ar_wide_write_single_kernel(uint16_t * __restrict__ streams,
                                            const uint16_t * __restrict__ local_partial,
                                            const uint16_t * __restrict__ extra_update,
                                            uint16_t * __restrict__ self_mapped,
                                            const uint16_t * __restrict__ peer_mapped,
                                            uint32_t * __restrict__ flag_self,
                                            const uint32_t * __restrict__ flag_peer,
                                            uint32_t seq,
                                            const uint32_t * __restrict__ seq_base_ptr,
                                            int dev_id,
                                            float w0, float w1, float w2,
                                            float r0, float r1, float r2,
                                            int T, int D) {
    const int tid = threadIdx.x;
    const int total = T * D;
    for (int i = tid; i < total; i += blockDim.x) {
        self_mapped[i] = local_partial[i];
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t real_seq = seq_base_ptr ? (*seq_base_ptr + seq) : seq;
        __threadfence_system();
        __hip_atomic_store(flag_self, real_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(flag_peer, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < real_seq) {}
    }
    __syncthreads();
    for (int i = tid; i < total; i += blockDim.x) {
        const int t = i / D;
        const int d = i % D;
        float a = d_bf16_to_f32(local_partial[i]);
        float b = d_bf16_to_f32(peer_mapped[i]);
        float upd = d_bf16_to_f32(d_f32_to_bf16((dev_id == 0) ? (a + b) : (b + a)));
        if (extra_update) {
            upd = d_bf16_to_f32(d_f32_to_bf16(upd + d_bf16_to_f32(extra_update[i])));
        }
        uint16_t * base = streams + static_cast<size_t>(t) * 3 * D;
        base[0 * D + d] = d_f32_to_bf16(d_bf16_to_f32(base[0 * D + d]) * r0 + upd * w0);
        base[1 * D + d] = d_f32_to_bf16(d_bf16_to_f32(base[1 * D + d]) * r1 + upd * w1);
        base[2 * D + d] = d_f32_to_bf16(d_bf16_to_f32(base[2 * D + d]) * r2 + upd * w2);
    }
}

__global__ void ar_wide_write_multi_kernel(uint16_t * __restrict__ streams,
                                           const uint16_t * __restrict__ local_partial,
                                           const uint16_t * __restrict__ extra_update,
                                           const uint16_t * __restrict__ peer_mapped,
                                           int dev_id,
                                           float w0, float w1, float w2,
                                           float r0, float r1, float r2,
                                           int T, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * D;
    if (i >= total) return;
    const int t = i / D;
    const int d = i % D;
    float a = d_bf16_to_f32(local_partial[i]);
    float b = d_bf16_to_f32(peer_mapped[i]);
    float upd = d_bf16_to_f32(d_f32_to_bf16((dev_id == 0) ? (a + b) : (b + a)));
    if (extra_update) {
        upd = d_bf16_to_f32(d_f32_to_bf16(upd + d_bf16_to_f32(extra_update[i])));
    }
    uint16_t * base = streams + static_cast<size_t>(t) * 3 * D;
    base[0 * D + d] = d_f32_to_bf16(d_bf16_to_f32(base[0 * D + d]) * r0 + upd * w0);
    base[1 * D + d] = d_f32_to_bf16(d_bf16_to_f32(base[1 * D + d]) * r1 + upd * w1);
    base[2 * D + d] = d_f32_to_bf16(d_bf16_to_f32(base[2 * D + d]) * r2 + upd * w2);
}

__global__ void rmsnorm_bf16_kernel(const uint16_t * __restrict__ x,
                                    const uint16_t * __restrict__ w,
                                    uint16_t * __restrict__ out,
                                    int D, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const uint16_t * src = x + static_cast<size_t>(t) * D;
    uint16_t * dst = out + static_cast<size_t>(t) * D;

    float sq_sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = d_bf16_to_f32(src[d]);
        sq_sum += v * v;
    }
    sq_sum = warp_sum32(sq_sum);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = sq_sum;
    __syncthreads();

    float total_sq = (tid < 8) ? smem[tid] : 0.0f;
    if (tid < 32) {
        for (int off = 4; off > 0; off >>= 1) total_sq += __shfl_xor(total_sq, off, 32);
        if (tid == 0) smem[0] = rsqrtf(total_sq / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    for (int d = tid; d < D; d += blockDim.x) {
        dst[d] = d_f32_to_bf16(d_bf16_to_f32(src[d]) * inv_rms * d_bf16_to_f32(w[d]));
    }
}

__global__ void layernorm_bf16_kernel(const uint16_t * __restrict__ x,
                                      const uint16_t * __restrict__ w,
                                      const uint16_t * __restrict__ b,
                                      uint16_t * __restrict__ out,
                                      int D, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const uint16_t * src = x + static_cast<size_t>(t) * D;
    uint16_t * dst = out + static_cast<size_t>(t) * D;

    float sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) sum += d_bf16_to_f32(src[d]);
    sum = warp_sum32(sum);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = sum;
    __syncthreads();
    float total_sum = (tid < 8) ? smem[tid] : 0.0f;
    if (tid < 32) {
        for (int off = 4; off > 0; off >>= 1) total_sum += __shfl_xor(total_sum, off, 32);
        if (tid == 0) smem[0] = total_sum / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = smem[0];

    float var_sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float diff = d_bf16_to_f32(src[d]) - mean;
        var_sum += diff * diff;
    }
    var_sum = warp_sum32(var_sum);
    if ((tid & 31) == 0) smem[tid >> 5] = var_sum;
    __syncthreads();
    float total_var = (tid < 8) ? smem[tid] : 0.0f;
    if (tid < 32) {
        for (int off = 4; off > 0; off >>= 1) total_var += __shfl_xor(total_var, off, 32);
        if (tid == 0) smem[0] = rsqrtf(total_var / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_std = smem[0];

    for (int d = tid; d < D; d += blockDim.x) {
        float y = (d_bf16_to_f32(src[d]) - mean) * inv_std * d_bf16_to_f32(w[d]) + d_bf16_to_f32(b[d]);
        dst[d] = d_f32_to_bf16(y);
    }
}

__global__ void add_bf16_kernel(const uint16_t * __restrict__ a,
                                const uint16_t * __restrict__ b,
                                uint16_t * __restrict__ out,
                                int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = d_f32_to_bf16(d_bf16_to_f32(a[idx]) + d_bf16_to_f32(b[idx]));
    }
}

__global__ void local_argmax_f32_kernel(const float * __restrict__ logits,
                                        int N_local, int vocab_offset,
                                        ArgmaxResult * __restrict__ out) {
    const int tid = threadIdx.x; // 0..255
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int i = tid; i < N_local; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float   sh_v[256];
    __shared__ int32_t sh_i[256];
    sh_v[tid] = best_v;
    sh_i[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float ov = sh_v[tid + s];
            int32_t oi = sh_i[tid + s];
            if (ov > sh_v[tid] || (ov == sh_v[tid] && oi < sh_i[tid])) {
                sh_v[tid] = ov;
                sh_i[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out->val = sh_v[0];
        out->id  = sh_i[0] + vocab_offset;
    }
}

__global__ void filter_logits_f32_kernel(const float * __restrict__ logits,
                                         int N_local, int vocab_offset,
                                         float min_thresh,
                                         ArgmaxResult * __restrict__ out_cands,
                                         int max_cands,
                                         int32_t * __restrict__ out_count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N_local; i += stride) {
        float v = logits[i];
        if (v >= min_thresh) {
            int pos = atomicAdd(out_count, 1);
            if (pos < max_cands) {
                out_cands[pos].val = v;
                out_cands[pos].id  = i + vocab_offset;
            }
        }
    }
}

} // namespace

void launch_wide_init_streams(const uint16_t * emb_bf16,
                              uint16_t * streams_bf16,
                              int T, int D, hipStream_t stream) {
    int total = T * D;
    hipLaunchKernelGGL(wide_init_streams_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                       emb_bf16, streams_bf16, T, D);
}

void launch_wide_read_rmsnorm(const uint16_t * streams_bf16,
                              const float * read_factors_3,
                              const uint16_t * norm_w_bf16,
                              uint16_t * out_bf16,
                              int T, int D, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(wide_read_rmsnorm_kernel, dim3(T), dim3(256), 0, stream,
                       streams_bf16,
                       read_factors_3[0], read_factors_3[1], read_factors_3[2],
                       norm_w_bf16, out_bf16, D, eps);
}

void launch_wide_write(uint16_t * streams_bf16,
                       const uint16_t * update_bf16,
                       const float * write_factors_3,
                       const float * retention_factors_3,
                       int T, int D, hipStream_t stream) {
    int total = T * D;
    hipLaunchKernelGGL(wide_write_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                       streams_bf16, update_bf16,
                       write_factors_3[0], write_factors_3[1], write_factors_3[2],
                       retention_factors_3[0], retention_factors_3[1], retention_factors_3[2],
                       T, D);
}

void launch_ar_bf16(const uint16_t * local_bf16,
                    uint16_t * self_mapped,
                    const uint16_t * peer_mapped,
                    uint32_t * flag_self,
                    const uint32_t * flag_peer,
                    uint32_t seq,
                    int dev_id,
                    uint16_t * out_bf16,
                    int n_elems,
                    hipStream_t stream,
                    const uint32_t * seq_base_ptr) {
    if (n_elems <= 4 * 3072) {
        hipLaunchKernelGGL(ar_bf16_single_kernel, dim3(1), dim3(512), 0, stream,
                           local_bf16, self_mapped, peer_mapped, flag_self, flag_peer,
                           seq, seq_base_ptr, dev_id, out_bf16, n_elems);
    } else {
        hipLaunchKernelGGL(ar_copy_to_mapped_kernel, dim3((n_elems + 255) / 256), dim3(256), 0, stream,
                           local_bf16, self_mapped, n_elems);
        hipLaunchKernelGGL(ar_barrier_kernel, dim3(1), dim3(1), 0, stream,
                           flag_self, flag_peer, seq);
        hipLaunchKernelGGL(ar_sum_bf16_kernel, dim3((n_elems + 255) / 256), dim3(256), 0, stream,
                           local_bf16, peer_mapped, out_bf16, dev_id, n_elems);
    }
}

void launch_ar_wide_write(uint16_t * streams_bf16,
                          const uint16_t * local_partial,
                          const uint16_t * extra_update,
                          uint16_t * self_mapped,
                          const uint16_t * peer_mapped,
                          uint32_t * flag_self,
                          const uint32_t * flag_peer,
                          uint32_t seq,
                          int dev_id,
                          const float * write_factors_3,
                          const float * retention_factors_3,
                          int T, int D, hipStream_t stream,
                          const uint32_t * seq_base_ptr) {
    const int total = T * D;
    if (T <= 4) {
        hipLaunchKernelGGL(ar_wide_write_single_kernel, dim3(1), dim3(512), 0, stream,
                           streams_bf16, local_partial, extra_update,
                           self_mapped, peer_mapped, flag_self, flag_peer,
                           seq, seq_base_ptr, dev_id,
                           write_factors_3[0], write_factors_3[1], write_factors_3[2],
                           retention_factors_3[0], retention_factors_3[1], retention_factors_3[2],
                           T, D);
    } else {
        hipLaunchKernelGGL(ar_copy_to_mapped_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                           local_partial, self_mapped, total);
        hipLaunchKernelGGL(ar_barrier_kernel, dim3(1), dim3(1), 0, stream,
                           flag_self, flag_peer, seq);
        hipLaunchKernelGGL(ar_wide_write_multi_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                           streams_bf16, local_partial, extra_update, peer_mapped, dev_id,
                           write_factors_3[0], write_factors_3[1], write_factors_3[2],
                           retention_factors_3[0], retention_factors_3[1], retention_factors_3[2],
                           T, D);
    }
}

void launch_rmsnorm_bf16(const uint16_t * x_bf16,
                         const uint16_t * w_bf16,
                         uint16_t * out_bf16,
                         int T, int D, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(rmsnorm_bf16_kernel, dim3(T), dim3(256), 0, stream,
                       x_bf16, w_bf16, out_bf16, D, eps);
}

void launch_layernorm_bf16(const uint16_t * x_bf16,
                           const uint16_t * w_bf16,
                           const uint16_t * b_bf16,
                           uint16_t * out_bf16,
                           int T, int D, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(layernorm_bf16_kernel, dim3(T), dim3(256), 0, stream,
                       x_bf16, w_bf16, b_bf16, out_bf16, D, eps);
}

void launch_add_bf16(const uint16_t * a, const uint16_t * b, uint16_t * out,
                     int n, hipStream_t stream) {
    hipLaunchKernelGGL(add_bf16_kernel, dim3((n + 255) / 256), dim3(256), 0, stream,
                       a, b, out, n);
}

void launch_local_argmax_f32(const float * logits, int N_local, int vocab_offset,
                             ArgmaxResult * out_dev, hipStream_t stream) {
    hipLaunchKernelGGL(local_argmax_f32_kernel, dim3(1), dim3(256), 0, stream,
                       logits, N_local, vocab_offset, out_dev);
}

void launch_filter_logits_f32(const float * logits, int N_local, int vocab_offset,
                              float min_thresh, ArgmaxResult * out_cands, int max_cands,
                              int32_t * out_count, hipStream_t stream) {
    (void)hipMemsetAsync(out_count, 0, sizeof(int32_t), stream);
    hipLaunchKernelGGL(filter_logits_f32_kernel, dim3(128), dim3(256), 0, stream,
                       logits, N_local, vocab_offset, min_thresh, out_cands, max_cands, out_count);
}

} // namespace nemochonk
