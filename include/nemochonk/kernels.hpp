#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace nemochonk {

// ---------------------------------------------------------------------------
// Wide Residual, Norms & Dual-GPU Coherent AllReduce (src/kernels/wide_residual.hip)
// ---------------------------------------------------------------------------

void launch_wide_init_streams(const uint16_t * emb_bf16,
                              uint16_t * streams_bf16,
                              int T, int D, hipStream_t stream);

void launch_wide_read_rmsnorm(const uint16_t * streams_bf16,
                              const float * read_factors_3,
                              const uint16_t * norm_w_bf16,
                              uint16_t * out_bf16,
                              int T, int D, float eps, hipStream_t stream);

void launch_wide_write(uint16_t * streams_bf16,
                       const uint16_t * update_bf16,
                       const float * write_factors_3,
                       const float * retention_factors_3,
                       int T, int D, hipStream_t stream);

// Coherent dual-GPU AllReduce of BF16 partial [T, D] (both GPUs write to self_buf,
// system-scope atomic barrier, then sum self + peer -> out_bf16).
// Deterministic order: always GPU 0 + GPU 1 (identical on both GPUs!).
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
                    const uint32_t * seq_base_ptr = nullptr);

// Fused Coherent dual-GPU AllReduce + optional extra_update (e.g., routed_out) + WideResidual Write.
// Deterministic order: total_update = (gpu0_partial + gpu1_partial) + extra_update.
void launch_ar_wide_write(uint16_t * streams_bf16,
                          const uint16_t * local_partial,
                          const uint16_t * extra_update, // may be nullptr
                          uint16_t * self_mapped,
                          const uint16_t * peer_mapped,
                          uint32_t * flag_self,
                          const uint32_t * flag_peer,
                          uint32_t seq,
                          int dev_id,
                          const float * write_factors_3,
                          const float * retention_factors_3,
                          int T, int D, hipStream_t stream,
                          const uint32_t * seq_base_ptr = nullptr);

void launch_rmsnorm_bf16(const uint16_t * x_bf16,
                         const uint16_t * w_bf16,
                         uint16_t * out_bf16,
                         int T, int D, float eps, hipStream_t stream);

void launch_layernorm_bf16(const uint16_t * x_bf16,
                           const uint16_t * w_bf16,
                           const uint16_t * b_bf16,
                           uint16_t * out_bf16,
                           int T, int D, float eps, hipStream_t stream);

void launch_add_bf16(const uint16_t * a, const uint16_t * b, uint16_t * out,
                     int n, hipStream_t stream);

// Local argmax over a shard of FP32 logits [N_local], adding vocab_offset to token_id.
struct ArgmaxResult {
    float   val;
    int32_t id;
};
void launch_local_argmax_f32(const float * logits, int N_local, int vocab_offset,
                             ArgmaxResult * out_dev, hipStream_t stream);

void launch_filter_logits_f32(const float * logits, int N_local, int vocab_offset,
                              float min_thresh, ArgmaxResult * out_cands, int max_cands,
                              int32_t * out_count, hipStream_t stream);

// ---------------------------------------------------------------------------
// Trunk GEMV / GEMM & Activations (src/kernels/trunk_gemm.hip)
// ---------------------------------------------------------------------------

void launch_gemm_bf16(const uint16_t * x, const uint16_t * w, uint16_t * y,
                      int M, int N, int K, hipStream_t stream);

void launch_gemm_bf16_f32out(const uint16_t * x, const uint16_t * w, float * y,
                             int M, int N, int K, hipStream_t stream);

void launch_gemm_fp8(const uint16_t * x,
                     const uint8_t * w_fp8,
                     const uint8_t * w_e8m0,
                     uint16_t * y,
                     int M, int N, int K, hipStream_t stream);

void launch_gemm_fp8_clamp_relu2(const uint16_t * x,
                                 const uint8_t * w_fp8,
                                 const uint8_t * w_e8m0,
                                 uint16_t * y,
                                 int M, int N, int K, hipStream_t stream);

void launch_gemm_fp8_f32out(const uint16_t * x,
                            const uint8_t * w_fp8,
                            const uint8_t * w_e8m0,
                            float * y,
                            int M, int N, int K, hipStream_t stream);

void launch_clamped_relu2_bf16(uint16_t * x, int n, float clamp_scale, hipStream_t stream);

// ---------------------------------------------------------------------------
// GDP Linear Attention (src/kernels/gdp_linear_attn.hip)
// ---------------------------------------------------------------------------

void launch_gdp_conv1d_silu_strided(const uint16_t * inp, int in_stride,
                                    const uint16_t * conv_w,
                                    uint16_t * conv_state,
                                    uint16_t * out,
                                    int T, int C, hipStream_t stream,
                                    uint16_t * conv_snap_4 = nullptr);

void launch_gdp_recurrence_fused_norm(const uint16_t * qkv_conv_out,
                                      const uint16_t * qkv_gdb_raw,
                                      const float * A_log,
                                      const float * dt_bias,
                                      const uint16_t * o_norm_w,
                                      float * state,
                                      uint16_t * out_onorm_bf16,
                                      int T, int H, float eps, hipStream_t stream,
                                      float * state_snap_4 = nullptr);

void launch_gdp_conv1d_silu(const uint16_t * inp,
                            const uint16_t * conv_w,
                            uint16_t * conv_state,
                            uint16_t * out,
                            int T, int C, hipStream_t stream);

void launch_gdp_recurrence(const uint16_t * q,
                           const uint16_t * k,
                           const uint16_t * v,
                           const uint16_t * decay_raw,
                           const uint16_t * beta_raw,
                           const float * A_log,
                           const float * dt_bias,
                           float * state,
                           float * out,
                           int T, int H, hipStream_t stream);

void launch_gdp_rms_norm_gated(const float * o_f32,
                               const uint16_t * gate_bf16,
                               const uint16_t * o_norm_w_bf16,
                               uint16_t * out_bf16,
                               int T, int H, int V_dim, float eps, hipStream_t stream);

// ---------------------------------------------------------------------------
// DSA Sparse MQA + FP8 Indexer (src/kernels/dsa_sparse_attn.hip)
// ---------------------------------------------------------------------------

void launch_dsa_kv_write_fp8(const uint16_t * k_bf16,
                             const uint16_t * v_bf16,
                             uint8_t * kv_cache_u8,
                             int T, int pos0, hipStream_t stream,
                             const int32_t * pos0_ptr = nullptr);

void launch_dsa_kv_write_bf16(const uint16_t * k_bf16,
                              const uint16_t * v_bf16,
                              uint16_t * kv_cache_bf16,
                              int T, int pos0, hipStream_t stream);

void launch_dsa_indexer_k_write(const uint16_t * k_raw,
                                const uint16_t * k_norm_w,
                                const uint16_t * k_norm_b,
                                uint8_t * idx_k_cache,
                                int T, int pos0, float eps, hipStream_t stream,
                                const int32_t * pos0_ptr = nullptr);

void launch_dsa_indexer_scores(const uint16_t * q_idx,
                               const uint16_t * w_idx,
                               const uint8_t * idx_k_cache,
                               float * scores_out,
                               int T, int pos0, int total_kv, hipStream_t stream,
                               const int32_t * pos0_ptr = nullptr);

void launch_dsa_indexer_topk(const float * scores,
                             int32_t * topk_indices,
                             int T, int pos0, int total_kv, int K_top, hipStream_t stream,
                             const int32_t * pos0_ptr = nullptr);

void launch_dsa_mqa_fwd_fp8(const uint16_t * q_bf16,
                            const uint8_t * kv_cache_u8,
                            const int32_t * topk_indices,
                            uint16_t * out_bf16,
                            int T, int H, int pos0, int K_top, hipStream_t stream,
                            const int32_t * pos0_ptr = nullptr,
                            float * split_buf = nullptr);

void launch_dsa_mqa_fwd_bf16(const uint16_t * q_bf16,
                             const uint16_t * kv_cache_bf16,
                             const int32_t * topk_indices,
                             uint16_t * out_bf16,
                             int T, int H, int pos0, int K_top, hipStream_t stream);

// ---------------------------------------------------------------------------
// Shortcut Latent MoE (src/kernels/mxfp4_moe.hip)
// ---------------------------------------------------------------------------

void launch_moe_router_topk(const float * logits_f32,
                            const float * router_biases,
                            int32_t * out_ids,
                            float * out_weights,
                            int T, int E, int K_top, float routed_scale, hipStream_t stream);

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
                          int k_start = 0, int k_end = -1,
                          int32_t * grp_offsets = nullptr,
                          int32_t * grp_tks = nullptr,
                          float * grp_y = nullptr);

} // namespace nemochonk
