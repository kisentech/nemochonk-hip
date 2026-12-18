#pragma once

#include "nemochonk/config.hpp"
#include "nemochonk/cpu_moe.hpp"
#include "nemochonk/safetensors.hpp"
#include "nemochonk/wtile_mxfp4.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace nemochonk {

struct DeviceFp8Weight {
    uint8_t * q    = nullptr; // [N, K] fp8_e4m3fn on GPU
    uint8_t * e8m0 = nullptr; // [N, K/32] ue8m0 on GPU
    int       N    = 0;
    int       K    = 0;
};

struct WideConnFactors {
    float read_f[3]  = {0.0f, 0.0f, 0.0f}; // bf16-rounded sigmoid(read_logit)
    float write_f[3] = {0.0f, 0.0f, 0.0f}; // 2 * sigmoid(write_logit)
    float ret_f[3]   = {1.0f, 1.0f, 1.0f}; // 1 - 0.1 * sigmoid(-retention_logit)
};

// Per-GPU shard of a GDP Linear Attention layer
struct GdpShard {
    int             n_heads  = 0;       // 15 on GPU 0, 9 on GPU 1 (or 24 in single-GPU mode)
    // Fused [wq; wk; wv; wo_gate; w_decay; w_beta]: [n_heads * 772, 3072] BF16 or FP8
    uint16_t *      wqkv_gdb = nullptr;
    DeviceFp8Weight wqkv_gdb_fp8;
    // Fused [q_conv; k_conv; v_conv]: [n_heads * 704, 4] BF16
    uint16_t *      qkv_conv = nullptr;
    uint16_t *      wo       = nullptr; // [3072, n_heads*64] BF16 (col-sharded!)
    DeviceFp8Weight wo_fp8;
    float *         A_log    = nullptr; // [n_heads] F32
    float *         dt_bias  = nullptr; // [n_heads] F32
    uint16_t *      o_norm   = nullptr; // [n_heads*64] BF16
};

// Per-GPU shard of a DSA Sparse MQA layer (Q/O sharded 10:6, KV & Indexer replicated)
struct DsaShard {
    int             n_q_heads  = 0;       // 10 on GPU 0, 6 on GPU 1 (or 16 single-GPU)
    DeviceFp8Weight wq;                   // [n_q_heads*256, 3072]
    DeviceFp8Weight wk;                   // [256, 3072] (replicated)
    DeviceFp8Weight wv;                   // [256, 3072] (replicated)
    DeviceFp8Weight wo;                   // [3072, n_q_heads*256] (col-sharded!)
    uint16_t *      idx_q_in_w = nullptr; // [3072] BF16
    uint16_t *      idx_q_in_b = nullptr; // [3072] BF16
    DeviceFp8Weight idx_wq_b;             // [512, 3072]
    uint16_t *      idx_wk     = nullptr; // [128, 3072] BF16
    uint16_t *      idx_wproj  = nullptr; // [4, 3072] BF16
    uint16_t *      idx_k_w    = nullptr; // [128] BF16
    uint16_t *      idx_k_b    = nullptr; // [128] BF16
};

// Per-GPU shard of Dense FFN (7680 : 4608)
struct DenseFfnShard {
    int             hidden = 0;
    DeviceFp8Weight w1; // [hidden, 3072]
    DeviceFp8Weight w2; // [3072, hidden] (col-sharded!)
};

// Per-GPU shard of Shortcut MoE
struct MoeShard {
    uint16_t *      sc_pre_norm   = nullptr; // [3072] BF16
    uint16_t *      gate_w        = nullptr; // [512, 3072] BF16
    float *         router_biases = nullptr; // [512] F32
    uint16_t *      down_proj     = nullptr; // [768, 3072] BF16
    DeviceFp8Weight down_proj_fp8;
    uint16_t *      expert_norm   = nullptr; // [768] BF16
    uint16_t *      up_proj       = nullptr; // [3072, 768] BF16
    DeviceFp8Weight up_proj_fp8;
    int             shared_hidden = 0;       // 2560 on GPU 0, 1536 on GPU 1
    DeviceFp8Weight shared_w1;               // [shared_hidden, 3072]
    DeviceFp8Weight shared_w2;               // [3072, shared_hidden] (col-sharded!)

    // VRAM Intra-Expert TP slice (when placement == VramTP):
    //   GPU 0: I_exp = 1792, GPU 1: I_exp = 2304 (or 4096 in single-GPU golden)
    int        vram_I_exp = 0;
    uint8_t *  w1_vram    = nullptr; // [512, vram_I_exp, 384]
    uint8_t *  s1_vram    = nullptr; // [512, vram_I_exp, 24]
    uint8_t *  w2_vram    = nullptr; // [512, 768, vram_I_exp/2]
    uint8_t *  s2_vram    = nullptr; // [512, 768, vram_I_exp/32]
};

struct BlockWeights {
    BlockSpec       spec;
    bool            loaded = false;
    WideConnFactors attn_conn;
    uint16_t *      attn_norm[2] = {nullptr, nullptr};
    GdpShard        gdp[2];
    DsaShard        dsa[2];

    WideConnFactors ffn_conn;
    uint16_t *      ffn_norm[2]  = {nullptr, nullptr};
    DenseFfnShard   dense_ffn[2];

    float           sc_read_f[3] = {0.0f, 0.0f, 0.0f};
    MoeShard        moe[2];

    // Host MoE pointers (valid when spec.moe_placement is HostArena1Gtt or HostArena2Anon)
    uint8_t *       host_w1     = nullptr; // [512, 4096, 384]
    uint8_t *       host_s1     = nullptr; // [512, 4096, 24]
    uint8_t *       host_w2     = nullptr; // [512, 768, 2048]
    uint8_t *       host_s2     = nullptr; // [512, 768, 128]
    // GPU 1 device pointer aliases for Arena 1 (hipHostMallocMapped, PCIe Gen4 x16 H2 DMA)
    uint8_t *       d1_alias_w1 = nullptr;
    uint8_t *       d1_alias_s1 = nullptr;
    uint8_t *       d1_alias_w2 = nullptr;
    uint8_t *       d1_alias_s2 = nullptr;
};

// Per-GPU shard of the native 3-token MTP head (mtp_layers.0, single residual, BF16 KV)
struct MtpShard {
    uint16_t *      norm_e     = nullptr; // [3072] BF16 (mtp_norm_e.weight)
    uint16_t *      norm_h     = nullptr; // [3072] BF16 (mtp_norm_h.weight)
    uint16_t *      norm_out   = nullptr; // [3072] BF16 (mtp_norm.weight)
    DeviceFp8Weight mtp_linear;           // [3072, 6144] FP8 (replicated on both GPUs)
    uint16_t *      attn_norm  = nullptr; // [3072] BF16
    uint16_t *      ffn_norm   = nullptr; // [3072] BF16
    DsaShard        dsa;                  // 10:6 sharded (or 16 single-GPU)
    MoeShard        moe;                  // Shared 2560:1536, Routed VRAM TP 1920:2176 (or 4096 single-GPU)
};

class ModelWeights {
public:
    ModelWeights() = default;
    ~ModelWeights();

    ModelWeights(const ModelWeights &)            = delete;
    ModelWeights & operator=(const ModelWeights &) = delete;

    // Load full model with dual-GPU BIA-TP + 12 VRAM MoE (1792:2304) + 12 GTT Arena 1 + 4 Anon Arena 2
    bool load_full(const std::string & model_dir, const SplitPlan & plan, std::string & err);

    // Load only Block 0 (L0+L1) and Block 3 (L5) on GPU 0 for fast golden verification
    bool load_golden_subset(const std::string & model_dir, std::string & err);

    void free_all();

    bool             is_dual_gpu()         const { return dual_gpu_; }
    const SplitPlan & plan()               const { return plan_; }
    const std::vector<BlockWeights> & blocks() const { return blocks_; }
    const uint16_t * tok_embeddings_host() const { return tok_embeddings_host_; }
    const float *    readout_factors()     const { return readout_f_; }
    const uint16_t * final_norm_w(int dev) const { return final_norm_w_[dev]; }
    const uint16_t *        lm_head_w(int dev)    const { return lm_head_w_[dev]; }
    const DeviceFp8Weight & lm_head_fp8(int dev)  const { return lm_head_fp8_[dev]; }
    bool                    lm_head_is_fp8()      const { return lm_head_is_fp8_; }
    int                     lm_head_rows(int dev) const { return lm_head_rows_[dev]; }
    int              lm_head_off(int dev)  const { return lm_head_off_[dev]; }
    bool             has_mtp()             const { return mtp_loaded_; }
    const MtpShard & mtp(int dev)          const { return mtp_[dev]; }

private:
    bool load_block_dual(const SafetensorsModel & st, BlockWeights & blk,
                         uint8_t *& arena1_cur, uint8_t *& arena2_cur, std::string & err);
    bool load_block_single(const SafetensorsModel & st, BlockWeights & blk, std::string & err);
    bool load_mtp(const SafetensorsModel & st, bool dual_gpu, std::string & err);

    void * alloc_gpu(int dev, size_t nbytes);
    void   upload_bf16_rows(int dev, const SafetensorsModel & st, const std::string & name,
                            int row_off, int n_rows, int cols, uint16_t *& dst);
    void   upload_bf16_cols(int dev, const SafetensorsModel & st, const std::string & name,
                            int rows, int col_off, int n_cols, int full_cols, uint16_t *& dst);
    void   upload_bf16_as_f32_slice(int dev, const SafetensorsModel & st, const std::string & name,
                                    int off, int count, float *& dst);
    void   upload_f32(int dev, const SafetensorsModel & st, const std::string & name, float *& dst);
    void   upload_fp8_rows(int dev, const SafetensorsModel & st, const std::string & w_name,
                           int row_off, int n_rows, int K, DeviceFp8Weight & dst);
    void   upload_bf16_rows_as_fp8(int dev, const SafetensorsModel & st, const std::string & w_name,
                                   int row_off, int n_rows, int K, DeviceFp8Weight & dst);
    void   upload_bf16_buf_as_fp8(int dev, const uint16_t * src, int n_rows, int K, DeviceFp8Weight & dst);
    void   upload_fp8_cols(int dev, const SafetensorsModel & st, const std::string & w_name,
                           int N, int col_off, int n_cols, int full_K, DeviceFp8Weight & dst);
    void   load_wide_conn(const SafetensorsModel & st, const std::string & prefix, WideConnFactors & out);
    void   load_read_factors(const SafetensorsModel & st, const std::string & name, float out[3]);

    bool      dual_gpu_ = false;
    SplitPlan plan_;
    std::vector<BlockWeights> blocks_;

    uint16_t * tok_embeddings_host_ = nullptr; // [262144, 3072] BF16 in Arena 2
    float      readout_f_[3]        = {0.0f, 0.0f, 0.0f};
    uint16_t * final_norm_w_[2]     = {nullptr, nullptr};
    uint16_t *      lm_head_w_[2]    = {nullptr, nullptr};
    DeviceFp8Weight lm_head_fp8_[2];
    bool            lm_head_is_fp8_  = false;
    bool            gdp_is_fp8_      = false;
    bool            moe_proj_is_fp8_ = false;
    int             lm_head_rows_[2] = {0, 0};
    int        lm_head_off_[2]      = {0, 0};
    bool       mtp_loaded_          = false;
    MtpShard   mtp_[2];

    HostArena arena1_gtt_;
    HostArena arena2_anon_;
    std::vector<std::pair<int, void *>> gpu_allocs_;
};

} // namespace nemochonk
