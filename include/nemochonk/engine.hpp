#pragma once

#include "nemochonk/config.hpp"
#include "nemochonk/cpu_moe.hpp"
#include "nemochonk/kernels.hpp"
#include "nemochonk/model.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nemochonk {

struct SamplingParams {
    float    temperature = ModelConfig::DEFAULT_TEMP;
    float    top_p       = ModelConfig::DEFAULT_TOP_P;
    float    min_p       = ModelConfig::DEFAULT_MIN_P;
    uint64_t seed        = 42;
};

// Host-RAM snapshot of Engine recurrent (GDP) + KV (DSA) state at an exact token boundary
struct EngineStateSnapshot {
    int                  cur_pos = 0;
    int                  mtp_pos = 0;
    std::vector<int32_t> tokens;
    std::vector<uint8_t> gdp_state[2];   // packed 32x (gdp_S + gdp_conv) per GPU
    std::vector<uint8_t> dsa_kv_all;     // 8x [cur_pos, 528] U8 (single copy; mirrored on both GPUs)
    std::vector<uint8_t> dsa_idx_k_all;  // 8x [cur_pos, 132] U8 (single copy; mirrored on both GPUs)

    size_t ram_bytes() const {
        return gdp_state[0].size() + gdp_state[1].size() + dsa_kv_all.size() + dsa_idx_k_all.size()
             + tokens.size() * sizeof(int32_t);
    }
};

struct RoutingOverlapStats {
    uint64_t windows_4tok    = 0;
    uint64_t sum_unique_4tok = 0;
    int32_t  hist[ModelConfig::N_MOE_LAYERS][4][ModelConfig::MOE_TOPK] = {};
    int      hist_len[ModelConfig::N_MOE_LAYERS] = {};

    void record(int moe_idx, const int32_t * ids_10);
    double avg_unique_per_4tok() const {
        return windows_4tok ? (static_cast<double>(sum_unique_4tok) / windows_4tok) : 0.0;
    }
};

class Engine {
public:
    Engine() = default;
    ~Engine();

    Engine(const Engine &)            = delete;
    Engine & operator=(const Engine &) = delete;

    bool init(const ModelWeights * weights, int max_ctx, int max_batch, int cpu_threads, std::string & err);
    void shutdown();

    void reset_state();
    int  cur_pos() const { return cur_pos_; }
    bool has_mtp() const { return weights_ && weights_->has_mtp(); }

    // Save/restore full GPU recurrent (GDP) + KV (DSA) state to/from Host RAM (~15-85 ms even at 47K ctx!)
    bool save_state(const std::vector<int32_t> & tokens, EngineStateSnapshot & out);
    bool restore_state(const EngineStateSnapshot & snap);

    // Forward T tokens (1 <= T <= max_batch).
    // If out_logits != nullptr, fills full [VOCAB_SIZE] FP32 logits for the last token.
    // If out_logits == nullptr, runs distributed greedy argmax and writes result to *out_greedy_id (fast path).
    bool forward_tokens(const int32_t * tokens, int T, float * out_logits, int32_t * out_greedy_id = nullptr);

    // D2: Forward T tokens and sample on device (GPU max_logit + min_p compaction -> CPU top_p/RNG).
    // Avoids copying 1 MB FP32 logits across PCIe on every decode step while keeping top_p & RNG exact.
    bool forward_tokens_sample(const int32_t * tokens, int T,
                               const SamplingParams & sp, uint64_t & rng_state,
                               int32_t & out_id);

    // Phase 6: 3-token MTP speculative greedy step (drafts up to 3 tokens on VRAM mtp_layers.0,
    // verifies B<=4 in one main-model pass, rolls back GDP state ring & DSA KV on rejection).
    // Requires forward_tokens() to have just processed the prompt (so main_h_cur_ is valid).
    // Writes accepted + bonus tokens into out_tokens[0..n_emitted-1], updates cur_tok to the last emitted token,
    // and returns n_emitted (1..4, or 0 on error).
    int mtp_step_greedy(int32_t & cur_tok, int32_t * out_tokens, int max_out,
                        int & out_drafted, int & out_accepted);

    static int32_t sample_token(const float * logits, int vocab_size,
                                const SamplingParams & sp, uint64_t & rng_state);

    // Phase 2 golden verification (single-GPU subset)
    bool verify_golden(const std::string & golden_dir);

    void enable_routing_stats(bool on) { collect_routing_stats_ = on; }
    const RoutingOverlapStats & routing_stats() const { return routing_stats_; }

private:
    struct DeviceRuntime {
        int         dev_id     = 0;
        hipStream_t stream     = nullptr;
        hipStream_t aux_stream = nullptr; // used on GPU 1 for H2 mapped DMA MoE overlap

        // Per-layer recurrent & KV state
        std::vector<float *>    gdp_S;        // 32 x [local_heads, 64, 128] F32
        std::vector<uint16_t *> gdp_conv;     // 32 x [local_heads*704, 3] BF16 (fused q/k/v)
        std::vector<float *>    gdp_S_snap;   // 32 x [4, local_heads, 64, 128] F32 (MTP 4-slot rollback)
        std::vector<uint16_t *> gdp_conv_snap;// 32 x [4, local_heads*704, 3] BF16
        std::vector<uint8_t *>  dsa_kv;       // 8 x [max_ctx, 528] U8
        std::vector<uint8_t *>  dsa_idx_k;    // 8 x [max_ctx, 132] U8
        uint16_t *              mtp_kv_bf16 = nullptr; // [max_ctx, 512] BF16 (K+V)
        uint8_t *               mtp_idx_k   = nullptr; // [max_ctx, 132] U8

        // Activations
        uint16_t * emb         = nullptr; // [B, 3072]
        uint16_t * streams     = nullptr; // [B, 3, 3072]
        uint16_t * norm        = nullptr; // [B, 3072]
        uint16_t * sc_norm     = nullptr; // [B, 3072]
        uint16_t * partial     = nullptr; // [B, 3072]
        uint16_t * routed_out  = nullptr; // [B, 3072]
        uint16_t * ffn_h       = nullptr; // [B, max_hidden]

        uint16_t * gdp_qkv_gdb = nullptr; // [B, local_heads*772] BF16
        uint16_t * gdp_qkv_c   = nullptr; // [B, local_heads*704] BF16
        uint16_t * gdp_onorm   = nullptr; // [B, local_heads*64] BF16

        uint16_t * dsa_q       = nullptr;
        uint16_t * dsa_k       = nullptr;
        uint16_t * dsa_v       = nullptr;
        uint16_t * dsa_o       = nullptr;
        uint16_t * idx_qin     = nullptr;
        uint16_t * idx_q       = nullptr;
        uint16_t * idx_k       = nullptr;
        uint16_t * idx_w       = nullptr;
        float *    idx_scores    = nullptr;
        int32_t *  idx_topk      = nullptr;
        float *    dsa_split_buf = nullptr; // [dsa_qh * 16, 258] FP32 (FlashDecoding Split-KV)

        float *    moe_logits  = nullptr; // [B, 512]
        int32_t *  moe_ids     = nullptr; // [B, 10]
        float *    moe_w       = nullptr; // [B, 10]
        uint16_t * moe_lat_in  = nullptr; // [B, 768]
        uint16_t * moe_lat_p   = nullptr; // [B, 768] partial before AR
        uint16_t * moe_lat_out = nullptr; // [B, 768]
        uint16_t * moe_lat_nrm = nullptr; // [B, 768]
        uint16_t * moe_h       = nullptr; // [B, 10, max_I_exp]
        int32_t *  moe_grp_off = nullptr; // [513]
        int32_t *  moe_grp_tks = nullptr; // [B, 10]
        float *    moe_grp_y   = nullptr; // [B, 10, 768]

        uint16_t *     mtp_eh      = nullptr; // [4, 6144] BF16
        uint16_t *     mtp_res     = nullptr; // [4, 3072] BF16
        uint16_t *     mtp_h_out   = nullptr; // [4, 3072] BF16
        uint16_t *     main_h_cur  = nullptr; // [4, 3072] BF16 (last token or 4 verify tokens)
        float *        logits      = nullptr; // [4 * lm_head_rows] if MTP else [lm_head_rows]
        ArgmaxResult * argmax      = nullptr; // [4]
        ArgmaxResult * cand_buf    = nullptr; // [kMaxSampleCands] for D2 GPU min_p compaction
        int32_t *      cand_cnt    = nullptr; // [1]
    };

    static constexpr int kMaxSampleCands = 4096;
    static constexpr int kIdxScoreSlab   = 256;
    static constexpr size_t kMoePackBytes = 128 + ModelConfig::MOE_LATENT_DIM * 2; // 1664 B

    void run_block_dual(int block_idx, int T, int pos0);
    void run_block_single(int block_idx, int T, int pos0);
    void run_mtp_dual(const int32_t * tokens, const uint16_t * h_in_dev[2], int T, int pos0,
                      bool compute_greedy, int32_t * out_greedy_id);
    void run_mtp_single(const uint16_t * emb_d, const uint16_t * h_in_d, int T, int pos0);
    void rollback_gdp_to_slot(int slot);
    void enqueue_vram_block_gpu(int d, int block_idx, uint32_t & local_seq, bool use_indexer);
    void capture_vram_prefix_graphs(bool use_indexer);

    const ModelWeights * weights_ = nullptr;
    int  max_ctx_   = 0;
    int  max_batch_ = 0;
    int  cur_pos_   = 0;
    int  mtp_pos_   = 0;
    bool dual_gpu_  = false;
    bool capture_gdp_snaps_ = false;

    DeviceRuntime               rt_[2];
    std::unique_ptr<CpuMoePool> cpu_moe_;

    // Coherent mapped host memory for dual-GPU AllReduce (4-slot ring buffer to prevent overwrite races!)
    static constexpr int kArRingSlots = 4;
    uint16_t * ar_buf_[2][kArRingSlots] = {};
    uint32_t * ar_flag_[2]  = {nullptr, nullptr};
    uint32_t   ar_seq_      = 0;

    // Pinned host staging for embeddings & Host MoE
    uint16_t *     h_emb_stage_   = nullptr;
    uint16_t *     h_moe_lat_in_  = nullptr;
    uint16_t *     h_moe_lat_out_ = nullptr;
    int32_t *      h_moe_ids_     = nullptr;
    float *        h_moe_w_       = nullptr;
    ArgmaxResult * h_argmax_[2]   = {nullptr, nullptr};
    ArgmaxResult * h_cand_buf_[2] = {nullptr, nullptr};
    int32_t *      h_cand_cnt_[2] = {nullptr, nullptr};
    // D4: Packed 1.6 KB T==1 host-layer handoff buffer ([0..39]=ids, [64..103]=w, [128..1663]=lat_in)
    uint8_t *      d0_moe_pack_   = nullptr;
    uint8_t *      h_moe_pack_    = nullptr;
    uint8_t *      d1_h_moe_pack_ = nullptr;

    // GPU 0 & GPU 1 mapped device pointers for zero-copy Host MoE (ZERO H2D/D2H hipMemcpyAsync!)
    uint16_t *     d0_h_moe_lat_in_  = nullptr;
    int32_t *      d0_h_moe_ids_     = nullptr;
    float *        d0_h_moe_w_       = nullptr;
    uint16_t *     d0_h_moe_lat_out_ = nullptr;
    uint16_t *     d1_h_moe_lat_in_  = nullptr;
    int32_t *      d1_h_moe_ids_     = nullptr;
    float *        d1_h_moe_w_       = nullptr;
    uint16_t *     d1_h_moe_lat_out_ = nullptr;

    // Dual-GPU HIP Graphs for VRAM-resident decode prefix (pos < 2048 and pos >= 2048; captured once!)
    struct GraphStepParams {
        int32_t  pos0;
        uint32_t ar_seq_base;
    };
    GraphStepParams * h_step_params_         = nullptr;
    GraphStepParams * d_step_params_[2]      = {nullptr, nullptr};
    hipGraphExec_t    vram_graph_exec_[2]    = {nullptr, nullptr};
    hipGraphExec_t    vram_graph_hi_exec_[2] = {nullptr, nullptr};
    bool              use_hip_graphs_        = true;
    bool              vram_graph_ready_      = false;
    bool              vram_graph_hi_ready_   = false;
    int               vram_prefix_end_       = 0;
    uint32_t          vram_prefix_ar_cnt_    = 0;
    uint32_t          vram_prefix_hi_ar_cnt_ = 0;

    // Lightweight events (hipEventDisableTiming) to eliminate host-device sync stalls
    hipEvent_t     ev_prol_ = nullptr; // GPU 0: MoE prologue + D2H ready
    hipEvent_t     ev_aux_  = nullptr; // GPU 1: aux_stream H2 MoE ready
    int            hybrid_cpu_k_ = 4;  // Arena 1 decode: experts [0..k) on CPU, [k..10) on GPU 1 H2
    bool           profile_ = false;
    struct ProfAccum {
        int    steps          = 0;
        double emb_ms         = 0.0;
        double vram_blk_ms    = 0.0;
        double a1_first_prol  = 0.0;
        double a1_enq_ms      = 0.0;
        double a1_prol_ms     = 0.0;
        double a1_cpu_ms      = 0.0;
        double a1_tail_ms     = 0.0;
        double a2_enq_ms      = 0.0;
        double a2_prol_ms     = 0.0;
        double a2_cpu_ms      = 0.0;
        double a2_tail_ms     = 0.0;
        double lm_head_ms     = 0.0;
        // Prefill (T >= 16) breakdown
        int    pp_chunks      = 0;
        int    pp_tokens      = 0;
        double pp_vram_ms     = 0.0;
        double pp_a1_ms       = 0.0;
        double pp_a2_wait_ms  = 0.0;
        double pp_a2_cpu_ms   = 0.0;
    } prof_;

    bool                collect_routing_stats_ = false;
    RoutingOverlapStats routing_stats_;

    std::vector<std::pair<int, void *>> gpu_allocs_;
    std::vector<void *>                 host_allocs_;

    void * alloc_gpu(int dev, size_t nbytes);
    void * alloc_host(size_t nbytes, unsigned int flags);
};

} // namespace nemochonk
