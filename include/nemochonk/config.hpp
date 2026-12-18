#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace nemochonk {

// NemoChonk-Nano-95B-A7B-Preview architecture constants (from params.json & spec_notes.md)
struct ModelConfig {
    static constexpr int DIM                   = 3072;
    static constexpr int VOCAB_SIZE            = 262144;
    static constexpr int N_SUBLAYERS           = 72;
    static constexpr int N_BLOCKS              = 40;   // 32 GDP + 8 DSA
    static constexpr int N_GDP_LAYERS          = 32;
    static constexpr int N_DSA_LAYERS          = 8;
    static constexpr int N_DENSE_FFN_LAYERS    = 4;
    static constexpr int N_MOE_LAYERS          = 28;
    static constexpr int NUM_RESIDUAL_STREAMS  = 3;
    static constexpr float WIDE_MAX_FORGET     = 0.1f;
    static constexpr float NORM_EPS            = 1e-5f;
    static constexpr float CLAMP_RELU2_SCALE   = 16.0f;

    // Dense FFN
    static constexpr int DENSE_HIDDEN_DIM      = 12288;

    // GDP Linear Attention (3-Householder Gated DeltaProduct)
    static constexpr int GDP_N_QK_HEADS        = 24;
    static constexpr int GDP_N_V_HEADS         = 24;
    static constexpr int GDP_QK_DIM            = 128;
    static constexpr int GDP_V_DIM             = 64;
    static constexpr int GDP_NUM_HOUSEHOLDER   = 3;
    static constexpr int GDP_CONV_KERNEL       = 4;
    static constexpr int GDP_Q_DIM             = GDP_N_QK_HEADS * GDP_QK_DIM;                      // 3072
    static constexpr int GDP_K_DIM             = GDP_N_QK_HEADS * GDP_NUM_HOUSEHOLDER * GDP_QK_DIM;// 9216
    static constexpr int GDP_V_DIM_TOTAL       = GDP_N_V_HEADS * GDP_NUM_HOUSEHOLDER * GDP_V_DIM;  // 4608
    static constexpr int GDP_O_DIM             = GDP_N_V_HEADS * GDP_V_DIM;                        // 1536

    // DSA Sparse MQA (NoPE)
    static constexpr int DSA_N_HEADS           = 16;
    static constexpr int DSA_N_KV_HEADS        = 1;
    static constexpr int DSA_HEAD_DIM          = 256;
    static constexpr int DSA_TOPK              = 2048;
    static constexpr int DSA_IDX_N_HEADS       = 4;
    static constexpr int DSA_IDX_HEAD_DIM      = 128;
    static constexpr float DSA_IDX_NORM_EPS    = 1e-6f;
    static constexpr float DSA_IDX_AMAX_FLOOR  = 1e-10f;
    static constexpr int DSA_FP8_KV_ROW_BYTES  = 528;  // 256 K + 256 V + 4 * f32 scales
    static constexpr int DSA_IDX_ROW_BYTES     = 132;  // 128 K + 1 * f32 scale

    // Shortcut Latent MoE
    static constexpr int MOE_NUM_EXPERTS       = 512;
    static constexpr int MOE_TOPK              = 10;
    static constexpr int MOE_LATENT_DIM        = 768;
    static constexpr int MOE_EXPERT_HIDDEN     = 4096;
    static constexpr int MOE_SHARED_HIDDEN     = 4096;
    static constexpr float MOE_ROUTED_SCALE    = 3.16f;

    // MTP
    static constexpr int MTP_N_LAYERS          = 1;
    static constexpr int MTP_DEPTH             = 3;

    // Default sampling (model card recommendation)
    static constexpr float DEFAULT_TEMP        = 1.0f;
    static constexpr float DEFAULT_TOP_P       = 1.0f;
    static constexpr float DEFAULT_MIN_P       = 0.005f;

    static constexpr const char * HYBRID_PATTERN =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
};

enum class MixerType : uint8_t { GDP, DSA };
enum class FfnType   : uint8_t { None, Dense, MoE };
enum class MoePlacement : uint8_t { None, VramTP, HostArena1Gtt, HostArena2Anon };

struct BlockSpec {
    int          block_idx       = 0;   // 0..39
    int          mixer_sublayer  = 0;   // checkpoint layers.<mixer_sublayer>.attention*
    int          ffn_sublayer    = -1;  // checkpoint layers.<ffn_sublayer>.* (-1 if None)
    MixerType    mixer           = MixerType::GDP;
    FfnType      ffn             = FfnType::None;
    int          gdp_idx         = -1;  // 0..31 if GDP
    int          dsa_idx         = -1;  // 0..7 if DSA
    int          moe_idx         = -1;  // 0..27 if MoE
    MoePlacement moe_placement   = MoePlacement::None;
};

// Bandwidth-proportional Asymmetric Tensor Parallel (BIA-TP) split plan
// GPU 0: RX 7800 XT (gfx1101, ~495 GB/s, PCIe Gen3 x4)
// GPU 1: RX 9060 XT (gfx1200, ~282 GB/s, PCIe Gen4 x16)
struct SplitPlan {
    int gdp_heads[2]      = {15, 9};          // 24 total
    int dsa_heads[2]      = {10, 6};          // 16 total
    int dense_hidden[2]   = {7680, 4608};     // 12288 total (multiples of 256)
    int shared_hidden[2]  = {2560, 1536};     // 4096 total
    int lm_head_vocab[2]  = {163840, 98304};  // 262144 total (62.5% : 37.5%)
    int mtp_moe_hidden[2] = {2560, 1536};     // 4096 total
    int vram_moe_hidden[2]= {1920, 2176};     // 4096 total (inverse-tilted 15:17 to balance VRAM)

    int vram_moe_layers   = 14;               // 14 MoE layers resident in dual-GPU VRAM (13 for >64K ctx)
    int arena1_moe_layers = 12;               // 12 MoE layers in hipHostMallocMapped (19.13 GiB < 23.48 GiB GTT)
    int arena2_moe_layers = 2;                // 2 MoE layers in MAP_ANONYMOUS|MAP_POPULATE (3.19 GiB, CPU H1)

    int  max_ctx          = 131072;
    int  gdp_ring_slots   = 4;
    bool enable_mtp       = false;
};

inline SplitPlan make_split_plan(int max_ctx, bool enable_mtp = false) {
    SplitPlan p;
    p.max_ctx           = max_ctx;
    p.enable_mtp        = enable_mtp;
    bool lm_fp8       = true;
    bool gdp_fp8      = true;
    bool moe_proj_fp8 = true;
    if (const char * e = std::getenv("NEMOCHONK_LM_HEAD_FP8"))  lm_fp8       = (std::atoi(e) != 0);
    if (const char * e = std::getenv("NEMOCHONK_GDP_FP8"))      gdp_fp8      = (std::atoi(e) != 0);
    if (const char * e = std::getenv("NEMOCHONK_MOE_PROJ_FP8")) moe_proj_fp8 = (std::atoi(e) != 0);
    // D7a+D7b+D7c frees ~1725/1084 MiB VRAM -> 15 VRAM MoE layers fit at 131k with {1952, 2144} (>250 MiB spare each)!
    int base_vram = 13;
    if (lm_fp8 && gdp_fp8 && moe_proj_fp8) {
        base_vram = 15;
        p.vram_moe_hidden[0] = 1952;
        p.vram_moe_hidden[1] = 2144;
    } else if (max_ctx <= 65536 || (lm_fp8 && gdp_fp8)) {
        base_vram = 14;
    }
    p.vram_moe_layers   = enable_mtp ? (base_vram - 1) : base_vram;
    int max_host        = ModelConfig::N_MOE_LAYERS - p.vram_moe_layers;
    int a1              = std::min(12, max_host);
    if (const char * env_a1 = std::getenv("NEMOCHONK_ARENA1_LAYERS")) {
        int v = std::atoi(env_a1);
        if (v >= 0 && v <= max_host) a1 = v;
    }
    p.arena1_moe_layers = a1;
    p.arena2_moe_layers = max_host - p.arena1_moe_layers;
    return p;
}

inline std::vector<BlockSpec> build_block_specs(const SplitPlan & plan) {
    std::vector<BlockSpec> blocks;
    const std::string pat = ModelConfig::HYBRID_PATTERN;
    int gdp_cnt = 0, dsa_cnt = 0, moe_cnt = 0;

    for (int i = 0; i < static_cast<int>(pat.size()); ++i) {
        char ch = pat[i];
        if (ch == 'M' || ch == '*') {
            BlockSpec b;
            b.block_idx      = static_cast<int>(blocks.size());
            b.mixer_sublayer = i;
            b.mixer          = (ch == 'M') ? MixerType::GDP : MixerType::DSA;
            if (b.mixer == MixerType::GDP) b.gdp_idx = gdp_cnt++;
            else                           b.dsa_idx = dsa_cnt++;
            blocks.push_back(b);
        } else if (ch == '-') {
            auto & b = blocks.back();
            b.ffn          = FfnType::Dense;
            b.ffn_sublayer = i;
        } else if (ch == 'E') {
            auto & b = blocks.back();
            b.ffn          = FfnType::MoE;
            b.ffn_sublayer = b.mixer_sublayer; // Checkpoint stores MoE under mixer's layers.N.*
            b.moe_idx      = moe_cnt++;
            if (b.moe_idx < plan.vram_moe_layers) {
                b.moe_placement = MoePlacement::VramTP;
            } else if (b.moe_idx < plan.vram_moe_layers + plan.arena1_moe_layers) {
                b.moe_placement = MoePlacement::HostArena1Gtt;
            } else {
                b.moe_placement = MoePlacement::HostArena2Anon;
            }
        }
    }
    return blocks;
}

inline void print_memory_budget(const SplitPlan & plan, size_t free_vram0, size_t free_vram1, size_t gtt_total) {
    // One MoE expert: w1 (4096*384 + 4096*24) + w2 (768*2048 + 768*128) = 1,671,168 + 1,671,168 = 3,342,336 B (3.1875 MiB)
    constexpr double expert_bytes = 3342336.0;
    constexpr double moe_layer_mib = (512.0 * expert_bytes) / (1024.0 * 1024.0); // 1632.0 MiB

    // Trunk (excluding tok_embeddings which lives in Host Arena 2)
    // BF16 trunk: 5.51 GiB + FP8 packed trunk: 1.19 GiB = 6.70 GiB total (~6860 MiB)
    const double trunk_total_mib = 6979.0;
    const double trunk0_mib      = trunk_total_mib * 0.625;
    const double trunk1_mib      = trunk_total_mib * 0.375;

    // KV + Indexer (mirrored on both GPUs): 8 * 528 B + 1 * 1024 B + 9 * 132 B = 6436 B/tok
    const double kv_mib = (static_cast<double>(plan.max_ctx) * 6436.0) / (1024.0 * 1024.0);
    // GDP state ring (4 slots): 32 layers * 4 slots * (heads * 64 * 128 * 4 + conv)
    const double gdp0_mib = (32.0 * plan.gdp_ring_slots * (plan.gdp_heads[0] * 64 * 128 * 4 + 45000)) / (1024.0 * 1024.0);
    const double gdp1_mib = (32.0 * plan.gdp_ring_slots * (plan.gdp_heads[1] * 64 * 128 * 4 + 27000)) / (1024.0 * 1024.0);

    // VRAM MoE layers (inverse-tilted 15:17)
    const double r0 = static_cast<double>(plan.vram_moe_hidden[0]) / ModelConfig::MOE_EXPERT_HIDDEN;
    const double r1 = static_cast<double>(plan.vram_moe_hidden[1]) / ModelConfig::MOE_EXPERT_HIDDEN;
    const double moe0_mib = plan.vram_moe_layers * moe_layer_mib * r0;
    const double moe1_mib = plan.vram_moe_layers * moe_layer_mib * r1;

    // MTP total ~1660 MiB (only when enable_mtp == true)
    const double mtp0_mib = plan.enable_mtp ? (1660.0 * r0) : 0.0;
    const double mtp1_mib = plan.enable_mtp ? (1660.0 * r1) : 0.0;

    const double ws0_mib = 307.0;
    const double ws1_mib = 358.0;

    const double use0_mib = trunk0_mib + kv_mib + gdp0_mib + mtp0_mib + moe0_mib + ws0_mib;
    const double use1_mib = trunk1_mib + kv_mib + gdp1_mib + mtp1_mib + moe1_mib + ws1_mib;
    const double avail0_mib = free_vram0 / (1024.0 * 1024.0);
    const double avail1_mib = free_vram1 / (1024.0 * 1024.0);

    const double arena1_gib = (plan.arena1_moe_layers * moe_layer_mib) / 1024.0 + 0.35;
    const double arena2_gib = (plan.arena2_moe_layers * moe_layer_mib) / 1024.0 + 1.50;
    const double gtt_gib    = gtt_total / (1024.0 * 1024.0 * 1024.0);

    std::printf("\n=== Memory Budget Simulation (--ctx %d) ===\n", plan.max_ctx);
    std::printf("  GPU 0 (RX 7800 XT): est %.0f MiB / %.0f MiB free -> spare %.0f MiB\n",
                use0_mib, avail0_mib, avail0_mib - use0_mib);
    std::printf("    trunk=%.0f, kv+gdp=%.0f, mtp=%.0f, vram_moe(%d x %.3f)=%.0f, ws=%.0f\n",
                trunk0_mib, kv_mib + gdp0_mib, mtp0_mib, plan.vram_moe_layers, r0, moe0_mib, ws0_mib);
    std::printf("  GPU 1 (RX 9060 XT): est %.0f MiB / %.0f MiB free -> spare %.0f MiB\n",
                use1_mib, avail1_mib, avail1_mib - use1_mib);
    std::printf("    trunk=%.0f, kv+gdp=%.0f, mtp=%.0f, vram_moe(%d x %.3f)=%.0f, ws=%.0f\n",
                trunk1_mib, kv_mib + gdp1_mib, mtp1_mib, plan.vram_moe_layers, r1, moe1_mib, ws1_mib);
    std::printf("  Host Arena 1 (GTT Mapped, %d MoE layers + comm): %.2f GiB / %.2f GiB GTT -> spare %.2f GiB\n",
                plan.arena1_moe_layers, arena1_gib, gtt_gib, gtt_gib - arena1_gib);
    std::printf("  Host Arena 2 (Anon RAM, %d MoE layers + tok_emb): %.2f GiB\n",
                plan.arena2_moe_layers, arena2_gib);
}

} // namespace nemochonk
