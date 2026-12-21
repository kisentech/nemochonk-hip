#include <chrono>

#include "nemochonk/engine.hpp"

#include "nemochonk/hip_utils.hpp"
#include "nemochonk/wtile_mxfp4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <immintrin.h>

namespace nemochonk {

void RoutingOverlapStats::record(int moe_idx, const int32_t * ids_10) {
    if (moe_idx < 0 || moe_idx >= ModelConfig::N_MOE_LAYERS) return;
    int slot = hist_len[moe_idx] % 4;
    std::memcpy(hist[moe_idx][slot], ids_10, ModelConfig::MOE_TOPK * sizeof(int32_t));
    ++hist_len[moe_idx];
    if (hist_len[moe_idx] >= 4) {
        int32_t buf[4 * ModelConfig::MOE_TOPK];
        std::memcpy(buf, hist[moe_idx], sizeof(buf));
        std::sort(buf, buf + 4 * ModelConfig::MOE_TOPK);
        int uniq = static_cast<int>(std::unique(buf, buf + 4 * ModelConfig::MOE_TOPK) - buf);
        ++windows_4tok;
        sum_unique_4tok += static_cast<uint64_t>(uniq);
    }
}

Engine::~Engine() {
    shutdown();
}

void * Engine::alloc_gpu(int dev, size_t nbytes) {
    HIP_CHECK(hipSetDevice(dev));
    void * p = nullptr;
    HIP_CHECK(hipMalloc(&p, nbytes));
    gpu_allocs_.emplace_back(dev, p);
    return p;
}

void * Engine::alloc_host(size_t nbytes, unsigned int flags) {
    void * p = nullptr;
    HIP_CHECK(hipHostMalloc(&p, nbytes, flags));
    host_allocs_.push_back(p);
    return p;
}

void Engine::shutdown() {
    if (profile_ && prof_.steps > 0) {
        const double inv = 1.0 / prof_.steps;
        const double tot = (prof_.emb_ms + prof_.vram_blk_ms +
                            prof_.a1_enq_ms + prof_.a1_prol_ms + prof_.a1_cpu_ms + prof_.a1_tail_ms +
                            prof_.a2_enq_ms + prof_.a2_prol_ms + prof_.a2_cpu_ms + prof_.a2_tail_ms +
                            prof_.lm_head_ms) * inv;
        std::printf("\n=== Decode Profile (avg over %d steps, total=%.2f ms/tok, hybrid_cpu_k=%d) ===\n",
                    prof_.steps, tot, hybrid_cpu_k_);
        std::printf("  emb+init   : %5.2f ms\n", prof_.emb_ms * inv);
        std::printf("  vram_blks  : %5.2f ms (launch only; GPU exec is in first_a1_prol)\n", prof_.vram_blk_ms * inv);
        std::printf("  first_a1_pr: %5.2f ms (GPU exec of VRAM prefix)\n", prof_.a1_first_prol * inv);
        const int n_a1 = weights_ ? weights_->plan().arena1_moe_layers : 12;
        const int n_a2 = weights_ ? weights_->plan().arena2_moe_layers : 2;
        std::printf("  arena1 (%2d): enq=%4.2f + wait_prol(rest)=%5.2f + cpu_moe=%5.2f + tail=%4.2f = %5.2f ms\n",
                    n_a1, prof_.a1_enq_ms * inv, (prof_.a1_prol_ms - prof_.a1_first_prol) * inv, prof_.a1_cpu_ms * inv, prof_.a1_tail_ms * inv,
                    (prof_.a1_enq_ms + prof_.a1_prol_ms - prof_.a1_first_prol + prof_.a1_cpu_ms + prof_.a1_tail_ms) * inv);
        std::printf("  arena2 (%2d): enq=%4.2f + wait_prol=%5.2f + cpu_moe=%5.2f + tail=%4.2f = %5.2f ms\n",
                    n_a2, prof_.a2_enq_ms * inv, prof_.a2_prol_ms * inv, prof_.a2_cpu_ms * inv, prof_.a2_tail_ms * inv,
                    (prof_.a2_enq_ms + prof_.a2_prol_ms + prof_.a2_cpu_ms + prof_.a2_tail_ms) * inv);
        std::printf("  lm_head+syn: %5.2f ms\n", prof_.lm_head_ms * inv);
    }
    if (profile_ && prof_.pp_chunks > 0) {
        const double inv = 1.0 / prof_.pp_chunks;
        std::printf("\n=== Prefill Profile (avg over %d chunks, %d tokens total) ===\n",
                    prof_.pp_chunks, prof_.pp_tokens);
        std::printf("  vram_blks (enq) : %7.2f ms/chunk\n", prof_.pp_vram_ms * inv);
        std::printf("  arena1 (GPU1 H2): %7.2f ms/chunk (includes VRAM sync on 1st layer)\n", prof_.pp_a1_ms * inv);
        std::printf("  arena2 (CPU H1) : %7.2f ms/chunk (wait_prol=%.2f + cpu_moe=%.2f)\n",
                    (prof_.pp_a2_wait_ms + prof_.pp_a2_cpu_ms) * inv,
                    prof_.pp_a2_wait_ms * inv, prof_.pp_a2_cpu_ms * inv);
    }
    cpu_moe_.reset();
    if (ev_prol_) { HIP_CHECK(hipSetDevice(0)); HIP_CHECK(hipEventDestroy(ev_prol_)); ev_prol_ = nullptr; }
    if (ev_aux_)  { HIP_CHECK(hipSetDevice(1)); HIP_CHECK(hipEventDestroy(ev_aux_));  ev_aux_  = nullptr; }
    for (int d = 0; d < 2; ++d) {
        if (vram_graph_exec_[d]) {
            HIP_CHECK(hipSetDevice(d));
            HIP_CHECK(hipGraphExecDestroy(vram_graph_exec_[d]));
            vram_graph_exec_[d] = nullptr;
        }
        if (vram_graph_hi_exec_[d]) {
            HIP_CHECK(hipSetDevice(d));
            HIP_CHECK(hipGraphExecDestroy(vram_graph_hi_exec_[d]));
            vram_graph_hi_exec_[d] = nullptr;
        }
        d_step_params_[d] = nullptr;
        h_argmax_[d]      = nullptr;
        h_cand_buf_[d]    = nullptr;
        h_cand_cnt_[d]    = nullptr;
    }
    h_step_params_         = nullptr;
    vram_graph_ready_      = false;
    vram_graph_hi_ready_   = false;
    vram_prefix_end_       = 0;
    vram_prefix_ar_cnt_    = 0;
    vram_prefix_hi_ar_cnt_ = 0;
    d0_moe_pack_           = nullptr;
    h_moe_pack_            = nullptr;
    d1_h_moe_pack_         = nullptr;
    d0_h_moe_lat_in_ = nullptr; d0_h_moe_ids_ = nullptr; d0_h_moe_w_ = nullptr; d0_h_moe_lat_out_ = nullptr;
    d1_h_moe_lat_in_ = nullptr; d1_h_moe_ids_ = nullptr; d1_h_moe_w_ = nullptr; d1_h_moe_lat_out_ = nullptr;
    for (int d = 0; d < 2; ++d) {
        if (rt_[d].stream)     { HIP_CHECK(hipSetDevice(d)); HIP_CHECK(hipStreamDestroy(rt_[d].stream));     rt_[d].stream = nullptr; }
        if (rt_[d].aux_stream) { HIP_CHECK(hipSetDevice(d)); HIP_CHECK(hipStreamDestroy(rt_[d].aux_stream)); rt_[d].aux_stream = nullptr; }
        rt_[d].gdp_S.clear();
        rt_[d].gdp_conv.clear();
        rt_[d].gdp_S_snap.clear();
        rt_[d].gdp_conv_snap.clear();
        rt_[d].dsa_kv.clear();
        rt_[d].dsa_idx_k.clear();
        rt_[d].mtp_kv_bf16 = nullptr;
        rt_[d].mtp_idx_k   = nullptr;
    }
    for (auto & p : gpu_allocs_) {
        HIP_CHECK(hipSetDevice(p.first));
        HIP_CHECK(hipFree(p.second));
    }
    gpu_allocs_.clear();
    for (void * p : host_allocs_) {
        (void)hipHostFree(p);
    }
    host_allocs_.clear();
    weights_ = nullptr;
}

bool Engine::init(const ModelWeights * weights, int max_ctx, int max_batch, int cpu_threads, std::string & err) {
    (void)err;
    shutdown();
    weights_   = weights;
    dual_gpu_  = weights->is_dual_gpu();
    max_ctx_   = max_ctx;
    max_batch_ = max_batch;
    cur_pos_   = 0;
    ar_seq_    = 0;

    cpu_moe_ = std::make_unique<CpuMoePool>(cpu_threads);

    const int n_devs = dual_gpu_ ? 2 : 1;
    const size_t B = static_cast<size_t>(max_batch_);
    const auto & plan = weights_->plan();

    // Coherent mapped host buffers for dual-GPU AllReduce (4-slot ring)
    if (dual_gpu_) {
        HIP_CHECK(hipSetDevice(0));
        for (int d = 0; d < 2; ++d) {
            for (int s = 0; s < kArRingSlots; ++s) {
                ar_buf_[d][s] = static_cast<uint16_t *>(alloc_host(B * ModelConfig::DIM * sizeof(uint16_t),
                                                                   hipHostMallocMapped | hipHostMallocCoherent));
            }
            ar_flag_[d] = static_cast<uint32_t *>(alloc_host(sizeof(uint32_t),
                                                             hipHostMallocMapped | hipHostMallocCoherent));
            *ar_flag_[d] = 0;
        }
    }
    for (int d = 0; d < n_devs; ++d) {
        h_argmax_[d]   = static_cast<ArgmaxResult *>(alloc_host(sizeof(ArgmaxResult) * 4, hipHostMallocDefault));
        h_cand_buf_[d] = static_cast<ArgmaxResult *>(alloc_host(sizeof(ArgmaxResult) * kMaxSampleCands, hipHostMallocDefault));
        h_cand_cnt_[d] = static_cast<int32_t *>(alloc_host(sizeof(int32_t), hipHostMallocDefault));
    }

    h_emb_stage_   = static_cast<uint16_t *>(alloc_host(B * ModelConfig::DIM * 2, hipHostMallocMapped));
    h_moe_lat_in_  = static_cast<uint16_t *>(alloc_host(B * ModelConfig::MOE_LATENT_DIM * 2, hipHostMallocMapped | hipHostMallocCoherent));
    h_moe_lat_out_ = static_cast<uint16_t *>(alloc_host(B * ModelConfig::MOE_LATENT_DIM * 2, hipHostMallocMapped | hipHostMallocCoherent));
    h_moe_ids_     = static_cast<int32_t *>(alloc_host(B * ModelConfig::MOE_TOPK * 4, hipHostMallocMapped | hipHostMallocCoherent));
    h_moe_w_       = static_cast<float *>(alloc_host(B * ModelConfig::MOE_TOPK * 4, hipHostMallocMapped | hipHostMallocCoherent));
    h_moe_pack_    = static_cast<uint8_t *>(alloc_host(kMoePackBytes, hipHostMallocMapped | hipHostMallocCoherent));
    d0_moe_pack_   = static_cast<uint8_t *>(alloc_gpu(0, kMoePackBytes));

    if (const char * env_k = std::getenv("NEMOCHONK_HYBRID_CPU_K")) {
        int k = std::atoi(env_k);
        if (k >= 0 && k <= ModelConfig::MOE_TOPK) hybrid_cpu_k_ = k;
    }
    if (const char * env_p = std::getenv("NEMOCHONK_PROFILE")) {
        profile_ = (std::atoi(env_p) != 0);
    }
    if (const char * env_g = std::getenv("NEMOCHONK_HIP_GRAPHS")) {
        use_hip_graphs_ = (std::atoi(env_g) != 0);
    }
    prof_ = ProfAccum{};

    vram_prefix_end_ = 0;
    if (dual_gpu_) {
        for (int b = 0; b < static_cast<int>(weights_->blocks().size()); ++b) {
            const auto & spec = weights_->blocks()[b].spec;
            if (spec.ffn == FfnType::MoE && spec.moe_placement != MoePlacement::VramTP) break;
            vram_prefix_end_ = b + 1;
        }
        h_step_params_ = static_cast<GraphStepParams *>(alloc_host(sizeof(GraphStepParams), hipHostMallocDefault));
        h_step_params_->pos0 = 0;
        h_step_params_->ar_seq_base = 0;
        for (int d = 0; d < 2; ++d) {
            // Store step params in LOCAL GPU VRAM (updated by 8-byte H2D copy before hipGraphLaunch)
            // so all 40 kernels inside the graph read pos0/ar_seq_base from L2/VRAM instead of PCIe!
            d_step_params_[d] = static_cast<GraphStepParams *>(alloc_gpu(d, sizeof(GraphStepParams)));
        }
    }

    HIP_CHECK(hipSetDevice(0));
    HIP_CHECK(hipEventCreateWithFlags(&ev_prol_, hipEventDisableTiming));
    {
        void * p_lat = nullptr, * p_ids = nullptr, * p_w = nullptr, * p_out = nullptr;
        HIP_CHECK(hipHostGetDevicePointer(&p_lat, h_moe_lat_in_,  0));
        HIP_CHECK(hipHostGetDevicePointer(&p_ids, h_moe_ids_,     0));
        HIP_CHECK(hipHostGetDevicePointer(&p_w,   h_moe_w_,       0));
        HIP_CHECK(hipHostGetDevicePointer(&p_out, h_moe_lat_out_, 0));
        d0_h_moe_lat_in_  = static_cast<uint16_t *>(p_lat);
        d0_h_moe_ids_     = static_cast<int32_t *>(p_ids);
        d0_h_moe_w_       = static_cast<float *>(p_w);
        d0_h_moe_lat_out_ = static_cast<uint16_t *>(p_out);
    }
    if (dual_gpu_) {
        HIP_CHECK(hipSetDevice(1));
        HIP_CHECK(hipEventCreateWithFlags(&ev_aux_, hipEventDisableTiming));
        void * p_lat = nullptr, * p_ids = nullptr, * p_w = nullptr, * p_out = nullptr, * p_pack = nullptr;
        HIP_CHECK(hipHostGetDevicePointer(&p_lat,  h_moe_lat_in_,  0));
        HIP_CHECK(hipHostGetDevicePointer(&p_ids,  h_moe_ids_,     0));
        HIP_CHECK(hipHostGetDevicePointer(&p_w,    h_moe_w_,       0));
        HIP_CHECK(hipHostGetDevicePointer(&p_out,  h_moe_lat_out_, 0));
        HIP_CHECK(hipHostGetDevicePointer(&p_pack, h_moe_pack_,    0));
        d1_h_moe_lat_in_  = static_cast<uint16_t *>(p_lat);
        d1_h_moe_ids_     = static_cast<int32_t *>(p_ids);
        d1_h_moe_w_       = static_cast<float *>(p_w);
        d1_h_moe_lat_out_ = static_cast<uint16_t *>(p_out);
        d1_h_moe_pack_    = static_cast<uint8_t *>(p_pack);
    }

    for (int d = 0; d < n_devs; ++d) {
        HIP_CHECK(hipSetDevice(d));
        auto & rt = rt_[d];
        rt.dev_id = d;
        HIP_CHECK(hipStreamCreateWithFlags(&rt.stream, hipStreamNonBlocking));
        if (d == 1) {
            HIP_CHECK(hipStreamCreateWithFlags(&rt.aux_stream, hipStreamNonBlocking));
        }

        const int gdp_h   = dual_gpu_ ? plan.gdp_heads[d]     : ModelConfig::GDP_N_QK_HEADS;
        const int dsa_qh  = dual_gpu_ ? plan.dsa_heads[d]     : ModelConfig::DSA_N_HEADS;
        const int max_ffn = dual_gpu_ ? std::max(plan.dense_hidden[d], plan.shared_hidden[d]) : ModelConfig::DENSE_HIDDEN_DIM;
        const int max_I   = (d == 1)  ? ModelConfig::MOE_EXPERT_HIDDEN // GPU 1 may also run H2 full 4096 experts
                                      : (dual_gpu_ ? plan.vram_moe_hidden[0] : ModelConfig::MOE_EXPERT_HIDDEN);

        rt.gdp_S.assign(ModelConfig::N_GDP_LAYERS, nullptr);
        rt.gdp_conv.assign(ModelConfig::N_GDP_LAYERS, nullptr);
        rt.gdp_S_snap.assign(ModelConfig::N_GDP_LAYERS, nullptr);
        rt.gdp_conv_snap.assign(ModelConfig::N_GDP_LAYERS, nullptr);
        rt.dsa_kv.assign(ModelConfig::N_DSA_LAYERS, nullptr);
        rt.dsa_idx_k.assign(ModelConfig::N_DSA_LAYERS, nullptr);

        for (const auto & blk : weights_->blocks()) {
            if (!blk.loaded) continue;
            if (blk.spec.mixer == MixerType::GDP) {
                int g = blk.spec.gdp_idx;
                rt.gdp_S[g]    = static_cast<float *>(alloc_gpu(d, static_cast<size_t>(gdp_h) * 64 * 128 * 4));
                rt.gdp_conv[g] = static_cast<uint16_t *>(alloc_gpu(d, static_cast<size_t>(gdp_h) * 704 * 3 * 2));
                if (weights_->has_mtp()) {
                    rt.gdp_S_snap[g]    = static_cast<float *>(alloc_gpu(d, 4ull * gdp_h * 64 * 128 * 4));
                    rt.gdp_conv_snap[g] = static_cast<uint16_t *>(alloc_gpu(d, 4ull * gdp_h * 704 * 3 * 2));
                }
            } else {
                int s = blk.spec.dsa_idx;
                rt.dsa_kv[s]    = static_cast<uint8_t *>(alloc_gpu(d, static_cast<size_t>(max_ctx_) * ModelConfig::DSA_FP8_KV_ROW_BYTES));
                rt.dsa_idx_k[s] = static_cast<uint8_t *>(alloc_gpu(d, static_cast<size_t>(max_ctx_) * ModelConfig::DSA_IDX_ROW_BYTES));
            }
        }
        if (weights_->has_mtp()) {
            rt.mtp_kv_bf16 = static_cast<uint16_t *>(alloc_gpu(d, static_cast<size_t>(max_ctx_) * 512 * 2));
            rt.mtp_idx_k   = static_cast<uint8_t *>(alloc_gpu(d, static_cast<size_t>(max_ctx_) * ModelConfig::DSA_IDX_ROW_BYTES));
            rt.mtp_eh      = static_cast<uint16_t *>(alloc_gpu(d, B * 2 * ModelConfig::DIM * 2));
            rt.mtp_res     = static_cast<uint16_t *>(alloc_gpu(d, B * ModelConfig::DIM * 2));
            rt.mtp_h_out   = static_cast<uint16_t *>(alloc_gpu(d, B * ModelConfig::DIM * 2));
            rt.main_h_cur  = static_cast<uint16_t *>(alloc_gpu(d, 4ull * ModelConfig::DIM * 2));
        }

        rt.emb        = static_cast<uint16_t *>(alloc_gpu(d, B * ModelConfig::DIM * 2));
        rt.streams    = static_cast<uint16_t *>(alloc_gpu(d, B * 3 * ModelConfig::DIM * 2));
        rt.norm       = static_cast<uint16_t *>(alloc_gpu(d, B * ModelConfig::DIM * 2));
        rt.sc_norm    = static_cast<uint16_t *>(alloc_gpu(d, B * ModelConfig::DIM * 2));
        rt.partial    = static_cast<uint16_t *>(alloc_gpu(d, B * ModelConfig::DIM * 2));
        rt.routed_out = static_cast<uint16_t *>(alloc_gpu(d, B * ModelConfig::DIM * 2));
        rt.ffn_h      = static_cast<uint16_t *>(alloc_gpu(d, B * max_ffn * 2));

        rt.gdp_qkv_gdb = static_cast<uint16_t *>(alloc_gpu(d, B * gdp_h * 772 * 2));
        rt.gdp_qkv_c   = static_cast<uint16_t *>(alloc_gpu(d, B * gdp_h * 704 * 2));
        rt.gdp_onorm   = static_cast<uint16_t *>(alloc_gpu(d, B * gdp_h * 64 * 2));

        rt.dsa_q      = static_cast<uint16_t *>(alloc_gpu(d, B * dsa_qh * 256 * 2));
        rt.dsa_k      = static_cast<uint16_t *>(alloc_gpu(d, B * 256 * 2));
        rt.dsa_v      = static_cast<uint16_t *>(alloc_gpu(d, B * 256 * 2));
        rt.dsa_o      = static_cast<uint16_t *>(alloc_gpu(d, B * dsa_qh * 256 * 2));
        rt.idx_qin    = static_cast<uint16_t *>(alloc_gpu(d, B * ModelConfig::DIM * 2));
        rt.idx_q      = static_cast<uint16_t *>(alloc_gpu(d, B * 512 * 2));
        rt.idx_k      = static_cast<uint16_t *>(alloc_gpu(d, B * 128 * 2));
        rt.idx_w      = static_cast<uint16_t *>(alloc_gpu(d, B * 4 * 2));
        const size_t idx_slab = std::min<size_t>(B, kIdxScoreSlab);
        rt.idx_scores    = static_cast<float *>(alloc_gpu(d, idx_slab * static_cast<size_t>(max_ctx_) * 4));
        rt.idx_topk      = static_cast<int32_t *>(alloc_gpu(d, B * ModelConfig::DSA_TOPK * 4));
        rt.dsa_split_buf = static_cast<float *>(alloc_gpu(d, static_cast<size_t>(dsa_qh) * 16 * 258 * 4));

        rt.moe_logits  = static_cast<float *>(alloc_gpu(d, B * ModelConfig::MOE_NUM_EXPERTS * 4));
        rt.moe_ids     = static_cast<int32_t *>(alloc_gpu(d, B * ModelConfig::MOE_TOPK * 4));
        rt.moe_w       = static_cast<float *>(alloc_gpu(d, B * ModelConfig::MOE_TOPK * 4));
        rt.moe_lat_in  = static_cast<uint16_t *>(alloc_gpu(d, B * ModelConfig::MOE_LATENT_DIM * 2));
        rt.moe_lat_p   = static_cast<uint16_t *>(alloc_gpu(d, B * ModelConfig::MOE_LATENT_DIM * 2));
        rt.moe_lat_out = static_cast<uint16_t *>(alloc_gpu(d, B * ModelConfig::MOE_LATENT_DIM * 2));
        rt.moe_lat_nrm = static_cast<uint16_t *>(alloc_gpu(d, B * ModelConfig::MOE_LATENT_DIM * 2));
        rt.moe_h       = static_cast<uint16_t *>(alloc_gpu(d, B * ModelConfig::MOE_TOPK * max_I * 2));
        rt.moe_grp_off = static_cast<int32_t *>(alloc_gpu(d, (ModelConfig::MOE_NUM_EXPERTS + 1) * 4));
        rt.moe_grp_tks = static_cast<int32_t *>(alloc_gpu(d, B * ModelConfig::MOE_TOPK * 4));
        rt.moe_grp_y   = static_cast<float *>(alloc_gpu(d, B * ModelConfig::MOE_TOPK * ModelConfig::MOE_LATENT_DIM * 4));

        int lm_rows = weights_->lm_head_rows(d);
        if (lm_rows > 0) {
            const size_t lm_mult = weights_->has_mtp() ? 4ull : 1ull;
            rt.logits   = static_cast<float *>(alloc_gpu(d, lm_mult * static_cast<size_t>(lm_rows) * 4));
            rt.argmax   = static_cast<ArgmaxResult *>(alloc_gpu(d, sizeof(ArgmaxResult) * 4));
            rt.cand_buf = static_cast<ArgmaxResult *>(alloc_gpu(d, sizeof(ArgmaxResult) * kMaxSampleCands));
            rt.cand_cnt = static_cast<int32_t *>(alloc_gpu(d, sizeof(int32_t)));
        }
    }

    reset_state();
    return true;
}

void Engine::reset_state() {
    const int n_devs = dual_gpu_ ? 2 : 1;
    const auto & plan = weights_->plan();
    for (int d = 0; d < n_devs; ++d) {
        HIP_CHECK(hipSetDevice(d));
        auto & rt = rt_[d];
        const int gdp_h = dual_gpu_ ? plan.gdp_heads[d] : ModelConfig::GDP_N_QK_HEADS;
        for (int g = 0; g < ModelConfig::N_GDP_LAYERS; ++g) {
            if (!rt.gdp_S[g]) continue;
            HIP_CHECK(hipMemsetAsync(rt.gdp_S[g],    0, static_cast<size_t>(gdp_h) * 64 * 128 * 4, rt.stream));
            HIP_CHECK(hipMemsetAsync(rt.gdp_conv[g], 0, static_cast<size_t>(gdp_h) * 704 * 3 * 2, rt.stream));
        }
        HIP_CHECK(hipStreamSynchronize(rt.stream));
    }
    cur_pos_ = 0;
    mtp_pos_ = 0;
    capture_gdp_snaps_ = false;
}

bool Engine::save_state(const std::vector<int32_t> & tokens, EngineStateSnapshot & out) {
    if (!weights_ || cur_pos_ <= 0 || static_cast<int>(tokens.size()) != cur_pos_) return false;
    const int n_devs = dual_gpu_ ? 2 : 1;
    const auto & plan = weights_->plan();

    out.cur_pos = cur_pos_;
    out.mtp_pos = mtp_pos_;
    out.tokens  = tokens;

    // 1. Copy GDP recurrent state from each GPU
    for (int d = 0; d < n_devs; ++d) {
        HIP_CHECK(hipSetDevice(d));
        auto & rt = rt_[d];
        const int gdp_h = dual_gpu_ ? plan.gdp_heads[d] : ModelConfig::GDP_N_QK_HEADS;
        const size_t s_bytes = static_cast<size_t>(gdp_h) * 64 * 128 * 4;
        const size_t c_bytes = static_cast<size_t>(gdp_h) * 704 * 3 * 2;
        out.gdp_state[d].resize(static_cast<size_t>(ModelConfig::N_GDP_LAYERS) * (s_bytes + c_bytes));
        uint8_t * dst = out.gdp_state[d].data();
        for (int g = 0; g < ModelConfig::N_GDP_LAYERS; ++g) {
            if (!rt.gdp_S[g]) continue;
            HIP_CHECK(hipMemcpyAsync(dst, rt.gdp_S[g], s_bytes, hipMemcpyDeviceToHost, rt.stream));
            dst += s_bytes;
            HIP_CHECK(hipMemcpyAsync(dst, rt.gdp_conv[g], c_bytes, hipMemcpyDeviceToHost, rt.stream));
            dst += c_bytes;
        }
    }

    // 2. Copy mirrored DSA KV + Indexer K once from GPU 1 (PCIe Gen4 x16, ~27 GB/s!)
    const int kv_dev = dual_gpu_ ? 1 : 0;
    HIP_CHECK(hipSetDevice(kv_dev));
    auto & rt_kv = rt_[kv_dev];
    const size_t kv_layer_bytes  = static_cast<size_t>(cur_pos_) * ModelConfig::DSA_FP8_KV_ROW_BYTES;
    const size_t idx_layer_bytes = static_cast<size_t>(cur_pos_) * ModelConfig::DSA_IDX_ROW_BYTES;
    out.dsa_kv_all.resize(static_cast<size_t>(ModelConfig::N_DSA_LAYERS) * kv_layer_bytes);
    out.dsa_idx_k_all.resize(static_cast<size_t>(ModelConfig::N_DSA_LAYERS) * idx_layer_bytes);
    for (int s = 0; s < ModelConfig::N_DSA_LAYERS; ++s) {
        if (!rt_kv.dsa_kv[s]) continue;
        HIP_CHECK(hipMemcpyAsync(out.dsa_kv_all.data() + static_cast<size_t>(s) * kv_layer_bytes,
                                 rt_kv.dsa_kv[s], kv_layer_bytes, hipMemcpyDeviceToHost, rt_kv.stream));
        HIP_CHECK(hipMemcpyAsync(out.dsa_idx_k_all.data() + static_cast<size_t>(s) * idx_layer_bytes,
                                 rt_kv.dsa_idx_k[s], idx_layer_bytes, hipMemcpyDeviceToHost, rt_kv.stream));
    }

    for (int d = 0; d < n_devs; ++d) {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipStreamSynchronize(rt_[d].stream));
    }
    return true;
}

bool Engine::restore_state(const EngineStateSnapshot & snap) {
    if (!weights_ || snap.cur_pos <= 0 || snap.cur_pos > max_ctx_) return false;
    const int n_devs = dual_gpu_ ? 2 : 1;
    const auto & plan = weights_->plan();
    const size_t kv_layer_bytes  = static_cast<size_t>(snap.cur_pos) * ModelConfig::DSA_FP8_KV_ROW_BYTES;
    const size_t idx_layer_bytes = static_cast<size_t>(snap.cur_pos) * ModelConfig::DSA_IDX_ROW_BYTES;

    for (int d = 0; d < n_devs; ++d) {
        HIP_CHECK(hipSetDevice(d));
        auto & rt = rt_[d];
        const int gdp_h = dual_gpu_ ? plan.gdp_heads[d] : ModelConfig::GDP_N_QK_HEADS;
        const size_t s_bytes = static_cast<size_t>(gdp_h) * 64 * 128 * 4;
        const size_t c_bytes = static_cast<size_t>(gdp_h) * 704 * 3 * 2;
        const uint8_t * src = snap.gdp_state[d].data();
        for (int g = 0; g < ModelConfig::N_GDP_LAYERS; ++g) {
            if (!rt.gdp_S[g]) continue;
            HIP_CHECK(hipMemcpyAsync(rt.gdp_S[g], src, s_bytes, hipMemcpyHostToDevice, rt.stream));
            src += s_bytes;
            HIP_CHECK(hipMemcpyAsync(rt.gdp_conv[g], src, c_bytes, hipMemcpyHostToDevice, rt.stream));
            src += c_bytes;
        }
        for (int s = 0; s < ModelConfig::N_DSA_LAYERS; ++s) {
            if (!rt.dsa_kv[s]) continue;
            HIP_CHECK(hipMemcpyAsync(rt.dsa_kv[s],
                                     snap.dsa_kv_all.data() + static_cast<size_t>(s) * kv_layer_bytes,
                                     kv_layer_bytes, hipMemcpyHostToDevice, rt.stream));
            HIP_CHECK(hipMemcpyAsync(rt.dsa_idx_k[s],
                                     snap.dsa_idx_k_all.data() + static_cast<size_t>(s) * idx_layer_bytes,
                                     idx_layer_bytes, hipMemcpyHostToDevice, rt.stream));
        }
    }

    for (int d = 0; d < n_devs; ++d) {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipStreamSynchronize(rt_[d].stream));
    }
    cur_pos_ = snap.cur_pos;
    mtp_pos_ = snap.mtp_pos;
    capture_gdp_snaps_ = false;
    return true;
}

void Engine::enqueue_vram_block_gpu(int d, int block_idx, uint32_t & local_seq, bool use_indexer) {
    const auto & blk = weights_->blocks()[block_idx];
    constexpr int D = ModelConfig::DIM;
    constexpr int T = 1;
    auto & rt = rt_[d];
    const int peer = 1 - d;
    const int32_t *  pos0_ptr = &d_step_params_[d]->pos0;
    const uint32_t * seq_base = &d_step_params_[d]->ar_seq_base;

    // 1. Shortcut MoE prologue (VramTP)
    if (blk.spec.ffn == FfnType::MoE) {
        const auto & m = blk.moe[d];
        launch_wide_read_rmsnorm(rt.streams, blk.sc_read_f, m.sc_pre_norm, rt.sc_norm, T, D, ModelConfig::NORM_EPS, rt.stream);
        launch_gemm_bf16_f32out(rt.sc_norm, m.gate_w, rt.moe_logits, T, ModelConfig::MOE_NUM_EXPERTS, D, rt.stream);
        launch_moe_router_topk(rt.moe_logits, m.router_biases, rt.moe_ids, rt.moe_w,
                               T, ModelConfig::MOE_NUM_EXPERTS, ModelConfig::MOE_TOPK, ModelConfig::MOE_ROUTED_SCALE, rt.stream);
        if (m.down_proj_fp8.q) launch_gemm_fp8(rt.sc_norm, m.down_proj_fp8.q, m.down_proj_fp8.e8m0, rt.moe_lat_in, T, ModelConfig::MOE_LATENT_DIM, D, rt.stream);
        else                   launch_gemm_bf16(rt.sc_norm, m.down_proj, rt.moe_lat_in, T, ModelConfig::MOE_LATENT_DIM, D, rt.stream);
    }

    // 2. Mixer + fused AR & WideResidual Write
    launch_wide_read_rmsnorm(rt.streams, blk.attn_conn.read_f, blk.attn_norm[d], rt.norm, T, D, ModelConfig::NORM_EPS, rt.stream);
    if (blk.spec.mixer == MixerType::GDP) {
        const int g_idx = blk.spec.gdp_idx;
        const auto & g  = blk.gdp[d];
        const int H = g.n_heads;
        if (g.wqkv_gdb_fp8.q) launch_gemm_fp8(rt.norm, g.wqkv_gdb_fp8.q, g.wqkv_gdb_fp8.e8m0, rt.gdp_qkv_gdb, T, H * 772, D, rt.stream);
        else                  launch_gemm_bf16(rt.norm, g.wqkv_gdb, rt.gdp_qkv_gdb, T, H * 772, D, rt.stream);
        launch_gdp_conv1d_silu_strided(rt.gdp_qkv_gdb, H * 772, g.qkv_conv, rt.gdp_conv[g_idx], rt.gdp_qkv_c,
                                       T, H * 704, rt.stream);
        launch_gdp_recurrence_fused_norm(rt.gdp_qkv_c, rt.gdp_qkv_gdb, g.A_log, g.dt_bias, g.o_norm,
                                         rt.gdp_S[g_idx], rt.gdp_onorm, T, H, ModelConfig::NORM_EPS, rt.stream);
        if (g.wo_fp8.q) launch_gemm_fp8(rt.gdp_onorm, g.wo_fp8.q, g.wo_fp8.e8m0, rt.partial, T, D, H * 64, rt.stream);
        else            launch_gemm_bf16(rt.gdp_onorm, g.wo, rt.partial, T, D, H * 64, rt.stream);
    } else {
        const int s_idx = blk.spec.dsa_idx;
        const auto & ds = blk.dsa[d];
        const int QH = ds.n_q_heads;
        launch_gemm_fp8(rt.norm, ds.wq.q, ds.wq.e8m0, rt.dsa_q, T, QH * 256, D, rt.stream);
        launch_gemm_fp8(rt.norm, ds.wk.q, ds.wk.e8m0, rt.dsa_k, T, 256,      D, rt.stream);
        launch_gemm_fp8(rt.norm, ds.wv.q, ds.wv.e8m0, rt.dsa_v, T, 256,      D, rt.stream);
        launch_dsa_kv_write_fp8(rt.dsa_k, rt.dsa_v, rt.dsa_kv[s_idx], T, 0, rt.stream, pos0_ptr);
        launch_gemm_bf16(rt.norm, ds.idx_wk, rt.idx_k, T, 128, D, rt.stream);
        launch_dsa_indexer_k_write(rt.idx_k, ds.idx_k_w, ds.idx_k_b,
                                   rt.dsa_idx_k[s_idx], T, 0, ModelConfig::DSA_IDX_NORM_EPS, rt.stream, pos0_ptr);
        const int32_t * topk_ptr = nullptr;
        if (use_indexer) {
            launch_layernorm_bf16(rt.norm, ds.idx_q_in_w, ds.idx_q_in_b, rt.idx_qin, T, D, ModelConfig::DSA_IDX_NORM_EPS, rt.stream);
            launch_gemm_fp8(rt.idx_qin, ds.idx_wq_b.q, ds.idx_wq_b.e8m0, rt.idx_q, T, 512, D, rt.stream);
            launch_gemm_bf16(rt.norm, ds.idx_wproj, rt.idx_w, T, 4, D, rt.stream);
            launch_dsa_indexer_scores(rt.idx_q, rt.idx_w, rt.dsa_idx_k[s_idx], rt.idx_scores, T, 0, 0, rt.stream, pos0_ptr);
            launch_dsa_indexer_topk(rt.idx_scores, rt.idx_topk, T, 0, 0, ModelConfig::DSA_TOPK, rt.stream, pos0_ptr);
            topk_ptr = rt.idx_topk;
        }
        launch_dsa_mqa_fwd_fp8(rt.dsa_q, rt.dsa_kv[s_idx], topk_ptr, rt.dsa_o, T, QH, 0, ModelConfig::DSA_TOPK, rt.stream, pos0_ptr, rt.dsa_split_buf);
        launch_gemm_fp8(rt.dsa_o, ds.wo.q, ds.wo.e8m0, rt.partial, T, D, QH * 256, rt.stream);
    }

    const uint32_t seq_attn = ++local_seq;
    const int slot_attn = seq_attn & (kArRingSlots - 1);
    launch_ar_wide_write(rt.streams, rt.partial, nullptr,
                         ar_buf_[d][slot_attn], ar_buf_[peer][slot_attn], ar_flag_[d], ar_flag_[peer],
                         seq_attn, d, blk.attn_conn.write_f, blk.attn_conn.ret_f, T, D, rt.stream, seq_base);

    // 3. FFN (None, Dense, or VramTP MoE)
    if (blk.spec.ffn == FfnType::Dense) {
        const auto & df = blk.dense_ffn[d];
        launch_wide_read_rmsnorm(rt.streams, blk.ffn_conn.read_f, blk.ffn_norm[d], rt.norm, T, D, ModelConfig::NORM_EPS, rt.stream);
        launch_gemm_fp8_clamp_relu2(rt.norm, df.w1.q, df.w1.e8m0, rt.ffn_h, T, df.hidden, D, rt.stream);
        launch_gemm_fp8(rt.ffn_h, df.w2.q, df.w2.e8m0, rt.partial, T, D, df.hidden, rt.stream);
        const uint32_t seq_ffn = ++local_seq;
        const int slot_ffn = seq_ffn & (kArRingSlots - 1);
        launch_ar_wide_write(rt.streams, rt.partial, nullptr,
                             ar_buf_[d][slot_ffn], ar_buf_[peer][slot_ffn], ar_flag_[d], ar_flag_[peer],
                             seq_ffn, d, blk.ffn_conn.write_f, blk.ffn_conn.ret_f, T, D, rt.stream, seq_base);
    } else if (blk.spec.ffn == FfnType::MoE) {
        const auto & m = blk.moe[d];
        launch_wide_read_rmsnorm(rt.streams, blk.ffn_conn.read_f, blk.ffn_norm[d], rt.norm, T, D, ModelConfig::NORM_EPS, rt.stream);
        launch_gemm_fp8_clamp_relu2(rt.norm, m.shared_w1.q, m.shared_w1.e8m0, rt.ffn_h, T, m.shared_hidden, D, rt.stream);
        launch_gemm_fp8(rt.ffn_h, m.shared_w2.q, m.shared_w2.e8m0, rt.partial, T, D, m.shared_hidden, rt.stream);

        launch_mxfp4_moe_gpu(rt.moe_lat_in, rt.moe_ids, rt.moe_w,
                             m.w1_vram, m.s1_vram, m.w2_vram, m.s2_vram,
                             rt.moe_h, rt.moe_lat_p,
                             T, ModelConfig::MOE_TOPK, ModelConfig::MOE_LATENT_DIM, m.vram_I_exp, rt.stream);
        const uint32_t seq_lat = ++local_seq;
        const uint32_t seq_ffn = ++local_seq;
        const int slot_lat = seq_lat & (kArRingSlots - 1);
        const int slot_ffn = seq_ffn & (kArRingSlots - 1);
        launch_ar_bf16(rt.moe_lat_p, ar_buf_[d][slot_lat], ar_buf_[peer][slot_lat], ar_flag_[d], ar_flag_[peer],
                       seq_lat, d, rt.moe_lat_out, T * ModelConfig::MOE_LATENT_DIM, rt.stream, seq_base);
        launch_rmsnorm_bf16(rt.moe_lat_out, m.expert_norm, rt.moe_lat_nrm, T, ModelConfig::MOE_LATENT_DIM, ModelConfig::NORM_EPS, rt.stream);
        if (m.up_proj_fp8.q) launch_gemm_fp8(rt.moe_lat_nrm, m.up_proj_fp8.q, m.up_proj_fp8.e8m0, rt.routed_out, T, D, ModelConfig::MOE_LATENT_DIM, rt.stream);
        else                 launch_gemm_bf16(rt.moe_lat_nrm, m.up_proj, rt.routed_out, T, D, ModelConfig::MOE_LATENT_DIM, rt.stream);
        launch_ar_wide_write(rt.streams, rt.partial, rt.routed_out,
                             ar_buf_[d][slot_ffn], ar_buf_[peer][slot_ffn], ar_flag_[d], ar_flag_[peer],
                             seq_ffn, d, blk.ffn_conn.write_f, blk.ffn_conn.ret_f, T, D, rt.stream, seq_base);
    }
}

void Engine::capture_vram_prefix_graphs(bool use_indexer) {
    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipStreamSynchronize(rt_[d].stream));
    }
    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        uint32_t local_seq = 0;
        HIP_CHECK(hipStreamBeginCapture(rt_[d].stream, hipStreamCaptureModeThreadLocal));
        for (int b = 0; b < vram_prefix_end_; ++b) {
            enqueue_vram_block_gpu(d, b, local_seq, use_indexer);
        }
        hipGraph_t g = nullptr;
        HIP_CHECK(hipStreamEndCapture(rt_[d].stream, &g));
        hipGraphExec_t & dst_exec = use_indexer ? vram_graph_hi_exec_[d] : vram_graph_exec_[d];
        HIP_CHECK(hipGraphInstantiate(&dst_exec, g, nullptr, nullptr, 0));
        HIP_CHECK(hipGraphDestroy(g));
        if (use_indexer) vram_prefix_hi_ar_cnt_ = local_seq;
        else             vram_prefix_ar_cnt_    = local_seq;
    }
    if (use_indexer) vram_graph_hi_ready_ = true;
    else             vram_graph_ready_    = true;
}

void Engine::run_block_dual(int block_idx, int T, int pos0) {
    const auto & blk = weights_->blocks()[block_idx];
    constexpr int D = ModelConfig::DIM;
    const bool do_prof    = (profile_ && T == 1);
    const bool do_pp_prof = (profile_ && T >= 16);
    using clk = std::chrono::steady_clock;
    auto t_start = (do_prof || do_pp_prof) ? clk::now() : clk::time_point{};

    bool h2_moe_in_flight     = false;
    bool host_moe_pending     = false;
    bool use_hybrid           = false;

    // 1. Shortcut MoE prologue BEFORE Attention (NO host sync here — overlap with Mixer!)
    if (blk.spec.ffn == FfnType::MoE) {
        if (blk.spec.moe_placement == MoePlacement::VramTP) {
            for (int d = 0; d < 2; ++d) {
                HIP_CHECK(hipSetDevice(d));
                auto & rt = rt_[d];
                const auto & m = blk.moe[d];
                launch_wide_read_rmsnorm(rt.streams, blk.sc_read_f, m.sc_pre_norm, rt.sc_norm, T, D, ModelConfig::NORM_EPS, rt.stream);
                launch_gemm_bf16_f32out(rt.sc_norm, m.gate_w, rt.moe_logits, T, ModelConfig::MOE_NUM_EXPERTS, D, rt.stream);
                launch_moe_router_topk(rt.moe_logits, m.router_biases, rt.moe_ids, rt.moe_w,
                                       T, ModelConfig::MOE_NUM_EXPERTS, ModelConfig::MOE_TOPK, ModelConfig::MOE_ROUTED_SCALE, rt.stream);
                if (m.down_proj_fp8.q) launch_gemm_fp8(rt.sc_norm, m.down_proj_fp8.q, m.down_proj_fp8.e8m0, rt.moe_lat_in, T, ModelConfig::MOE_LATENT_DIM, D, rt.stream);
        else                   launch_gemm_bf16(rt.sc_norm, m.down_proj, rt.moe_lat_in, T, ModelConfig::MOE_LATENT_DIM, D, rt.stream);
            }
            if (collect_routing_stats_) {
                HIP_CHECK(hipSetDevice(0));
                HIP_CHECK(hipMemcpyAsync(h_moe_ids_, rt_[0].moe_ids, static_cast<size_t>(T) * ModelConfig::MOE_TOPK * 4, hipMemcpyDeviceToHost, rt_[0].stream));
                HIP_CHECK(hipStreamSynchronize(rt_[0].stream));
                for (int t = 0; t < T; ++t) routing_stats_.record(blk.spec.moe_idx, h_moe_ids_ + t * ModelConfig::MOE_TOPK);
            }
        } else {
            const bool is_arena1   = (blk.spec.moe_placement == MoePlacement::HostArena1Gtt);
            const bool use_h2_full = (is_arena1 && T >= 16);
            use_hybrid             = (is_arena1 && T < 16);

            if (use_h2_full) {
                // Mode H2 (Prefill): GPU 1 runs all 10 experts directly on mapped Arena 1 over PCIe Gen4 x16!
                HIP_CHECK(hipSetDevice(1));
                auto & rt1 = rt_[1];
                const auto & m1 = blk.moe[1];
                launch_wide_read_rmsnorm(rt1.streams, blk.sc_read_f, m1.sc_pre_norm, rt1.sc_norm, T, D, ModelConfig::NORM_EPS, rt1.stream);
                launch_gemm_bf16_f32out(rt1.sc_norm, m1.gate_w, rt1.moe_logits, T, ModelConfig::MOE_NUM_EXPERTS, D, rt1.stream);
                launch_moe_router_topk(rt1.moe_logits, m1.router_biases, rt1.moe_ids, rt1.moe_w,
                                       T, ModelConfig::MOE_NUM_EXPERTS, ModelConfig::MOE_TOPK, ModelConfig::MOE_ROUTED_SCALE, rt1.stream);
                if (m1.down_proj_fp8.q) launch_gemm_fp8(rt1.sc_norm, m1.down_proj_fp8.q, m1.down_proj_fp8.e8m0, rt1.moe_lat_in, T, ModelConfig::MOE_LATENT_DIM, D, rt1.stream);
                else                    launch_gemm_bf16(rt1.sc_norm, m1.down_proj, rt1.moe_lat_in, T, ModelConfig::MOE_LATENT_DIM, D, rt1.stream);
                launch_mxfp4_moe_gpu(rt1.moe_lat_in, rt1.moe_ids, rt1.moe_w,
                                     blk.d1_alias_w1, blk.d1_alias_s1, blk.d1_alias_w2, blk.d1_alias_s2,
                                     rt1.moe_h, rt1.moe_lat_out,
                                     T, ModelConfig::MOE_TOPK, ModelConfig::MOE_LATENT_DIM, ModelConfig::MOE_EXPERT_HIDDEN, rt1.stream,
                                     0, -1, rt1.moe_grp_off, rt1.moe_grp_tks, rt1.moe_grp_y);
                HIP_CHECK(hipMemcpyAsync(h_moe_lat_out_, rt1.moe_lat_out, static_cast<size_t>(T) * ModelConfig::MOE_LATENT_DIM * 2, hipMemcpyDeviceToHost, rt1.stream));
                h2_moe_in_flight = true;
            } else {
                // Mode H1 (Arena 2) or Hybrid H1+H2 (Arena 1 Decode):
                // D4: For T==1, write ids/w/lat_in into one contiguous 1664 B device buffer and issue 1 D2H copy!
                HIP_CHECK(hipSetDevice(0));
                auto & rt0 = rt_[0];
                const auto & m0 = blk.moe[0];
                launch_wide_read_rmsnorm(rt0.streams, blk.sc_read_f, m0.sc_pre_norm, rt0.sc_norm, T, D, ModelConfig::NORM_EPS, rt0.stream);
                launch_gemm_bf16_f32out(rt0.sc_norm, m0.gate_w, rt0.moe_logits, T, ModelConfig::MOE_NUM_EXPERTS, D, rt0.stream);
                if (T == 1) {
                    int32_t *  p_ids = reinterpret_cast<int32_t *>(d0_moe_pack_ + 0);
                    float *    p_w   = reinterpret_cast<float *>(d0_moe_pack_ + 64);
                    uint16_t * p_lat = reinterpret_cast<uint16_t *>(d0_moe_pack_ + 128);
                    launch_moe_router_topk(rt0.moe_logits, m0.router_biases, p_ids, p_w,
                                           1, ModelConfig::MOE_NUM_EXPERTS, ModelConfig::MOE_TOPK, ModelConfig::MOE_ROUTED_SCALE, rt0.stream);
                    if (m0.down_proj_fp8.q) launch_gemm_fp8(rt0.sc_norm, m0.down_proj_fp8.q, m0.down_proj_fp8.e8m0, p_lat, 1, ModelConfig::MOE_LATENT_DIM, D, rt0.stream);
                    else                    launch_gemm_bf16(rt0.sc_norm, m0.down_proj, p_lat, 1, ModelConfig::MOE_LATENT_DIM, D, rt0.stream);
                    HIP_CHECK(hipMemcpyAsync(h_moe_pack_, d0_moe_pack_, kMoePackBytes, hipMemcpyDeviceToHost, rt0.stream));
                } else {
                    launch_moe_router_topk(rt0.moe_logits, m0.router_biases, rt0.moe_ids, rt0.moe_w,
                                           T, ModelConfig::MOE_NUM_EXPERTS, ModelConfig::MOE_TOPK, ModelConfig::MOE_ROUTED_SCALE, rt0.stream);
                    if (m0.down_proj_fp8.q) launch_gemm_fp8(rt0.sc_norm, m0.down_proj_fp8.q, m0.down_proj_fp8.e8m0, rt0.moe_lat_in, T, ModelConfig::MOE_LATENT_DIM, D, rt0.stream);
                    else                    launch_gemm_bf16(rt0.sc_norm, m0.down_proj, rt0.moe_lat_in, T, ModelConfig::MOE_LATENT_DIM, D, rt0.stream);
                    HIP_CHECK(hipMemcpyAsync(h_moe_ids_,    rt0.moe_ids,    static_cast<size_t>(T) * ModelConfig::MOE_TOPK * 4, hipMemcpyDeviceToHost, rt0.stream));
                    HIP_CHECK(hipMemcpyAsync(h_moe_w_,      rt0.moe_w,      static_cast<size_t>(T) * ModelConfig::MOE_TOPK * 4, hipMemcpyDeviceToHost, rt0.stream));
                    HIP_CHECK(hipMemcpyAsync(h_moe_lat_in_, rt0.moe_lat_in, static_cast<size_t>(T) * ModelConfig::MOE_LATENT_DIM * 2, hipMemcpyDeviceToHost, rt0.stream));
                }
                HIP_CHECK(hipEventRecord(ev_prol_, rt0.stream));
                host_moe_pending = true;
            }
        }
    }

    // 2. Mixer (GDP 15:9 or DSA 10:6) in parallel on BOTH GPUs + fused Coherent AllReduce & WideResidual Write!
    // Launch GPU 1 first so it never waits behind GPU 0's prologue queue.
    const uint32_t seq_attn = ++ar_seq_;
    for (int i = 0; i < 2; ++i) {
        const int d = 1 - i;
        HIP_CHECK(hipSetDevice(d));
        auto & rt = rt_[d];
        launch_wide_read_rmsnorm(rt.streams, blk.attn_conn.read_f, blk.attn_norm[d], rt.norm, T, D, ModelConfig::NORM_EPS, rt.stream);

        if (blk.spec.mixer == MixerType::GDP) {
            const int g_idx = blk.spec.gdp_idx;
            const auto & g  = blk.gdp[d];
            const int H = g.n_heads;
            uint16_t * c_snap = (capture_gdp_snaps_ && T <= 4) ? rt.gdp_conv_snap[g_idx] : nullptr;
            float *    s_snap = (capture_gdp_snaps_ && T <= 4) ? rt.gdp_S_snap[g_idx]    : nullptr;
            if (g.wqkv_gdb_fp8.q) launch_gemm_fp8(rt.norm, g.wqkv_gdb_fp8.q, g.wqkv_gdb_fp8.e8m0, rt.gdp_qkv_gdb, T, H * 772, D, rt.stream);
            else                  launch_gemm_bf16(rt.norm, g.wqkv_gdb, rt.gdp_qkv_gdb, T, H * 772, D, rt.stream);
            launch_gdp_conv1d_silu_strided(rt.gdp_qkv_gdb, H * 772, g.qkv_conv, rt.gdp_conv[g_idx], rt.gdp_qkv_c,
                                           T, H * 704, rt.stream, c_snap);
            launch_gdp_recurrence_fused_norm(rt.gdp_qkv_c, rt.gdp_qkv_gdb, g.A_log, g.dt_bias, g.o_norm,
                                             rt.gdp_S[g_idx], rt.gdp_onorm, T, H, ModelConfig::NORM_EPS, rt.stream, s_snap);
            if (g.wo_fp8.q) launch_gemm_fp8(rt.gdp_onorm, g.wo_fp8.q, g.wo_fp8.e8m0, rt.partial, T, D, H * 64, rt.stream);
            else            launch_gemm_bf16(rt.gdp_onorm, g.wo, rt.partial, T, D, H * 64, rt.stream);
        } else {
            const int s_idx = blk.spec.dsa_idx;
            const auto & ds = blk.dsa[d];
            const int QH = ds.n_q_heads;
            launch_gemm_fp8(rt.norm, ds.wq.q, ds.wq.e8m0, rt.dsa_q, T, QH * 256, D, rt.stream);
            launch_gemm_fp8(rt.norm, ds.wk.q, ds.wk.e8m0, rt.dsa_k, T, 256,      D, rt.stream);
            launch_gemm_fp8(rt.norm, ds.wv.q, ds.wv.e8m0, rt.dsa_v, T, 256,      D, rt.stream);
            launch_dsa_kv_write_fp8(rt.dsa_k, rt.dsa_v, rt.dsa_kv[s_idx], T, pos0, rt.stream);

            launch_gemm_bf16(rt.norm, ds.idx_wk, rt.idx_k, T, 128, D, rt.stream);
            launch_dsa_indexer_k_write(rt.idx_k, ds.idx_k_w, ds.idx_k_b,
                                       rt.dsa_idx_k[s_idx], T, pos0, ModelConfig::DSA_IDX_NORM_EPS, rt.stream);

            const int total_kv = pos0 + T;
            const int32_t * topk_ptr = nullptr;
            if (total_kv > ModelConfig::DSA_TOPK) {
                launch_layernorm_bf16(rt.norm, ds.idx_q_in_w, ds.idx_q_in_b, rt.idx_qin, T, D, ModelConfig::DSA_IDX_NORM_EPS, rt.stream);
                launch_gemm_fp8(rt.idx_qin, ds.idx_wq_b.q, ds.idx_wq_b.e8m0, rt.idx_q, T, 512, D, rt.stream);
                launch_gemm_bf16(rt.norm, ds.idx_wproj, rt.idx_w, T, 4, D, rt.stream);
                // P2: Tile indexer scores + topk in slabs of <= 256 tokens so idx_scores stays capped at 128 MiB/GPU!
                for (int s_off = 0; s_off < T; s_off += kIdxScoreSlab) {
                    const int s_t     = std::min(kIdxScoreSlab, T - s_off);
                    const int s_pos0  = pos0 + s_off;
                    const int s_totkv = s_pos0 + s_t;
                    launch_dsa_indexer_scores(rt.idx_q + static_cast<size_t>(s_off) * 512,
                                              rt.idx_w + static_cast<size_t>(s_off) * 4,
                                              rt.dsa_idx_k[s_idx], rt.idx_scores, s_t, s_pos0, s_totkv, rt.stream);
                    launch_dsa_indexer_topk(rt.idx_scores,
                                            rt.idx_topk + static_cast<size_t>(s_off) * ModelConfig::DSA_TOPK,
                                            s_t, s_pos0, s_totkv, ModelConfig::DSA_TOPK, rt.stream);
                }
                topk_ptr = rt.idx_topk;
            }
            launch_dsa_mqa_fwd_fp8(rt.dsa_q, rt.dsa_kv[s_idx], topk_ptr, rt.dsa_o, T, QH, pos0, ModelConfig::DSA_TOPK, rt.stream, nullptr, rt.dsa_split_buf);
            launch_gemm_fp8(rt.dsa_o, ds.wo.q, ds.wo.e8m0, rt.partial, T, D, QH * 256, rt.stream);
        }

        const int peer = 1 - d;
        const int slot = seq_attn & (kArRingSlots - 1);
        launch_ar_wide_write(rt.streams, rt.partial, nullptr,
                             ar_buf_[d][slot], ar_buf_[peer][slot], ar_flag_[d], ar_flag_[peer],
                             seq_attn, d, blk.attn_conn.write_f, blk.attn_conn.ret_f, T, D, rt.stream);
    }

    // 3. FFN (None, Dense 7680:4608, or Shortcut MoE)
    if (blk.spec.ffn == FfnType::Dense) {
        const uint32_t seq_ffn = ++ar_seq_;
        const int slot = seq_ffn & (kArRingSlots - 1);
        for (int d = 0; d < 2; ++d) {
            HIP_CHECK(hipSetDevice(d));
            auto & rt = rt_[d];
            const auto & df = blk.dense_ffn[d];
            launch_wide_read_rmsnorm(rt.streams, blk.ffn_conn.read_f, blk.ffn_norm[d], rt.norm, T, D, ModelConfig::NORM_EPS, rt.stream);
            launch_gemm_fp8(rt.norm, df.w1.q, df.w1.e8m0, rt.ffn_h, T, df.hidden, D, rt.stream);
            launch_clamped_relu2_bf16(rt.ffn_h, T * df.hidden, ModelConfig::CLAMP_RELU2_SCALE, rt.stream);
            launch_gemm_fp8(rt.ffn_h, df.w2.q, df.w2.e8m0, rt.partial, T, D, df.hidden, rt.stream);

            const int peer = 1 - d;
            launch_ar_wide_write(rt.streams, rt.partial, nullptr,
                                 ar_buf_[d][slot], ar_buf_[peer][slot], ar_flag_[d], ar_flag_[peer],
                                 seq_ffn, d, blk.ffn_conn.write_f, blk.ffn_conn.ret_f, T, D, rt.stream);
        }
    } else if (blk.spec.ffn == FfnType::MoE) {
        // Shared expert (2560 : 1536) runs on BOTH GPUs in parallel!
        for (int d = 0; d < 2; ++d) {
            HIP_CHECK(hipSetDevice(d));
            auto & rt = rt_[d];
            const auto & m = blk.moe[d];
            launch_wide_read_rmsnorm(rt.streams, blk.ffn_conn.read_f, blk.ffn_norm[d], rt.norm, T, D, ModelConfig::NORM_EPS, rt.stream);
            launch_gemm_fp8(rt.norm, m.shared_w1.q, m.shared_w1.e8m0, rt.ffn_h, T, m.shared_hidden, D, rt.stream);
            launch_clamped_relu2_bf16(rt.ffn_h, T * m.shared_hidden, ModelConfig::CLAMP_RELU2_SCALE, rt.stream);
            launch_gemm_fp8(rt.ffn_h, m.shared_w2.q, m.shared_w2.e8m0, rt.partial, T, D, m.shared_hidden, rt.stream);
        }

        if (blk.spec.moe_placement == MoePlacement::VramTP) {
            // Inverse-tilted Intra-Expert TP (1792 : 2304) in parallel on BOTH GPUs -> 1.5 KiB/tok Coherent AR!
            const uint32_t seq_lat = ++ar_seq_;
            const uint32_t seq_ffn = ++ar_seq_;
            const int slot_lat = seq_lat & (kArRingSlots - 1);
            const int slot_ffn = seq_ffn & (kArRingSlots - 1);
            for (int d = 0; d < 2; ++d) {
                HIP_CHECK(hipSetDevice(d));
                auto & rt = rt_[d];
                const auto & m = blk.moe[d];
                launch_mxfp4_moe_gpu(rt.moe_lat_in, rt.moe_ids, rt.moe_w,
                                     m.w1_vram, m.s1_vram, m.w2_vram, m.s2_vram,
                                     rt.moe_h, rt.moe_lat_p,
                                     T, ModelConfig::MOE_TOPK, ModelConfig::MOE_LATENT_DIM, m.vram_I_exp, rt.stream,
                                     0, -1, rt.moe_grp_off, rt.moe_grp_tks, rt.moe_grp_y);
                const int peer = 1 - d;
                launch_ar_bf16(rt.moe_lat_p, ar_buf_[d][slot_lat], ar_buf_[peer][slot_lat], ar_flag_[d], ar_flag_[peer],
                               seq_lat, d, rt.moe_lat_out, T * ModelConfig::MOE_LATENT_DIM, rt.stream);
                launch_rmsnorm_bf16(rt.moe_lat_out, m.expert_norm, rt.moe_lat_nrm, T, ModelConfig::MOE_LATENT_DIM, ModelConfig::NORM_EPS, rt.stream);
                if (m.up_proj_fp8.q) launch_gemm_fp8(rt.moe_lat_nrm, m.up_proj_fp8.q, m.up_proj_fp8.e8m0, rt.routed_out, T, D, ModelConfig::MOE_LATENT_DIM, rt.stream);
        else                 launch_gemm_bf16(rt.moe_lat_nrm, m.up_proj, rt.routed_out, T, D, ModelConfig::MOE_LATENT_DIM, rt.stream);

                launch_ar_wide_write(rt.streams, rt.partial, rt.routed_out,
                                     ar_buf_[d][slot_ffn], ar_buf_[peer][slot_ffn], ar_flag_[d], ar_flag_[peer],
                                     seq_ffn, d, blk.ffn_conn.write_f, blk.ffn_conn.ret_f, T, D, rt.stream);
            }
        } else {
            // While BOTH GPUs are executing Mixer + Shared Expert in the background,
            // spin-wait on ev_prol_ (sub-microsecond wakeup) and kick off CPU H1 + GPU 1 H2!
            bool cpu_moe_in_flight    = false;
            bool hybrid_moe_in_flight = false;
            const bool is_a1 = (blk.spec.moe_placement == MoePlacement::HostArena1Gtt);
            auto t_enq = (do_prof || do_pp_prof) ? clk::now() : clk::time_point{};
            if (do_prof) {
                double ms = std::chrono::duration<double, std::milli>(t_enq - t_start).count();
                if (is_a1) prof_.a1_enq_ms += ms; else prof_.a2_enq_ms += ms;
            }
            if (host_moe_pending) {
                while (hipEventQuery(ev_prol_) == hipErrorNotReady) {
                    _mm_pause();
                }
                auto t_prol = (do_prof || do_pp_prof) ? clk::now() : clk::time_point{};
                if (do_prof) {
                    double ms = std::chrono::duration<double, std::milli>(t_prol - t_enq).count();
                    if (is_a1) {
                        prof_.a1_prol_ms += ms;
                        if (blk.spec.moe_idx == weights_->plan().vram_moe_layers) prof_.a1_first_prol += ms;
                    } else {
                        prof_.a2_prol_ms += ms;
                    }
                } else if (do_pp_prof && !is_a1) {
                    prof_.pp_a2_wait_ms += std::chrono::duration<double, std::milli>(t_prol - t_start).count();
                }
                const int32_t *  cur_h_ids = (T == 1) ? reinterpret_cast<const int32_t *>(h_moe_pack_ + 0)   : h_moe_ids_;
                const float *    cur_h_w   = (T == 1) ? reinterpret_cast<const float *>(h_moe_pack_ + 64)    : h_moe_w_;
                const uint16_t * cur_h_lat = (T == 1) ? reinterpret_cast<const uint16_t *>(h_moe_pack_ + 128): h_moe_lat_in_;
                if (collect_routing_stats_) {
                    for (int t = 0; t < T; ++t) routing_stats_.record(blk.spec.moe_idx, cur_h_ids + t * ModelConfig::MOE_TOPK);
                }

                const int cpu_k_end = use_hybrid ? hybrid_cpu_k_ : ModelConfig::MOE_TOPK;
                if (use_hybrid && cpu_k_end < ModelConfig::MOE_TOPK) {
                    // Launch GPU 1 H2 first (async on aux_stream, zero H2D copies via mapped pointers!)
                    HIP_CHECK(hipSetDevice(1));
                    auto & rt1 = rt_[1];
                    const int32_t *  d1_ids = (T == 1) ? reinterpret_cast<const int32_t *>(d1_h_moe_pack_ + 0)   : d1_h_moe_ids_;
                    const float *    d1_w   = (T == 1) ? reinterpret_cast<const float *>(d1_h_moe_pack_ + 64)    : d1_h_moe_w_;
                    const uint16_t * d1_lat = (T == 1) ? reinterpret_cast<const uint16_t *>(d1_h_moe_pack_ + 128): d1_h_moe_lat_in_;
                    launch_mxfp4_moe_gpu(d1_lat, d1_ids, d1_w,
                                         blk.d1_alias_w1, blk.d1_alias_s1, blk.d1_alias_w2, blk.d1_alias_s2,
                                         rt1.moe_h, rt1.moe_lat_p,
                                         T, ModelConfig::MOE_TOPK, ModelConfig::MOE_LATENT_DIM, ModelConfig::MOE_EXPERT_HIDDEN,
                                         rt1.aux_stream, cpu_k_end, ModelConfig::MOE_TOPK,
                                         rt1.moe_grp_off, rt1.moe_grp_tks, rt1.moe_grp_y);
                    HIP_CHECK(hipEventRecord(ev_aux_, rt1.aux_stream));
                    hybrid_moe_in_flight = true;
                }
                auto t_cpu0 = (do_prof || do_pp_prof) ? clk::now() : clk::time_point{};
                if (cpu_k_end > 0) {
                    CpuMoeLayerView view{blk.host_w1, blk.host_s1, blk.host_w2, blk.host_s2};
                    cpu_moe_->run_sync(view, cur_h_lat, cur_h_ids, cur_h_w, h_moe_lat_out_,
                                       T, ModelConfig::MOE_TOPK, ModelConfig::MOE_LATENT_DIM, ModelConfig::MOE_EXPERT_HIDDEN,
                                       0, cpu_k_end);
                    cpu_moe_in_flight = true;
                }
                auto t_cpu1 = (do_prof || do_pp_prof) ? clk::now() : clk::time_point{};
                if (do_prof) {
                    double ms = std::chrono::duration<double, std::milli>(t_cpu1 - t_cpu0).count();
                    if (is_a1) prof_.a1_cpu_ms += ms; else prof_.a2_cpu_ms += ms;
                } else if (do_pp_prof && !is_a1) {
                    prof_.pp_a2_cpu_ms += std::chrono::duration<double, std::milli>(t_cpu1 - t_cpu0).count();
                }
            }

            // Join CPU H1, GPU 1 H2, or Hybrid H1+H2 latent output (1.5 KiB/tok) onto both GPUs
            auto t_tail0 = do_prof ? clk::now() : clk::time_point{};
            if (hybrid_moe_in_flight) {
                // GPU-side stream wait on ev_aux_ (ZERO host sync on aux_stream!)
                HIP_CHECK(hipSetDevice(1));
                HIP_CHECK(hipStreamWaitEvent(rt_[1].stream, ev_aux_, 0));
                HIP_CHECK(hipSetDevice(0));
                if (cpu_moe_in_flight) {
                    HIP_CHECK(hipMemcpyAsync(rt_[0].moe_lat_p, h_moe_lat_out_,
                                             static_cast<size_t>(T) * ModelConfig::MOE_LATENT_DIM * 2,
                                             hipMemcpyHostToDevice, rt_[0].stream));
                } else {
                    HIP_CHECK(hipMemsetAsync(rt_[0].moe_lat_p, 0,
                                             static_cast<size_t>(T) * ModelConfig::MOE_LATENT_DIM * 2,
                                             rt_[0].stream));
                }
                const uint32_t seq_lat = ++ar_seq_;
                const uint32_t seq_ffn = ++ar_seq_;
                const int slot_lat = seq_lat & (kArRingSlots - 1);
                const int slot_ffn = seq_ffn & (kArRingSlots - 1);
                for (int d = 0; d < 2; ++d) {
                    HIP_CHECK(hipSetDevice(d));
                    auto & rt = rt_[d];
                    const auto & m = blk.moe[d];
                    const int peer = 1 - d;
                    launch_ar_bf16(rt.moe_lat_p, ar_buf_[d][slot_lat], ar_buf_[peer][slot_lat], ar_flag_[d], ar_flag_[peer],
                                   seq_lat, d, rt.moe_lat_out, T * ModelConfig::MOE_LATENT_DIM, rt.stream);
                    launch_rmsnorm_bf16(rt.moe_lat_out, m.expert_norm, rt.moe_lat_nrm, T, ModelConfig::MOE_LATENT_DIM, ModelConfig::NORM_EPS, rt.stream);
                    if (m.up_proj_fp8.q) launch_gemm_fp8(rt.moe_lat_nrm, m.up_proj_fp8.q, m.up_proj_fp8.e8m0, rt.routed_out, T, D, ModelConfig::MOE_LATENT_DIM, rt.stream);
        else                 launch_gemm_bf16(rt.moe_lat_nrm, m.up_proj, rt.routed_out, T, D, ModelConfig::MOE_LATENT_DIM, rt.stream);
                    launch_ar_wide_write(rt.streams, rt.partial, rt.routed_out,
                                         ar_buf_[d][slot_ffn], ar_buf_[peer][slot_ffn], ar_flag_[d], ar_flag_[peer],
                                         seq_ffn, d, blk.ffn_conn.write_f, blk.ffn_conn.ret_f, T, D, rt.stream);
                }
            } else {
                if (h2_moe_in_flight) {
                    HIP_CHECK(hipSetDevice(1));
                    HIP_CHECK(hipStreamSynchronize(rt_[1].stream));
                }
                const uint32_t seq_ffn = ++ar_seq_;
                const int slot_ffn = seq_ffn & (kArRingSlots - 1);
                for (int d = 0; d < 2; ++d) {
                    HIP_CHECK(hipSetDevice(d));
                    auto & rt = rt_[d];
                    const auto & m = blk.moe[d];
                    if (!(h2_moe_in_flight && d == 1)) {
                        HIP_CHECK(hipMemcpyAsync(rt.moe_lat_out, h_moe_lat_out_,
                                                 static_cast<size_t>(T) * ModelConfig::MOE_LATENT_DIM * 2,
                                                 hipMemcpyHostToDevice, rt.stream));
                    }
                    launch_rmsnorm_bf16(rt.moe_lat_out, m.expert_norm, rt.moe_lat_nrm, T, ModelConfig::MOE_LATENT_DIM, ModelConfig::NORM_EPS, rt.stream);
                    if (m.up_proj_fp8.q) launch_gemm_fp8(rt.moe_lat_nrm, m.up_proj_fp8.q, m.up_proj_fp8.e8m0, rt.routed_out, T, D, ModelConfig::MOE_LATENT_DIM, rt.stream);
        else                 launch_gemm_bf16(rt.moe_lat_nrm, m.up_proj, rt.routed_out, T, D, ModelConfig::MOE_LATENT_DIM, rt.stream);
                    const int peer = 1 - d;
                    launch_ar_wide_write(rt.streams, rt.partial, rt.routed_out,
                                         ar_buf_[d][slot_ffn], ar_buf_[peer][slot_ffn], ar_flag_[d], ar_flag_[peer],
                                         seq_ffn, d, blk.ffn_conn.write_f, blk.ffn_conn.ret_f, T, D, rt.stream);
                }
            }
            if (do_prof) {
                double ms = std::chrono::duration<double, std::milli>(clk::now() - t_tail0).count();
                if (is_a1) prof_.a1_tail_ms += ms; else prof_.a2_tail_ms += ms;
            } else if (do_pp_prof && is_a1) {
                prof_.pp_a1_ms += std::chrono::duration<double, std::milli>(clk::now() - t_start).count();
            }
        }
    }
    if ((do_prof || do_pp_prof) && !(blk.spec.ffn == FfnType::MoE && blk.spec.moe_placement != MoePlacement::VramTP)) {
        double ms = std::chrono::duration<double, std::milli>(clk::now() - t_start).count();
        if (do_prof) prof_.vram_blk_ms += ms;
        else         prof_.pp_vram_ms  += ms;
    }
}

void Engine::run_block_single(int block_idx, int T, int pos0) {
    const auto & blk = weights_->blocks()[block_idx];
    constexpr int D = ModelConfig::DIM;
    HIP_CHECK(hipSetDevice(0));
    auto & rt = rt_[0];

    if (blk.spec.ffn == FfnType::MoE) {
        const auto & m = blk.moe[0];
        launch_wide_read_rmsnorm(rt.streams, blk.sc_read_f, m.sc_pre_norm, rt.sc_norm, T, D, ModelConfig::NORM_EPS, rt.stream);
        launch_gemm_bf16_f32out(rt.sc_norm, m.gate_w, rt.moe_logits, T, ModelConfig::MOE_NUM_EXPERTS, D, rt.stream);
        launch_moe_router_topk(rt.moe_logits, m.router_biases, rt.moe_ids, rt.moe_w,
                               T, ModelConfig::MOE_NUM_EXPERTS, ModelConfig::MOE_TOPK, ModelConfig::MOE_ROUTED_SCALE, rt.stream);
        if (m.down_proj_fp8.q) launch_gemm_fp8(rt.sc_norm, m.down_proj_fp8.q, m.down_proj_fp8.e8m0, rt.moe_lat_in, T, ModelConfig::MOE_LATENT_DIM, D, rt.stream);
        else                   launch_gemm_bf16(rt.sc_norm, m.down_proj, rt.moe_lat_in, T, ModelConfig::MOE_LATENT_DIM, D, rt.stream);
    }

    launch_wide_read_rmsnorm(rt.streams, blk.attn_conn.read_f, blk.attn_norm[0], rt.norm, T, D, ModelConfig::NORM_EPS, rt.stream);
    if (blk.spec.mixer == MixerType::GDP) {
        const int g_idx = blk.spec.gdp_idx;
        const auto & g  = blk.gdp[0];
        const int H = g.n_heads;
        if (g.wqkv_gdb_fp8.q) launch_gemm_fp8(rt.norm, g.wqkv_gdb_fp8.q, g.wqkv_gdb_fp8.e8m0, rt.gdp_qkv_gdb, T, H * 772, D, rt.stream);
        else                  launch_gemm_bf16(rt.norm, g.wqkv_gdb, rt.gdp_qkv_gdb, T, H * 772, D, rt.stream);
        launch_gdp_conv1d_silu_strided(rt.gdp_qkv_gdb, H * 772, g.qkv_conv, rt.gdp_conv[g_idx], rt.gdp_qkv_c,
                                       T, H * 704, rt.stream);
        launch_gdp_recurrence_fused_norm(rt.gdp_qkv_c, rt.gdp_qkv_gdb, g.A_log, g.dt_bias, g.o_norm,
                                         rt.gdp_S[g_idx], rt.gdp_onorm, T, H, ModelConfig::NORM_EPS, rt.stream);
        if (g.wo_fp8.q) launch_gemm_fp8(rt.gdp_onorm, g.wo_fp8.q, g.wo_fp8.e8m0, rt.partial, T, D, H * 64, rt.stream);
        else            launch_gemm_bf16(rt.gdp_onorm, g.wo, rt.partial, T, D, H * 64, rt.stream);
    } else {
        const int s_idx = blk.spec.dsa_idx;
        const auto & ds = blk.dsa[0];
        launch_gemm_fp8(rt.norm, ds.wq.q, ds.wq.e8m0, rt.dsa_q, T, ds.n_q_heads * 256, D, rt.stream);
        launch_gemm_fp8(rt.norm, ds.wk.q, ds.wk.e8m0, rt.dsa_k, T, 256, D, rt.stream);
        launch_gemm_fp8(rt.norm, ds.wv.q, ds.wv.e8m0, rt.dsa_v, T, 256, D, rt.stream);
        launch_dsa_kv_write_fp8(rt.dsa_k, rt.dsa_v, rt.dsa_kv[s_idx], T, pos0, rt.stream);
        launch_gemm_bf16(rt.norm, ds.idx_wk, rt.idx_k, T, 128, D, rt.stream);
        launch_dsa_indexer_k_write(rt.idx_k, ds.idx_k_w, ds.idx_k_b, rt.dsa_idx_k[s_idx], T, pos0, ModelConfig::DSA_IDX_NORM_EPS, rt.stream);
        launch_dsa_mqa_fwd_fp8(rt.dsa_q, rt.dsa_kv[s_idx], nullptr, rt.dsa_o, T, ds.n_q_heads, pos0, ModelConfig::DSA_TOPK, rt.stream);
        launch_gemm_fp8(rt.dsa_o, ds.wo.q, ds.wo.e8m0, rt.partial, T, D, ds.n_q_heads * 256, rt.stream);
    }
    launch_wide_write(rt.streams, rt.partial, blk.attn_conn.write_f, blk.attn_conn.ret_f, T, D, rt.stream);

    if (blk.spec.ffn == FfnType::Dense) {
        const auto & df = blk.dense_ffn[0];
        launch_wide_read_rmsnorm(rt.streams, blk.ffn_conn.read_f, blk.ffn_norm[0], rt.norm, T, D, ModelConfig::NORM_EPS, rt.stream);
        launch_gemm_fp8_clamp_relu2(rt.norm, df.w1.q, df.w1.e8m0, rt.ffn_h, T, df.hidden, D, rt.stream);
        launch_gemm_fp8(rt.ffn_h, df.w2.q, df.w2.e8m0, rt.partial, T, D, df.hidden, rt.stream);
        launch_wide_write(rt.streams, rt.partial, blk.ffn_conn.write_f, blk.ffn_conn.ret_f, T, D, rt.stream);
    } else if (blk.spec.ffn == FfnType::MoE) {
        const auto & m = blk.moe[0];
        launch_wide_read_rmsnorm(rt.streams, blk.ffn_conn.read_f, blk.ffn_norm[0], rt.norm, T, D, ModelConfig::NORM_EPS, rt.stream);
        launch_gemm_fp8_clamp_relu2(rt.norm, m.shared_w1.q, m.shared_w1.e8m0, rt.ffn_h, T, m.shared_hidden, D, rt.stream);
        launch_gemm_fp8(rt.ffn_h, m.shared_w2.q, m.shared_w2.e8m0, rt.partial, T, D, m.shared_hidden, rt.stream);

        launch_mxfp4_moe_gpu(rt.moe_lat_in, rt.moe_ids, rt.moe_w,
                             m.w1_vram, m.s1_vram, m.w2_vram, m.s2_vram,
                             rt.moe_h, rt.moe_lat_out,
                             T, ModelConfig::MOE_TOPK, ModelConfig::MOE_LATENT_DIM, m.vram_I_exp, rt.stream);
        launch_rmsnorm_bf16(rt.moe_lat_out, m.expert_norm, rt.moe_lat_nrm, T, ModelConfig::MOE_LATENT_DIM, ModelConfig::NORM_EPS, rt.stream);
        if (m.up_proj_fp8.q) launch_gemm_fp8(rt.moe_lat_nrm, m.up_proj_fp8.q, m.up_proj_fp8.e8m0, rt.routed_out, T, D, ModelConfig::MOE_LATENT_DIM, rt.stream);
        else                 launch_gemm_bf16(rt.moe_lat_nrm, m.up_proj, rt.routed_out, T, D, ModelConfig::MOE_LATENT_DIM, rt.stream);
        launch_add_bf16(rt.partial, rt.routed_out, rt.partial, T * D, rt.stream);
        launch_wide_write(rt.streams, rt.partial, blk.ffn_conn.write_f, blk.ffn_conn.ret_f, T, D, rt.stream);
    }
}

void Engine::run_mtp_single(const uint16_t * emb_d, const uint16_t * h_in_d, int T, int pos0) {
    constexpr int D = ModelConfig::DIM;
    HIP_CHECK(hipSetDevice(0));
    auto & rt = rt_[0];
    const auto & mtp = weights_->mtp(0);

    for (int t = 0; t < T; ++t) {
        launch_rmsnorm_bf16(emb_d  + static_cast<size_t>(t) * D, mtp.norm_e, rt.mtp_eh + static_cast<size_t>(t) * 2 * D,     1, D, ModelConfig::NORM_EPS, rt.stream);
        launch_rmsnorm_bf16(h_in_d + static_cast<size_t>(t) * D, mtp.norm_h, rt.mtp_eh + static_cast<size_t>(t) * 2 * D + D, 1, D, ModelConfig::NORM_EPS, rt.stream);
    }
    launch_gemm_fp8(rt.mtp_eh, mtp.mtp_linear.q, mtp.mtp_linear.e8m0, rt.mtp_res, T, D, 2 * D, rt.stream);

    // Shortcut MoE prologue BEFORE Attention
    const auto & m = mtp.moe;
    launch_rmsnorm_bf16(rt.mtp_res, m.sc_pre_norm, rt.sc_norm, T, D, ModelConfig::NORM_EPS, rt.stream);
    launch_gemm_bf16_f32out(rt.sc_norm, m.gate_w, rt.moe_logits, T, ModelConfig::MOE_NUM_EXPERTS, D, rt.stream);
    launch_moe_router_topk(rt.moe_logits, m.router_biases, rt.moe_ids, rt.moe_w,
                           T, ModelConfig::MOE_NUM_EXPERTS, ModelConfig::MOE_TOPK, ModelConfig::MOE_ROUTED_SCALE, rt.stream);
    launch_gemm_bf16(rt.sc_norm, m.down_proj, rt.moe_lat_in, T, ModelConfig::MOE_LATENT_DIM, D, rt.stream);

    // DSA with BF16 KV
    const auto & ds = mtp.dsa;
    launch_rmsnorm_bf16(rt.mtp_res, mtp.attn_norm, rt.norm, T, D, ModelConfig::NORM_EPS, rt.stream);
    launch_gemm_fp8(rt.norm, ds.wq.q, ds.wq.e8m0, rt.dsa_q, T, ds.n_q_heads * 256, D, rt.stream);
    launch_gemm_fp8(rt.norm, ds.wk.q, ds.wk.e8m0, rt.dsa_k, T, 256, D, rt.stream);
    launch_gemm_fp8(rt.norm, ds.wv.q, ds.wv.e8m0, rt.dsa_v, T, 256, D, rt.stream);
    launch_dsa_kv_write_bf16(rt.dsa_k, rt.dsa_v, rt.mtp_kv_bf16, T, pos0, rt.stream);
    launch_gemm_bf16(rt.norm, ds.idx_wk, rt.idx_k, T, 128, D, rt.stream);
    launch_dsa_indexer_k_write(rt.idx_k, ds.idx_k_w, ds.idx_k_b, rt.mtp_idx_k, T, pos0, ModelConfig::DSA_IDX_NORM_EPS, rt.stream);
    launch_dsa_mqa_fwd_bf16(rt.dsa_q, rt.mtp_kv_bf16, nullptr, rt.dsa_o, T, ds.n_q_heads, pos0, ModelConfig::DSA_TOPK, rt.stream);
    launch_gemm_fp8(rt.dsa_o, ds.wo.q, ds.wo.e8m0, rt.partial, T, D, ds.n_q_heads * 256, rt.stream);
    launch_add_bf16(rt.mtp_res, rt.partial, rt.mtp_res, T * D, rt.stream);

    // FFN (Shared + Routed MoE)
    launch_rmsnorm_bf16(rt.mtp_res, mtp.ffn_norm, rt.norm, T, D, ModelConfig::NORM_EPS, rt.stream);
    launch_gemm_fp8(rt.norm, m.shared_w1.q, m.shared_w1.e8m0, rt.ffn_h, T, m.shared_hidden, D, rt.stream);
    launch_clamped_relu2_bf16(rt.ffn_h, T * m.shared_hidden, ModelConfig::CLAMP_RELU2_SCALE, rt.stream);
    launch_gemm_fp8(rt.ffn_h, m.shared_w2.q, m.shared_w2.e8m0, rt.partial, T, D, m.shared_hidden, rt.stream);

    launch_mxfp4_moe_gpu(rt.moe_lat_in, rt.moe_ids, rt.moe_w,
                         m.w1_vram, m.s1_vram, m.w2_vram, m.s2_vram,
                         rt.moe_h, rt.moe_lat_out,
                         T, ModelConfig::MOE_TOPK, ModelConfig::MOE_LATENT_DIM, m.vram_I_exp, rt.stream,
                         0, -1, rt.moe_grp_off, rt.moe_grp_tks, rt.moe_grp_y);
    launch_rmsnorm_bf16(rt.moe_lat_out, m.expert_norm, rt.moe_lat_nrm, T, ModelConfig::MOE_LATENT_DIM, ModelConfig::NORM_EPS, rt.stream);
    launch_gemm_bf16(rt.moe_lat_nrm, m.up_proj, rt.routed_out, T, D, ModelConfig::MOE_LATENT_DIM, rt.stream);
    launch_add_bf16(rt.partial, rt.routed_out, rt.partial, T * D, rt.stream);
    launch_add_bf16(rt.mtp_res, rt.partial, rt.mtp_res, T * D, rt.stream);
    launch_rmsnorm_bf16(rt.mtp_res, mtp.norm_out, rt.mtp_h_out, T, D, ModelConfig::NORM_EPS, rt.stream);
}

void Engine::run_mtp_dual(const int32_t * tokens, const uint16_t * h_in_dev[2], int T, int pos0,
                          bool compute_greedy, int32_t * out_greedy_id) {
    constexpr int D = ModelConfig::DIM;
    const uint16_t * emb_table = weights_->tok_embeddings_host();
    for (int t = 0; t < T; ++t) {
        int32_t tid = tokens[t];
        if (tid < 0 || tid >= ModelConfig::VOCAB_SIZE) tid = 0;
        std::memcpy(h_emb_stage_ + static_cast<size_t>(t) * D,
                    emb_table + static_cast<size_t>(tid) * D,
                    D * sizeof(uint16_t));
    }

    const uint32_t seq_attn = ++ar_seq_;
    const uint32_t seq_lat  = ++ar_seq_;
    const uint32_t seq_sh   = ++ar_seq_;
    const int slot_attn = seq_attn & (kArRingSlots - 1);
    const int slot_lat  = seq_lat  & (kArRingSlots - 1);
    const int slot_sh   = seq_sh   & (kArRingSlots - 1);
    const int total_kv  = pos0 + T;

    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        auto & rt = rt_[d];
        const auto & mtp = weights_->mtp(d);
        const int peer = 1 - d;

        HIP_CHECK(hipMemcpyAsync(rt.emb, h_emb_stage_, static_cast<size_t>(T) * D * 2, hipMemcpyHostToDevice, rt.stream));
        for (int t = 0; t < T; ++t) {
            launch_rmsnorm_bf16(rt.emb      + static_cast<size_t>(t) * D, mtp.norm_e, rt.mtp_eh + static_cast<size_t>(t) * 2 * D,     1, D, ModelConfig::NORM_EPS, rt.stream);
            launch_rmsnorm_bf16(h_in_dev[d] + static_cast<size_t>(t) * D, mtp.norm_h, rt.mtp_eh + static_cast<size_t>(t) * 2 * D + D, 1, D, ModelConfig::NORM_EPS, rt.stream);
        }
        launch_gemm_fp8(rt.mtp_eh, mtp.mtp_linear.q, mtp.mtp_linear.e8m0, rt.mtp_res, T, D, 2 * D, rt.stream);

        // Shortcut MoE prologue BEFORE Attention
        const auto & m = mtp.moe;
        launch_rmsnorm_bf16(rt.mtp_res, m.sc_pre_norm, rt.sc_norm, T, D, ModelConfig::NORM_EPS, rt.stream);
        launch_gemm_bf16_f32out(rt.sc_norm, m.gate_w, rt.moe_logits, T, ModelConfig::MOE_NUM_EXPERTS, D, rt.stream);
        launch_moe_router_topk(rt.moe_logits, m.router_biases, rt.moe_ids, rt.moe_w,
                               T, ModelConfig::MOE_NUM_EXPERTS, ModelConfig::MOE_TOPK, ModelConfig::MOE_ROUTED_SCALE, rt.stream);
        if (m.down_proj_fp8.q) launch_gemm_fp8(rt.sc_norm, m.down_proj_fp8.q, m.down_proj_fp8.e8m0, rt.moe_lat_in, T, ModelConfig::MOE_LATENT_DIM, D, rt.stream);
        else                   launch_gemm_bf16(rt.sc_norm, m.down_proj, rt.moe_lat_in, T, ModelConfig::MOE_LATENT_DIM, D, rt.stream);

        // DSA with BF16 KV
        const auto & ds = mtp.dsa;
        const int QH = ds.n_q_heads;
        launch_rmsnorm_bf16(rt.mtp_res, mtp.attn_norm, rt.norm, T, D, ModelConfig::NORM_EPS, rt.stream);
        launch_gemm_fp8(rt.norm, ds.wq.q, ds.wq.e8m0, rt.dsa_q, T, QH * 256, D, rt.stream);
        launch_gemm_fp8(rt.norm, ds.wk.q, ds.wk.e8m0, rt.dsa_k, T, 256,      D, rt.stream);
        launch_gemm_fp8(rt.norm, ds.wv.q, ds.wv.e8m0, rt.dsa_v, T, 256,      D, rt.stream);
        launch_dsa_kv_write_bf16(rt.dsa_k, rt.dsa_v, rt.mtp_kv_bf16, T, pos0, rt.stream);
        launch_gemm_bf16(rt.norm, ds.idx_wk, rt.idx_k, T, 128, D, rt.stream);
        launch_dsa_indexer_k_write(rt.idx_k, ds.idx_k_w, ds.idx_k_b, rt.mtp_idx_k, T, pos0, ModelConfig::DSA_IDX_NORM_EPS, rt.stream);

        const int32_t * topk_ptr = nullptr;
        if (total_kv > ModelConfig::DSA_TOPK) {
            launch_layernorm_bf16(rt.norm, ds.idx_q_in_w, ds.idx_q_in_b, rt.idx_qin, T, D, ModelConfig::DSA_IDX_NORM_EPS, rt.stream);
            launch_gemm_fp8(rt.idx_qin, ds.idx_wq_b.q, ds.idx_wq_b.e8m0, rt.idx_q, T, 512, D, rt.stream);
            launch_gemm_bf16(rt.norm, ds.idx_wproj, rt.idx_w, T, 4, D, rt.stream);
            launch_dsa_indexer_scores(rt.idx_q, rt.idx_w, rt.mtp_idx_k, rt.idx_scores, T, pos0, total_kv, rt.stream);
            launch_dsa_indexer_topk(rt.idx_scores, rt.idx_topk, T, pos0, total_kv, ModelConfig::DSA_TOPK, rt.stream);
            topk_ptr = rt.idx_topk;
        }
        launch_dsa_mqa_fwd_bf16(rt.dsa_q, rt.mtp_kv_bf16, topk_ptr, rt.dsa_o, T, QH, pos0, ModelConfig::DSA_TOPK, rt.stream);
        launch_gemm_fp8(rt.dsa_o, ds.wo.q, ds.wo.e8m0, rt.partial, T, D, QH * 256, rt.stream);

        launch_ar_bf16(rt.partial, ar_buf_[d][slot_attn], ar_buf_[peer][slot_attn], ar_flag_[d], ar_flag_[peer],
                       seq_attn, d, rt.routed_out, T * D, rt.stream);
        launch_add_bf16(rt.mtp_res, rt.routed_out, rt.mtp_res, T * D, rt.stream);

        // FFN (Shared 2560:1536 + Routed VRAM TP 1920:2176)
        launch_rmsnorm_bf16(rt.mtp_res, mtp.ffn_norm, rt.norm, T, D, ModelConfig::NORM_EPS, rt.stream);
        launch_gemm_fp8_clamp_relu2(rt.norm, m.shared_w1.q, m.shared_w1.e8m0, rt.ffn_h, T, m.shared_hidden, D, rt.stream);
        launch_gemm_fp8(rt.ffn_h, m.shared_w2.q, m.shared_w2.e8m0, rt.partial, T, D, m.shared_hidden, rt.stream);

        launch_mxfp4_moe_gpu(rt.moe_lat_in, rt.moe_ids, rt.moe_w,
                             m.w1_vram, m.s1_vram, m.w2_vram, m.s2_vram,
                             rt.moe_h, rt.moe_lat_p,
                             T, ModelConfig::MOE_TOPK, ModelConfig::MOE_LATENT_DIM, m.vram_I_exp, rt.stream,
                             0, -1, rt.moe_grp_off, rt.moe_grp_tks, rt.moe_grp_y);
        launch_ar_bf16(rt.moe_lat_p, ar_buf_[d][slot_lat], ar_buf_[peer][slot_lat], ar_flag_[d], ar_flag_[peer],
                       seq_lat, d, rt.moe_lat_out, T * ModelConfig::MOE_LATENT_DIM, rt.stream);
        launch_rmsnorm_bf16(rt.moe_lat_out, m.expert_norm, rt.moe_lat_nrm, T, ModelConfig::MOE_LATENT_DIM, ModelConfig::NORM_EPS, rt.stream);
        if (m.up_proj_fp8.q) launch_gemm_fp8(rt.moe_lat_nrm, m.up_proj_fp8.q, m.up_proj_fp8.e8m0, rt.routed_out, T, D, ModelConfig::MOE_LATENT_DIM, rt.stream);
        else                 launch_gemm_bf16(rt.moe_lat_nrm, m.up_proj, rt.routed_out, T, D, ModelConfig::MOE_LATENT_DIM, rt.stream);

        launch_ar_bf16(rt.partial, ar_buf_[d][slot_sh], ar_buf_[peer][slot_sh], ar_flag_[d], ar_flag_[peer],
                       seq_sh, d, rt.norm, T * D, rt.stream);
        launch_add_bf16(rt.norm, rt.routed_out, rt.norm, T * D, rt.stream);
        launch_add_bf16(rt.mtp_res, rt.norm, rt.mtp_res, T * D, rt.stream);
        launch_rmsnorm_bf16(rt.mtp_res, mtp.norm_out, rt.mtp_h_out, T, D, ModelConfig::NORM_EPS, rt.stream);

        if (compute_greedy && out_greedy_id) {
            const uint16_t * last_h = rt.mtp_h_out + static_cast<size_t>(T - 1) * D;
            if (weights_->lm_head_is_fp8()) {
                const auto & lw = weights_->lm_head_fp8(d);
                launch_gemm_fp8_f32out(last_h, lw.q, lw.e8m0, rt.logits, 1, lw.N, D, rt.stream);
            } else {
                launch_gemm_bf16_f32out(last_h, weights_->lm_head_w(d), rt.logits, 1, weights_->lm_head_rows(d), D, rt.stream);
            }
            launch_local_argmax_f32(rt.logits, weights_->lm_head_rows(d), weights_->lm_head_off(d), rt.argmax, rt.stream);
            HIP_CHECK(hipMemcpyAsync(h_argmax_[d], rt.argmax, sizeof(ArgmaxResult), hipMemcpyDeviceToHost, rt.stream));
        }
    }

    if (compute_greedy && out_greedy_id) {
        for (int d = 0; d < 2; ++d) {
            HIP_CHECK(hipSetDevice(d));
            HIP_CHECK(hipStreamSynchronize(rt_[d].stream));
        }
        const auto & a0 = *h_argmax_[0];
        const auto & a1 = *h_argmax_[1];
        *out_greedy_id = (a0.val >= a1.val) ? a0.id : a1.id;
    }
}

void Engine::rollback_gdp_to_slot(int slot) {
    if (slot < 0 || slot >= 4) return;
    const auto & plan = weights_->plan();
    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        auto & rt = rt_[d];
        const int gdp_h = plan.gdp_heads[d];
        const size_t s_bytes = static_cast<size_t>(gdp_h) * 64 * 128 * 4;
        const size_t c_bytes = static_cast<size_t>(gdp_h) * 704 * 3 * 2;
        for (int g = 0; g < ModelConfig::N_GDP_LAYERS; ++g) {
            if (!rt.gdp_S[g] || !rt.gdp_S_snap[g]) continue;
            HIP_CHECK(hipMemcpyAsync(rt.gdp_S[g],    rt.gdp_S_snap[g]    + static_cast<size_t>(slot) * gdp_h * 64 * 128, s_bytes, hipMemcpyDeviceToDevice, rt.stream));
            HIP_CHECK(hipMemcpyAsync(rt.gdp_conv[g], rt.gdp_conv_snap[g] + static_cast<size_t>(slot) * gdp_h * 704 * 3,  c_bytes, hipMemcpyDeviceToDevice, rt.stream));
        }
    }
}

int Engine::mtp_step_greedy(int32_t & cur_tok, int32_t * out_tokens, int max_out,
                            int & out_drafted, int & out_accepted) {
    out_drafted = 0;
    out_accepted = 0;
    if (!has_mtp() || !dual_gpu_ || max_out <= 0) return 0;

    const int n_draft = std::min(ModelConfig::MTP_DEPTH, max_out - 1);
    if (cur_pos_ + n_draft + 1 > max_ctx_) return 0;

    // 1. Draft up to 3 tokens on VRAM-resident mtp_layers.0 (ZERO Host RAM reads!)
    int32_t verify_toks[4];
    verify_toks[0] = cur_tok;
    const int base_pos     = cur_pos_;
    const int base_mtp_pos = mtp_pos_;

    if (n_draft > 0) {
        // Step 0: (cur_tok, main_h_cur) at pos = base_mtp_pos -> draft_1
        const uint16_t * h_src0[2] = {rt_[0].main_h_cur, rt_[1].main_h_cur};
        int32_t d_tok = 0;
        run_mtp_dual(&verify_toks[0], h_src0, 1, base_mtp_pos, true, &d_tok);
        verify_toks[1] = d_tok;

        // Steps 1..n_draft-1: (draft_i, mtp_h_out) at pos = base_mtp_pos + i -> draft_{i+1}
        const uint16_t * h_src_mtp[2] = {rt_[0].mtp_h_out, rt_[1].mtp_h_out};
        for (int i = 1; i < n_draft; ++i) {
            run_mtp_dual(&verify_toks[i], h_src_mtp, 1, base_mtp_pos + i, true, &d_tok);
            verify_toks[i + 1] = d_tok;
        }
    }
    out_drafted = n_draft;

    // 2. Verify T = n_draft + 1 tokens in ONE main-model forward pass (saving 4-slot GDP state snapshots!)
    const int T = n_draft + 1;
    constexpr int D = ModelConfig::DIM;
    const uint16_t * emb_table = weights_->tok_embeddings_host();
    for (int t = 0; t < T; ++t) {
        int32_t tid = verify_toks[t];
        if (tid < 0 || tid >= ModelConfig::VOCAB_SIZE) tid = 0;
        std::memcpy(h_emb_stage_ + static_cast<size_t>(t) * D,
                    emb_table + static_cast<size_t>(tid) * D,
                    D * sizeof(uint16_t));
    }
    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipMemcpyAsync(rt_[d].emb, h_emb_stage_, static_cast<size_t>(T) * D * 2, hipMemcpyHostToDevice, rt_[d].stream));
        launch_wide_init_streams(rt_[d].emb, rt_[d].streams, T, D, rt_[d].stream);
    }

    capture_gdp_snaps_ = true;
    for (int b = 0; b < static_cast<int>(weights_->blocks().size()); ++b) {
        run_block_dual(b, T, base_pos);
    }
    capture_gdp_snaps_ = false;

    // Compute final normed h for all T tokens into main_h_cur[0..T-1] + batched LM head + T argmaxes!
    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        auto & rt = rt_[d];
        launch_wide_read_rmsnorm(rt.streams, weights_->readout_factors(), weights_->final_norm_w(d),
                                 rt.main_h_cur, T, D, ModelConfig::NORM_EPS, rt.stream);
        if (weights_->lm_head_is_fp8()) {
            const auto & lw = weights_->lm_head_fp8(d);
            launch_gemm_fp8_f32out(rt.main_h_cur, lw.q, lw.e8m0, rt.logits, T, lw.N, D, rt.stream);
        } else {
            launch_gemm_bf16_f32out(rt.main_h_cur, weights_->lm_head_w(d), rt.logits,
                                    T, weights_->lm_head_rows(d), D, rt.stream);
        }
        for (int t = 0; t < T; ++t) {
            launch_local_argmax_f32(rt.logits + static_cast<size_t>(t) * weights_->lm_head_rows(d),
                                    weights_->lm_head_rows(d), weights_->lm_head_off(d),
                                    rt.argmax + t, rt.stream);
        }
        HIP_CHECK(hipMemcpyAsync(h_argmax_[d], rt.argmax, sizeof(ArgmaxResult) * T, hipMemcpyDeviceToHost, rt.stream));
    }
    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipStreamSynchronize(rt_[d].stream));
    }

    int32_t target_toks[4];
    for (int t = 0; t < T; ++t) {
        const auto & a0 = h_argmax_[0][t];
        const auto & a1 = h_argmax_[1][t];
        target_toks[t] = (a0.val >= a1.val) ? a0.id : a1.id;
    }

    // 3. Accept prefix of exact greedy matches
    int k_acc = 0;
    while (k_acc < n_draft && verify_toks[k_acc + 1] == target_toks[k_acc]) {
        out_tokens[k_acc] = verify_toks[k_acc + 1];
        ++k_acc;
    }
    // Emit bonus / corrected token at position k_acc
    out_tokens[k_acc] = target_toks[k_acc];
    out_accepted = k_acc;
    const int n_emitted = k_acc + 1;

    // 4. Rollback main model GDP state & cur_pos_ if not all draft tokens were accepted
    if (k_acc < n_draft) {
        rollback_gdp_to_slot(k_acc);
    }
    cur_pos_ = base_pos + n_emitted;

    // 5. Sync MTP KV cache: base_mtp_pos already has exact (cur_tok, prev_h);
    //    if k_acc > 0, feed exact (accepted_toks[0..k_acc-1], main_h_cur[0..k_acc-1]) into MTP KV!
    if (k_acc > 0) {
        const uint16_t * h_acc[2] = {rt_[0].main_h_cur, rt_[1].main_h_cur};
        run_mtp_dual(out_tokens, h_acc, k_acc, base_mtp_pos + 1, false, nullptr);
    }
    mtp_pos_ = base_mtp_pos + n_emitted;

    // 6. Save exact main_h_cur[k_acc] into slot 0 of main_h_cur for next round's draft step 0!
    if (k_acc > 0) {
        for (int d = 0; d < 2; ++d) {
            HIP_CHECK(hipSetDevice(d));
            HIP_CHECK(hipMemcpyAsync(rt_[d].main_h_cur,
                                     rt_[d].main_h_cur + static_cast<size_t>(k_acc) * D,
                                     D * sizeof(uint16_t), hipMemcpyDeviceToDevice, rt_[d].stream));
        }
    }
    cur_tok = target_toks[k_acc];
    return n_emitted;
}

bool Engine::forward_tokens(const int32_t * tokens, int T, float * out_logits, int32_t * out_greedy_id) {
    if (T <= 0 || T > max_batch_ || cur_pos_ + T > max_ctx_) return false;
    constexpr int D = ModelConfig::DIM;

    const bool do_prof = (profile_ && T == 1 && dual_gpu_);
    using clk = std::chrono::steady_clock;
    auto t0 = do_prof ? clk::now() : clk::time_point{};

    const uint16_t * emb_table = weights_->tok_embeddings_host();
    for (int t = 0; t < T; ++t) {
        int32_t tid = tokens[t];
        if (tid < 0 || tid >= ModelConfig::VOCAB_SIZE) tid = 0;
        std::memcpy(h_emb_stage_ + static_cast<size_t>(t) * D,
                    emb_table + static_cast<size_t>(tid) * D,
                    D * sizeof(uint16_t));
    }

    const int n_devs = dual_gpu_ ? 2 : 1;
    for (int d = 0; d < n_devs; ++d) {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipMemcpyAsync(rt_[d].emb, h_emb_stage_, static_cast<size_t>(T) * D * 2, hipMemcpyHostToDevice, rt_[d].stream));
        launch_wide_init_streams(rt_[d].emb, rt_[d].streams, T, D, rt_[d].stream);
    }
    if (do_prof) {
        prof_.emb_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    }

    int b_start = 0;
    if (dual_gpu_ && T == 1 && use_hip_graphs_ && !collect_routing_stats_ && vram_prefix_end_ > 0) {
        const bool use_idx = (cur_pos_ >= ModelConfig::DSA_TOPK);
        if (use_idx && !vram_graph_hi_ready_) {
            capture_vram_prefix_graphs(true);
        } else if (!use_idx && !vram_graph_ready_) {
            capture_vram_prefix_graphs(false);
        }
        auto t_vg = do_prof ? clk::now() : clk::time_point{};
        // Align ar_seq_ to multiple of 4 so (ar_seq_base + local_seq) & 3 == local_seq & 3 always!
        ar_seq_ = (ar_seq_ + 3u) & ~3u;
        h_step_params_->pos0        = cur_pos_;
        h_step_params_->ar_seq_base = ar_seq_;
        ar_seq_ += use_idx ? vram_prefix_hi_ar_cnt_ : vram_prefix_ar_cnt_;

        hipGraphExec_t g1 = use_idx ? vram_graph_hi_exec_[1] : vram_graph_exec_[1];
        hipGraphExec_t g0 = use_idx ? vram_graph_hi_exec_[0] : vram_graph_exec_[0];
        HIP_CHECK(hipSetDevice(1));
        HIP_CHECK(hipMemcpyAsync(d_step_params_[1], h_step_params_, sizeof(GraphStepParams), hipMemcpyHostToDevice, rt_[1].stream));
        HIP_CHECK(hipGraphLaunch(g1, rt_[1].stream));
        HIP_CHECK(hipSetDevice(0));
        HIP_CHECK(hipMemcpyAsync(d_step_params_[0], h_step_params_, sizeof(GraphStepParams), hipMemcpyHostToDevice, rt_[0].stream));
        HIP_CHECK(hipGraphLaunch(g0, rt_[0].stream));
        if (do_prof) {
            prof_.vram_blk_ms += std::chrono::duration<double, std::milli>(clk::now() - t_vg).count();
        }
        b_start = vram_prefix_end_;
    }

    for (int b = b_start; b < static_cast<int>(weights_->blocks().size()); ++b) {
        if (dual_gpu_) run_block_dual(b, T, cur_pos_);
        else           run_block_single(b, T, cur_pos_);
    }
    cur_pos_ += T;

    auto t_lm = do_prof ? clk::now() : clk::time_point{};
    // Distributed LM Head (163840 : 98304) — skip entirely on intermediate prefill chunks!
    const int prev_pos = cur_pos_ - T;
    const bool need_lm_head = (out_logits != nullptr) || (out_greedy_id != nullptr) || (has_mtp() && dual_gpu_);
    if (need_lm_head) {
        for (int d = 0; d < n_devs; ++d) {
            HIP_CHECK(hipSetDevice(d));
            auto & rt = rt_[d];
            if (has_mtp() && dual_gpu_) {
                launch_wide_read_rmsnorm(rt.streams, weights_->readout_factors(), weights_->final_norm_w(d),
                                         rt.norm, T, D, ModelConfig::NORM_EPS, rt.stream);
                const uint16_t * last_h = rt.norm + static_cast<size_t>(T - 1) * D;
                if (weights_->lm_head_is_fp8()) {
                    const auto & lw = weights_->lm_head_fp8(d);
                    launch_gemm_fp8_f32out(last_h, lw.q, lw.e8m0, rt.logits, 1, lw.N, D, rt.stream);
                } else {
                    launch_gemm_bf16_f32out(last_h, weights_->lm_head_w(d), rt.logits,
                                            1, weights_->lm_head_rows(d), D, rt.stream);
                }
            } else {
                const uint16_t * last_stream = rt.streams + static_cast<size_t>(T - 1) * 3 * D;
                launch_wide_read_rmsnorm(last_stream, weights_->readout_factors(), weights_->final_norm_w(d),
                                         rt.norm, 1, D, ModelConfig::NORM_EPS, rt.stream);
                if (weights_->lm_head_is_fp8()) {
                    const auto & lw = weights_->lm_head_fp8(d);
                    launch_gemm_fp8_f32out(rt.norm, lw.q, lw.e8m0, rt.logits, 1, lw.N, D, rt.stream);
                } else {
                    launch_gemm_bf16_f32out(rt.norm, weights_->lm_head_w(d), rt.logits,
                                            1, weights_->lm_head_rows(d), D, rt.stream);
                }
            }
            if (out_logits) {
                HIP_CHECK(hipMemcpyAsync(out_logits + weights_->lm_head_off(d), rt.logits,
                                         static_cast<size_t>(weights_->lm_head_rows(d)) * sizeof(float),
                                         hipMemcpyDeviceToHost, rt.stream));
            } else if (out_greedy_id) {
                launch_local_argmax_f32(rt.logits, weights_->lm_head_rows(d), weights_->lm_head_off(d), rt.argmax, rt.stream);
                HIP_CHECK(hipMemcpyAsync(h_argmax_[d], rt.argmax, sizeof(ArgmaxResult), hipMemcpyDeviceToHost, rt.stream));
            }
        }
    }

    // Keep MTP KV cache aligned across prefill chunks when MTP is loaded.
    // Stage rt.norm[0..T-1] into rt.streams (unused after final readout and untouched by run_mtp_dual)
    // because run_mtp_dual overwrites rt.norm[0..T_mtp-1], which would otherwise clobber row 0
    // (needed by the T > 1 alignment call) and row T-1 when T == 1 (needed by main_h_cur).
    if (has_mtp() && dual_gpu_) {
        for (int d = 0; d < 2; ++d) {
            HIP_CHECK(hipSetDevice(d));
            HIP_CHECK(hipMemcpyAsync(rt_[d].streams, rt_[d].norm,
                                     static_cast<size_t>(T) * D * sizeof(uint16_t),
                                     hipMemcpyDeviceToDevice, rt_[d].stream));
        }
        if (prev_pos > 0 && mtp_pos_ < prev_pos) {
            // Pair tokens[0] with previous chunk's last hidden state (main_h_cur)
            const uint16_t * h_prev[2] = {rt_[0].main_h_cur, rt_[1].main_h_cur};
            run_mtp_dual(tokens, h_prev, 1, mtp_pos_, false, nullptr);
            ++mtp_pos_;
        }
        if (T > 1) {
            const uint16_t * h_chunk[2] = {rt_[0].streams, rt_[1].streams};
            run_mtp_dual(tokens + 1, h_chunk, T - 1, mtp_pos_, false, nullptr);
            mtp_pos_ += (T - 1);
        }
        for (int d = 0; d < 2; ++d) {
            HIP_CHECK(hipSetDevice(d));
            HIP_CHECK(hipMemcpyAsync(rt_[d].main_h_cur,
                                     rt_[d].streams + static_cast<size_t>(T - 1) * D,
                                     D * sizeof(uint16_t), hipMemcpyDeviceToDevice, rt_[d].stream));
        }
    }

    for (int d = 0; d < n_devs; ++d) {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipStreamSynchronize(rt_[d].stream));
    }
    if (do_prof) {
        prof_.lm_head_ms += std::chrono::duration<double, std::milli>(clk::now() - t_lm).count();
        prof_.steps += 1;
    } else if (profile_ && T >= 16 && dual_gpu_) {
        prof_.pp_chunks += 1;
        prof_.pp_tokens += T;
    }

    if (!out_logits && out_greedy_id) {
        if (!dual_gpu_) {
            *out_greedy_id = h_argmax_[0]->id;
        } else {
            const auto & a0 = *h_argmax_[0];
            const auto & a1 = *h_argmax_[1];
            *out_greedy_id = (a0.val >= a1.val) ? a0.id : a1.id;
        }
    }
    return true;
}

bool Engine::forward_tokens_sample(const int32_t * tokens, int T,
                                   const SamplingParams & sp, uint64_t & rng_state,
                                   int32_t & out_id) {
    if (sp.temperature <= 0.0f) {
        return forward_tokens(tokens, T, nullptr, &out_id);
    }

    // Run forward pass + distributed local argmax (computes rt_[d].logits and global max with 16 B D2H!)
    int32_t greedy_id = 0;
    if (!forward_tokens(tokens, T, nullptr, &greedy_id)) return false;

    const int n_devs = dual_gpu_ ? 2 : 1;
    const float max_logit = dual_gpu_
        ? std::max(h_argmax_[0]->val, h_argmax_[1]->val)
        : h_argmax_[0]->val;

    if (sp.min_p > 0.0f) {
        const float min_thresh = max_logit + sp.temperature * std::log(sp.min_p);
        for (int d = 0; d < n_devs; ++d) {
            HIP_CHECK(hipSetDevice(d));
            auto & rt = rt_[d];
            launch_filter_logits_f32(rt.logits, weights_->lm_head_rows(d), weights_->lm_head_off(d),
                                     min_thresh, rt.cand_buf, kMaxSampleCands, rt.cand_cnt, rt.stream);
            HIP_CHECK(hipMemcpyAsync(h_cand_cnt_[d], rt.cand_cnt, sizeof(int32_t), hipMemcpyDeviceToHost, rt.stream));
        }
        for (int d = 0; d < n_devs; ++d) {
            HIP_CHECK(hipSetDevice(d));
            HIP_CHECK(hipStreamSynchronize(rt_[d].stream));
        }

        bool overflow = false;
        int total_cands = 0;
        for (int d = 0; d < n_devs; ++d) {
            int cnt = *h_cand_cnt_[d];
            if (cnt > kMaxSampleCands) { overflow = true; break; }
            total_cands += cnt;
        }
        if (!overflow && total_cands > 0) {
            for (int d = 0; d < n_devs; ++d) {
                int cnt = *h_cand_cnt_[d];
                if (cnt > 0) {
                    HIP_CHECK(hipSetDevice(d));
                    HIP_CHECK(hipMemcpyAsync(h_cand_buf_[d], rt_[d].cand_buf,
                                             static_cast<size_t>(cnt) * sizeof(ArgmaxResult),
                                             hipMemcpyDeviceToHost, rt_[d].stream));
                }
            }
            for (int d = 0; d < n_devs; ++d) {
                if (*h_cand_cnt_[d] > 0) {
                    HIP_CHECK(hipSetDevice(d));
                    HIP_CHECK(hipStreamSynchronize(rt_[d].stream));
                }
            }

            struct Cand { int32_t id; float prob; };
            std::vector<Cand> cands;
            cands.reserve(static_cast<size_t>(total_cands));
            const float inv_t = 1.0f / sp.temperature;
            for (int d = 0; d < n_devs; ++d) {
                int cnt = *h_cand_cnt_[d];
                for (int i = 0; i < cnt; ++i) {
                    cands.push_back({h_cand_buf_[d][i].id, std::exp((h_cand_buf_[d][i].val - max_logit) * inv_t)});
                }
            }
            // Sort by token ID so summation order matches CPU sample_token deterministically
            std::sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) { return a.id < b.id; });
            double sum_p = 0.0;
            for (const auto & c : cands) sum_p += c.prob;

            if (sp.top_p < 1.0f && cands.size() > 1) {
                std::sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) { return a.prob > b.prob; });
                double cum = 0.0;
                size_t keep = 0;
                for (; keep < cands.size(); ++keep) {
                    cum += cands[keep].prob / sum_p;
                    if (cum >= sp.top_p) { ++keep; break; }
                }
                cands.resize(std::max<size_t>(1, keep));
                sum_p = 0.0;
                for (const auto & c : cands) sum_p += c.prob;
            }

            rng_state ^= rng_state >> 12;
            rng_state ^= rng_state << 25;
            rng_state ^= rng_state >> 27;
            double r = static_cast<double>((rng_state * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
            double target = r * sum_p;
            double acc = 0.0;
            for (const auto & c : cands) {
                acc += c.prob;
                if (acc >= target) { out_id = c.id; return true; }
            }
            out_id = cands.back().id;
            return true;
        }
    }

    // Fallback when min_p == 0 or candidate count exceeds kMaxSampleCands: copy full logits to CPU
    std::vector<float> full_logits(ModelConfig::VOCAB_SIZE);
    for (int d = 0; d < n_devs; ++d) {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipMemcpyAsync(full_logits.data() + weights_->lm_head_off(d), rt_[d].logits,
                                 static_cast<size_t>(weights_->lm_head_rows(d)) * sizeof(float),
                                 hipMemcpyDeviceToHost, rt_[d].stream));
    }
    for (int d = 0; d < n_devs; ++d) {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipStreamSynchronize(rt_[d].stream));
    }
    out_id = sample_token(full_logits.data(), ModelConfig::VOCAB_SIZE, sp, rng_state);
    return true;
}

int32_t Engine::sample_token(const float * logits, int vocab_size,
                             const SamplingParams & sp, uint64_t & rng_state) {
    if (sp.temperature <= 0.0f) {
        int32_t best_id = 0;
        float best_val = logits[0];
        for (int i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_val) { best_val = logits[i]; best_id = i; }
        }
        return best_id;
    }

    float max_logit = logits[0];
    for (int i = 1; i < vocab_size; ++i) {
        if (logits[i] > max_logit) max_logit = logits[i];
    }

    const float inv_t = 1.0f / sp.temperature;
    const float min_logit_thresh = (sp.min_p > 0.0f) ? (max_logit + sp.temperature * std::log(sp.min_p)) : -1e30f;

    struct Cand { int32_t id; float prob; };
    std::vector<Cand> cands;
    cands.reserve(256);
    double sum_p = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
        if (logits[i] >= min_logit_thresh) {
            float p = std::exp((logits[i] - max_logit) * inv_t);
            cands.push_back({i, p});
            sum_p += p;
        }
    }
    if (cands.empty()) return 0;

    if (sp.top_p < 1.0f && cands.size() > 1) {
        std::sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) { return a.prob > b.prob; });
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < cands.size(); ++keep) {
            cum += cands[keep].prob / sum_p;
            if (cum >= sp.top_p) { ++keep; break; }
        }
        cands.resize(std::max<size_t>(1, keep));
        sum_p = 0.0;
        for (const auto & c : cands) sum_p += c.prob;
    }

    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    double r = static_cast<double>((rng_state * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
    double target = r * sum_p;
    double acc = 0.0;
    for (const auto & c : cands) {
        acc += c.prob;
        if (acc >= target) return c.id;
    }
    return cands.back().id;
}

namespace {

bool read_f32_file(const std::string & path, std::vector<float> & out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    out.resize(sz / sizeof(float));
    ifs.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(sz));
    return true;
}

bool read_i32_file(const std::string & path, std::vector<int32_t> & out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    out.resize(sz / sizeof(int32_t));
    ifs.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(sz));
    return true;
}

void compare_bf16_vs_f32(const char * label, const std::vector<uint16_t> & got_bf16,
                         const std::vector<float> & ref_f32, double & out_rel_err, double & out_cos) {
    double sq_err = 0.0, sq_ref = 0.0, sq_got = 0.0, dot = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref_f32.size(); ++i) {
        double g = bf16_to_f32(got_bf16[i]);
        double r = ref_f32[i];
        double d = g - r;
        sq_err += d * d;
        sq_ref += r * r;
        sq_got += g * g;
        dot    += g * r;
        max_abs = std::max(max_abs, static_cast<float>(std::fabs(d)));
    }
    out_rel_err = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
    out_cos     = dot / std::sqrt(std::max(sq_ref * sq_got, 1e-24));
    std::printf("  %-24s | rel_rmse=%.6f | cos=%.7f | max_abs=%.5f\n", label, out_rel_err, out_cos, max_abs);
}

} // namespace

bool Engine::verify_golden(const std::string & golden_dir) {
    std::printf("=== Single-Layer Golden Verification ===\n");
    std::vector<int32_t> token_ids, ref_l5_topk;
    std::vector<float> ref_streams_l1, ref_streams_l5;
    if (!read_i32_file(golden_dir + "/token_ids.i32", token_ids) ||
        !read_f32_file(golden_dir + "/streams_after_l1.f32", ref_streams_l1) ||
        !read_f32_file(golden_dir + "/streams_after_l5.f32", ref_streams_l5) ||
        !read_i32_file(golden_dir + "/l5_topk_ids.i32", ref_l5_topk)) {
        std::fprintf(stderr, "FAIL: missing golden files in %s\n", golden_dir.c_str());
        return false;
    }

    const int T = static_cast<int>(token_ids.size());
    constexpr int D = ModelConfig::DIM;
    reset_state();

    const uint16_t * emb_table = weights_->tok_embeddings_host();
    for (int t = 0; t < T; ++t) {
        std::memcpy(h_emb_stage_ + static_cast<size_t>(t) * D,
                    emb_table + static_cast<size_t>(token_ids[t]) * D,
                    D * sizeof(uint16_t));
    }
    HIP_CHECK(hipSetDevice(0));
    HIP_CHECK(hipMemcpy(rt_[0].emb, h_emb_stage_, static_cast<size_t>(T) * D * 2, hipMemcpyHostToDevice));
    launch_wide_init_streams(rt_[0].emb, rt_[0].streams, T, D, rt_[0].stream);

    run_block_single(0, T, 0);
    HIP_CHECK(hipStreamSynchronize(rt_[0].stream));
    std::vector<uint16_t> got_l1(static_cast<size_t>(T) * 3 * D);
    HIP_CHECK(hipMemcpy(got_l1.data(), rt_[0].streams, got_l1.size() * 2, hipMemcpyDeviceToHost));
    double rel_l1 = 0, cos_l1 = 0;
    compare_bf16_vs_f32("Block 0 (L0 GDP+L1 FFN)", got_l1, ref_streams_l1, rel_l1, cos_l1);

    run_block_single(3, T, 0);
    HIP_CHECK(hipStreamSynchronize(rt_[0].stream));
    std::vector<int32_t> got_topk(static_cast<size_t>(T) * 10);
    HIP_CHECK(hipMemcpy(got_topk.data(), rt_[0].moe_ids, got_topk.size() * 4, hipMemcpyDeviceToHost));
    int topk_matches = 0;
    for (size_t i = 0; i < got_topk.size(); ++i) if (got_topk[i] == ref_l5_topk[i]) ++topk_matches;
    std::printf("  %-24s | topk_ids exact match: %d/%zu\n", "Block 3 (L5 Router)", topk_matches, got_topk.size());

    std::vector<uint16_t> got_l5(static_cast<size_t>(T) * 3 * D);
    HIP_CHECK(hipMemcpy(got_l5.data(), rt_[0].streams, got_l5.size() * 2, hipMemcpyDeviceToHost));
    double rel_l5 = 0, cos_l5 = 0;
    compare_bf16_vs_f32("Block 3 (L5 DSA+MoE GPU)", got_l5, ref_streams_l5, rel_l5, cos_l5);

    // Also verify 4-row unrolled AVX2 CpuMoePool vs GPU MoE!
    const auto & m0 = weights_->blocks()[3].moe[0];
    std::vector<uint16_t> h_lat_in(static_cast<size_t>(T) * ModelConfig::MOE_LATENT_DIM);
    std::vector<uint16_t> h_lat_gpu(static_cast<size_t>(T) * ModelConfig::MOE_LATENT_DIM);
    std::vector<uint16_t> h_lat_cpu(static_cast<size_t>(T) * ModelConfig::MOE_LATENT_DIM);
    std::vector<float>    h_w(static_cast<size_t>(T) * 10);
    HIP_CHECK(hipMemcpy(h_lat_in.data(),  rt_[0].moe_lat_in,  h_lat_in.size() * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_lat_gpu.data(), rt_[0].moe_lat_out, h_lat_gpu.size() * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_w.data(),       rt_[0].moe_w,       h_w.size() * 4, hipMemcpyDeviceToHost));

    constexpr size_t w1_bytes = 512ull * 4096 * 384;
    constexpr size_t s1_bytes = 512ull * 4096 * 24;
    constexpr size_t w2_bytes = 512ull * 768 * 2048;
    constexpr size_t s2_bytes = 512ull * 768 * 128;
    std::vector<uint8_t> cw1(w1_bytes), cs1(s1_bytes), cw2(w2_bytes), cs2(s2_bytes);
    HIP_CHECK(hipMemcpy(cw1.data(), m0.w1_vram, w1_bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(cs1.data(), m0.s1_vram, s1_bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(cw2.data(), m0.w2_vram, w2_bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(cs2.data(), m0.s2_vram, s2_bytes, hipMemcpyDeviceToHost));

    CpuMoeLayerView view{cw1.data(), cs1.data(), cw2.data(), cs2.data()};
    cpu_moe_->run_sync(view, h_lat_in.data(), got_topk.data(), h_w.data(), h_lat_cpu.data(),
                       T, ModelConfig::MOE_TOPK, ModelConfig::MOE_LATENT_DIM, ModelConfig::MOE_EXPERT_HIDDEN);

    std::vector<float> gpu_lat_f32(h_lat_gpu.size());
    for (size_t i = 0; i < h_lat_gpu.size(); ++i) gpu_lat_f32[i] = bf16_to_f32(h_lat_gpu[i]);
    double rel_cpu = 0, cos_cpu = 0;
    compare_bf16_vs_f32("CpuMoe AVX2x4 vs GPU MoE", h_lat_cpu, gpu_lat_f32, rel_cpu, cos_cpu);

    // Also verify native MTP layer (mtp_layers.0) against bench/golden/mtp_out.f32 & mtp_topk_ids.i32!
    bool mtp_ok = true;
    if (weights_->has_mtp()) {
        std::vector<float> ref_mtp_out;
        std::vector<int32_t> ref_mtp_topk;
        if (read_f32_file(golden_dir + "/mtp_out.f32", ref_mtp_out) &&
            read_i32_file(golden_dir + "/mtp_topk_ids.i32", ref_mtp_topk)) {
            const int T_mtp = 2;
            HIP_CHECK(hipSetDevice(0));
            // Compute mtp_h_in = RMSNorm(wide_read(streams_after_l5[:2]), norm.weight)
            launch_wide_read_rmsnorm(rt_[0].streams, weights_->readout_factors(), weights_->final_norm_w(0),
                                     rt_[0].main_h_cur, T_mtp, D, ModelConfig::NORM_EPS, rt_[0].stream);
            run_mtp_single(rt_[0].emb, rt_[0].main_h_cur, T_mtp, 0);
            HIP_CHECK(hipStreamSynchronize(rt_[0].stream));

            std::vector<int32_t> got_mtp_topk(static_cast<size_t>(T_mtp) * 10);
            HIP_CHECK(hipMemcpy(got_mtp_topk.data(), rt_[0].moe_ids, got_mtp_topk.size() * 4, hipMemcpyDeviceToHost));
            int mtp_tk = 0;
            for (size_t i = 0; i < got_mtp_topk.size(); ++i) if (got_mtp_topk[i] == ref_mtp_topk[i]) ++mtp_tk;
            std::printf("  %-24s | topk_ids exact match: %d/%zu\n", "MTP (mtp_layers.0 Rtr)", mtp_tk, got_mtp_topk.size());

            std::vector<uint16_t> got_mtp(static_cast<size_t>(T_mtp) * D);
            HIP_CHECK(hipMemcpy(got_mtp.data(), rt_[0].mtp_h_out, got_mtp.size() * 2, hipMemcpyDeviceToHost));
            double rel_mtp = 0, cos_mtp = 0;
            compare_bf16_vs_f32("MTP (mtp_layers.0 out)", got_mtp, ref_mtp_out, rel_mtp, cos_mtp);
            mtp_ok = (cos_mtp > 0.9995 && mtp_tk == static_cast<int>(got_mtp_topk.size()));
        }
    }

    bool ok = (cos_l1 > 0.9999 && cos_l5 > 0.9999 && cos_cpu > 0.99995 && topk_matches == static_cast<int>(got_topk.size()) && mtp_ok);
    std::printf("=== Golden Verification: %s ===\n", ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace nemochonk
