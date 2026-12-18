#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

#include "nemochonk/model.hpp"

#include "nemochonk/hip_utils.hpp"

namespace nemochonk {

namespace {

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

constexpr size_t kExpertW1Bytes = static_cast<size_t>(ModelConfig::MOE_EXPERT_HIDDEN) * (ModelConfig::MOE_LATENT_DIM / 2);
constexpr size_t kExpertS1Bytes = static_cast<size_t>(ModelConfig::MOE_EXPERT_HIDDEN) * (ModelConfig::MOE_LATENT_DIM / 32);
constexpr size_t kExpertW2Bytes = static_cast<size_t>(ModelConfig::MOE_LATENT_DIM) * (ModelConfig::MOE_EXPERT_HIDDEN / 2);
constexpr size_t kExpertS2Bytes = static_cast<size_t>(ModelConfig::MOE_LATENT_DIM) * (ModelConfig::MOE_EXPERT_HIDDEN / 32);

constexpr size_t kLayerW1Bytes = static_cast<size_t>(ModelConfig::MOE_NUM_EXPERTS) * kExpertW1Bytes;
constexpr size_t kLayerS1Bytes = static_cast<size_t>(ModelConfig::MOE_NUM_EXPERTS) * kExpertS1Bytes;
constexpr size_t kLayerW2Bytes = static_cast<size_t>(ModelConfig::MOE_NUM_EXPERTS) * kExpertW2Bytes;
constexpr size_t kLayerS2Bytes = static_cast<size_t>(ModelConfig::MOE_NUM_EXPERTS) * kExpertS2Bytes;
constexpr size_t kMoeLayerTotalBytes = kLayerW1Bytes + kLayerS1Bytes + kLayerW2Bytes + kLayerS2Bytes;

template <typename Fn>
void parallel_for(int count, int nthreads, Fn && fn) {
    if (nthreads <= 1 || count <= 1) {
        fn(0, count);
        return;
    }
    int nt = std::min(nthreads, count);
    std::vector<std::thread> ths;
    ths.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        int i0 = (count * t) / nt;
        int i1 = (count * (t + 1)) / nt;
        ths.emplace_back([&, i0, i1]() { fn(i0, i1); });
    }
    for (auto & th : ths) th.join();
}

} // namespace

ModelWeights::~ModelWeights() {
    free_all();
}

void ModelWeights::free_all() {
    for (auto & p : gpu_allocs_) {
        HIP_CHECK(hipSetDevice(p.first));
        HIP_CHECK(hipFree(p.second));
    }
    gpu_allocs_.clear();
    arena1_gtt_.free();
    arena2_anon_.free();
    blocks_.clear();
    tok_embeddings_host_ = nullptr;
    mtp_loaded_ = false;
    mtp_[0] = MtpShard{};
    mtp_[1] = MtpShard{};
    final_norm_w_[0] = final_norm_w_[1] = nullptr;
    lm_head_w_[0]    = lm_head_w_[1]    = nullptr;
    lm_head_fp8_[0]  = DeviceFp8Weight{};
    lm_head_fp8_[1]  = DeviceFp8Weight{};
    lm_head_is_fp8_  = false;
    gdp_is_fp8_      = false;
    moe_proj_is_fp8_ = false;
    dual_gpu_ = false;
}

void * ModelWeights::alloc_gpu(int dev, size_t nbytes) {
    HIP_CHECK(hipSetDevice(dev));
    void * ptr = nullptr;
    HIP_CHECK(hipMalloc(&ptr, nbytes));
    gpu_allocs_.emplace_back(dev, ptr);
    return ptr;
}

void ModelWeights::upload_bf16_rows(int dev, const SafetensorsModel & st, const std::string & name,
                                    int row_off, int n_rows, int cols, uint16_t *& dst) {
    const TensorEntry * e = st.find(name);
    if (!e) { std::fprintf(stderr, "FATAL: missing %s\n", name.c_str()); std::exit(1); }
    const size_t nbytes = static_cast<size_t>(n_rows) * cols * sizeof(uint16_t);
    const auto * src = static_cast<const uint16_t *>(st.data_ptr(*e)) + static_cast<size_t>(row_off) * cols;
    dst = static_cast<uint16_t *>(alloc_gpu(dev, nbytes));
    HIP_CHECK(hipSetDevice(dev));
    HIP_CHECK(hipMemcpy(dst, src, nbytes, hipMemcpyHostToDevice));
}

void ModelWeights::upload_bf16_cols(int dev, const SafetensorsModel & st, const std::string & name,
                                    int rows, int col_off, int n_cols, int full_cols, uint16_t *& dst) {
    const TensorEntry * e = st.find(name);
    if (!e) { std::fprintf(stderr, "FATAL: missing %s\n", name.c_str()); std::exit(1); }
    const auto * src = static_cast<const uint16_t *>(st.data_ptr(*e));
    std::vector<uint16_t> tmp(static_cast<size_t>(rows) * n_cols);
    for (int r = 0; r < rows; ++r) {
        std::memcpy(tmp.data() + static_cast<size_t>(r) * n_cols,
                    src + static_cast<size_t>(r) * full_cols + col_off,
                    static_cast<size_t>(n_cols) * sizeof(uint16_t));
    }
    const size_t nbytes = tmp.size() * sizeof(uint16_t);
    dst = static_cast<uint16_t *>(alloc_gpu(dev, nbytes));
    HIP_CHECK(hipSetDevice(dev));
    HIP_CHECK(hipMemcpy(dst, tmp.data(), nbytes, hipMemcpyHostToDevice));
}

void ModelWeights::upload_bf16_as_f32_slice(int dev, const SafetensorsModel & st, const std::string & name,
                                            int off, int count, float *& dst) {
    const TensorEntry * e = st.find(name);
    if (!e) { std::fprintf(stderr, "FATAL: missing %s\n", name.c_str()); std::exit(1); }
    const auto * src = static_cast<const uint16_t *>(st.data_ptr(*e)) + off;
    std::vector<float> tmp(count);
    for (int i = 0; i < count; ++i) tmp[i] = bf16_to_f32(src[i]);
    dst = static_cast<float *>(alloc_gpu(dev, static_cast<size_t>(count) * sizeof(float)));
    HIP_CHECK(hipSetDevice(dev));
    HIP_CHECK(hipMemcpy(dst, tmp.data(), static_cast<size_t>(count) * sizeof(float), hipMemcpyHostToDevice));
}

void ModelWeights::upload_f32(int dev, const SafetensorsModel & st, const std::string & name, float *& dst) {
    const TensorEntry * e = st.find(name);
    if (!e) { std::fprintf(stderr, "FATAL: missing %s\n", name.c_str()); std::exit(1); }
    dst = static_cast<float *>(alloc_gpu(dev, e->nbytes));
    HIP_CHECK(hipSetDevice(dev));
    HIP_CHECK(hipMemcpy(dst, st.data_ptr(*e), e->nbytes, hipMemcpyHostToDevice));
}

void ModelWeights::upload_fp8_rows(int dev, const SafetensorsModel & st, const std::string & w_name,
                                   int row_off, int n_rows, int K, DeviceFp8Weight & dst) {
    const TensorEntry * ew = st.find(w_name);
    const std::string q_name = w_name.substr(0, w_name.size() - 6) + "qscale_weight";
    const TensorEntry * eq = st.find(q_name);
    if (!ew || !eq) { std::fprintf(stderr, "FATAL: missing FP8 %s\n", w_name.c_str()); std::exit(1); }
    dst.N = n_rows;
    dst.K = K;
    const int K_grp = K / 32;
    const auto * w_src = static_cast<const uint16_t *>(st.data_ptr(*ew)) + static_cast<size_t>(row_off) * K;
    const auto * s_src = static_cast<const float *>(st.data_ptr(*eq)) + static_cast<size_t>(row_off) * K_grp;

    std::vector<uint8_t> h_q(static_cast<size_t>(n_rows) * K);
    std::vector<uint8_t> h_e(static_cast<size_t>(n_rows) * K_grp);
    parallel_for(n_rows, 6, [&](int r0, int r1) {
        pack_bf16_qscale_to_fp8(
            w_src + static_cast<size_t>(r0) * K,
            s_src + static_cast<size_t>(r0) * K_grp,
            h_q.data() + static_cast<size_t>(r0) * K,
            h_e.data() + static_cast<size_t>(r0) * K_grp,
            r1 - r0, K);
    });

    dst.q    = static_cast<uint8_t *>(alloc_gpu(dev, h_q.size()));
    dst.e8m0 = static_cast<uint8_t *>(alloc_gpu(dev, h_e.size()));
    HIP_CHECK(hipSetDevice(dev));
    HIP_CHECK(hipMemcpy(dst.q, h_q.data(), h_q.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dst.e8m0, h_e.data(), h_e.size(), hipMemcpyHostToDevice));
}

void ModelWeights::upload_bf16_buf_as_fp8(int dev, const uint16_t * src, int n_rows, int K, DeviceFp8Weight & dst) {
    dst.N = n_rows;
    dst.K = K;
    const int K_grp = K / 32;
    std::vector<uint8_t> h_q(static_cast<size_t>(n_rows) * K);
    std::vector<uint8_t> h_e(static_cast<size_t>(n_rows) * K_grp);
    parallel_for(n_rows, 6, [&](int r0, int r1) {
        pack_bf16_auto_to_fp8(
            src + static_cast<size_t>(r0) * K,
            h_q.data() + static_cast<size_t>(r0) * K,
            h_e.data() + static_cast<size_t>(r0) * K_grp,
            r1 - r0, K);
    });
    dst.q    = static_cast<uint8_t *>(alloc_gpu(dev, h_q.size()));
    dst.e8m0 = static_cast<uint8_t *>(alloc_gpu(dev, h_e.size()));
    HIP_CHECK(hipSetDevice(dev));
    HIP_CHECK(hipMemcpy(dst.q, h_q.data(), h_q.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dst.e8m0, h_e.data(), h_e.size(), hipMemcpyHostToDevice));
}

void ModelWeights::upload_bf16_rows_as_fp8(int dev, const SafetensorsModel & st, const std::string & w_name,
                                           int row_off, int n_rows, int K, DeviceFp8Weight & dst) {
    const TensorEntry * ew = st.find(w_name);
    if (!ew) { std::fprintf(stderr, "FATAL: missing %s\n", w_name.c_str()); std::exit(1); }
    const auto * w_src = static_cast<const uint16_t *>(st.data_ptr(*ew)) + static_cast<size_t>(row_off) * K;
    upload_bf16_buf_as_fp8(dev, w_src, n_rows, K, dst);
}

void ModelWeights::upload_fp8_cols(int dev, const SafetensorsModel & st, const std::string & w_name,
                                   int N, int col_off, int n_cols, int full_K, DeviceFp8Weight & dst) {
    const TensorEntry * ew = st.find(w_name);
    const std::string q_name = w_name.substr(0, w_name.size() - 6) + "qscale_weight";
    const TensorEntry * eq = st.find(q_name);
    if (!ew || !eq) { std::fprintf(stderr, "FATAL: missing FP8 %s\n", w_name.c_str()); std::exit(1); }
    dst.N = N;
    dst.K = n_cols;
    const int full_grp = full_K / 32;
    const int col_grp  = col_off / 32;
    const int n_grp    = n_cols / 32;
    const auto * w_src = static_cast<const uint16_t *>(st.data_ptr(*ew));
    const auto * s_src = static_cast<const float *>(st.data_ptr(*eq));

    std::vector<uint8_t> h_q(static_cast<size_t>(N) * n_cols);
    std::vector<uint8_t> h_e(static_cast<size_t>(N) * n_grp);
    parallel_for(N, 6, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            pack_bf16_qscale_to_fp8(
                w_src + static_cast<size_t>(r) * full_K + col_off,
                s_src + static_cast<size_t>(r) * full_grp + col_grp,
                h_q.data() + static_cast<size_t>(r) * n_cols,
                h_e.data() + static_cast<size_t>(r) * n_grp,
                1, n_cols);
        }
    });

    dst.q    = static_cast<uint8_t *>(alloc_gpu(dev, h_q.size()));
    dst.e8m0 = static_cast<uint8_t *>(alloc_gpu(dev, h_e.size()));
    HIP_CHECK(hipSetDevice(dev));
    HIP_CHECK(hipMemcpy(dst.q, h_q.data(), h_q.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dst.e8m0, h_e.data(), h_e.size(), hipMemcpyHostToDevice));
}

void ModelWeights::load_read_factors(const SafetensorsModel & st, const std::string & name, float out[3]) {
    const TensorEntry * e = st.find(name);
    if (!e) { std::fprintf(stderr, "FATAL: missing %s\n", name.c_str()); std::exit(1); }
    const auto * src = static_cast<const uint16_t *>(st.data_ptr(*e));
    for (int s = 0; s < 3; ++s) {
        out[s] = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(src[s]))));
    }
}

void ModelWeights::load_wide_conn(const SafetensorsModel & st, const std::string & prefix, WideConnFactors & out) {
    load_read_factors(st, prefix + ".reader.read_logit", out.read_f);
    const auto * w_src = static_cast<const uint16_t *>(st.data_ptr(prefix + ".writer.write_logit"));
    const auto * r_src = static_cast<const uint16_t *>(st.data_ptr(prefix + ".writer.discount.retention_logit"));
    for (int s = 0; s < 3; ++s) {
        out.write_f[s] = 2.0f * sigmoid_f32(bf16_to_f32(w_src[s]));
        out.ret_f[s]   = 1.0f - ModelConfig::WIDE_MAX_FORGET * sigmoid_f32(-bf16_to_f32(r_src[s]));
    }
}

bool ModelWeights::load_block_dual(const SafetensorsModel & st, BlockWeights & blk,
                                   uint8_t *& arena1_cur, uint8_t *& arena2_cur, std::string & err) {
    (void)err;
    constexpr int D = ModelConfig::DIM;
    const std::string mp = "layers." + std::to_string(blk.spec.mixer_sublayer);
    load_wide_conn(st, mp + ".attention_connection", blk.attn_conn);

    for (int dev = 0; dev < 2; ++dev) {
        upload_bf16_rows(dev, st, mp + ".attention_norm.weight", 0, 1, D, blk.attn_norm[dev]);

        if (blk.spec.mixer == MixerType::GDP) {
            const std::string ap = mp + ".attention";
            const int h_off = (dev == 0) ? 0 : plan_.gdp_heads[0];
            const int h_cnt = plan_.gdp_heads[dev];
            auto & g = blk.gdp[dev];
            g.n_heads = h_cnt;

            // Pack 6 projections [wq; wk; wv; wo_gate; w_decay; w_beta] into ONE [h_cnt*772, 3072] BF16 matrix
            std::vector<uint16_t> fused_w(static_cast<size_t>(h_cnt) * 772 * D);
            uint16_t * dst = fused_w.data();
            auto append_rows = [&](const std::string & name, int roff, int rcnt, int cols) {
                const auto * src = static_cast<const uint16_t *>(st.data_ptr(name)) + static_cast<size_t>(roff) * cols;
                std::memcpy(dst, src, static_cast<size_t>(rcnt) * cols * sizeof(uint16_t));
                dst += static_cast<size_t>(rcnt) * cols;
            };
            append_rows(ap + ".wq.weight",      h_off * 128,     h_cnt * 128,     D);
            append_rows(ap + ".wk.weight",      h_off * 3 * 128, h_cnt * 3 * 128, D);
            append_rows(ap + ".wv.weight",      h_off * 3 * 64,  h_cnt * 3 * 64,  D);
            append_rows(ap + ".wo_gate.weight", h_off * 64,      h_cnt * 64,      D);
            append_rows(ap + ".w_decay.weight", h_off,           h_cnt,           D);
            append_rows(ap + ".w_beta.weight",  h_off * 3,       h_cnt * 3,       D);
            if (gdp_is_fp8_) {
                upload_bf16_buf_as_fp8(dev, fused_w.data(), h_cnt * 772, D, g.wqkv_gdb_fp8);
            } else {
                g.wqkv_gdb = static_cast<uint16_t *>(alloc_gpu(dev, fused_w.size() * 2));
                HIP_CHECK(hipSetDevice(dev));
                HIP_CHECK(hipMemcpy(g.wqkv_gdb, fused_w.data(), fused_w.size() * 2, hipMemcpyHostToDevice));
            }

            // Pack 3 conv1d weights [q_conv; k_conv; v_conv] into ONE [h_cnt*704, 4] BF16 matrix
            std::vector<uint16_t> fused_c(static_cast<size_t>(h_cnt) * 704 * 4);
            dst = fused_c.data();
            append_rows(ap + ".q_conv1d.weight", h_off * 128,     h_cnt * 128,     4);
            append_rows(ap + ".k_conv1d.weight", h_off * 3 * 128, h_cnt * 3 * 128, 4);
            append_rows(ap + ".v_conv1d.weight", h_off * 3 * 64,  h_cnt * 3 * 64,  4);
            g.qkv_conv = static_cast<uint16_t *>(alloc_gpu(dev, fused_c.size() * 2));
            HIP_CHECK(hipSetDevice(dev));
            HIP_CHECK(hipMemcpy(g.qkv_conv, fused_c.data(), fused_c.size() * 2, hipMemcpyHostToDevice));

            if (gdp_is_fp8_) {
                const auto * wo_src = static_cast<const uint16_t *>(st.data_ptr(ap + ".wo.weight"));
                const int n_cols = h_cnt * 64;
                std::vector<uint16_t> wo_slice(static_cast<size_t>(D) * n_cols);
                for (int r = 0; r < D; ++r) {
                    std::memcpy(wo_slice.data() + static_cast<size_t>(r) * n_cols,
                                wo_src + static_cast<size_t>(r) * ModelConfig::GDP_O_DIM + h_off * 64,
                                static_cast<size_t>(n_cols) * sizeof(uint16_t));
                }
                upload_bf16_buf_as_fp8(dev, wo_slice.data(), D, n_cols, g.wo_fp8);
            } else {
                upload_bf16_cols(dev, st, ap + ".wo.weight", D, h_off * 64, h_cnt * 64, ModelConfig::GDP_O_DIM, g.wo);
            }
            upload_bf16_as_f32_slice(dev, st, ap + ".decay.A_log",   h_off, h_cnt, g.A_log);
            upload_bf16_as_f32_slice(dev, st, ap + ".decay.dt_bias", h_off, h_cnt, g.dt_bias);
            upload_bf16_rows(dev, st, ap + ".o_norm.weight", h_off * 64, h_cnt * 64, 1, g.o_norm);
        } else {
            const std::string ap = mp + ".attention";
            const int q_off = (dev == 0) ? 0 : plan_.dsa_heads[0];
            const int q_cnt = plan_.dsa_heads[dev];
            auto & d = blk.dsa[dev];
            d.n_q_heads = q_cnt;
            upload_fp8_rows(dev, st, ap + ".wq.weight", q_off * 256, q_cnt * 256, D, d.wq);
            upload_fp8_rows(dev, st, ap + ".wk.weight", 0, 256, D, d.wk);
            upload_fp8_rows(dev, st, ap + ".wv.weight", 0, 256, D, d.wv);
            upload_fp8_cols(dev, st, ap + ".wo.weight", D, q_off * 256, q_cnt * 256, 4096, d.wo);
            const std::string ip = ap + ".indexer";
            upload_bf16_rows(dev, st, ip + ".q_input_norm.weight", 0, 1, D, d.idx_q_in_w);
            upload_bf16_rows(dev, st, ip + ".q_input_norm.bias",   0, 1, D, d.idx_q_in_b);
            upload_fp8_rows(dev, st,  ip + ".wq_b.weight",         0, 512, D, d.idx_wq_b);
            upload_bf16_rows(dev, st, ip + ".wk.weight",           0, 128, D, d.idx_wk);
            upload_bf16_rows(dev, st, ip + ".weights_proj.weight", 0, 4,   D, d.idx_wproj);
            upload_bf16_rows(dev, st, ip + ".k_norm.weight",       0, 1, 128, d.idx_k_w);
            upload_bf16_rows(dev, st, ip + ".k_norm.bias",         0, 1, 128, d.idx_k_b);
        }
    }

    if (blk.spec.ffn == FfnType::Dense) {
        const std::string fp = "layers." + std::to_string(blk.spec.ffn_sublayer);
        load_wide_conn(st, fp + ".ffn_connection", blk.ffn_conn);
        for (int dev = 0; dev < 2; ++dev) {
            const int h_off = (dev == 0) ? 0 : plan_.dense_hidden[0];
            const int h_cnt = plan_.dense_hidden[dev];
            upload_bf16_rows(dev, st, fp + ".ffn_norm.weight", 0, 1, D, blk.ffn_norm[dev]);
            blk.dense_ffn[dev].hidden = h_cnt;
            upload_fp8_rows(dev, st, fp + ".ffn.ffn.w1.weight", h_off, h_cnt, D, blk.dense_ffn[dev].w1);
            upload_fp8_cols(dev, st, fp + ".ffn.ffn.w2.weight", D, h_off, h_cnt, ModelConfig::DENSE_HIDDEN_DIM, blk.dense_ffn[dev].w2);
        }
    } else if (blk.spec.ffn == FfnType::MoE) {
        load_wide_conn(st, mp + ".ffn_connection", blk.ffn_conn);
        load_read_factors(st, mp + ".shortcut_moe_reader.read_logit", blk.sc_read_f);

        for (int dev = 0; dev < 2; ++dev) {
            const int sh_off = (dev == 0) ? 0 : plan_.shared_hidden[0];
            const int sh_cnt = plan_.shared_hidden[dev];
            upload_bf16_rows(dev, st, mp + ".ffn_norm.weight", 0, 1, D, blk.ffn_norm[dev]);
            auto & m = blk.moe[dev];
            m.shared_hidden = sh_cnt;
            upload_bf16_rows(dev, st, mp + ".shortcut_moe_pre_norm.weight",   0, 1, D, m.sc_pre_norm);
            upload_bf16_rows(dev, st, mp + ".gate.weight",                    0, ModelConfig::MOE_NUM_EXPERTS, D, m.gate_w);
            upload_f32(dev, st,       mp + ".router_biases",                  m.router_biases);
            if (moe_proj_is_fp8_) {
                upload_bf16_rows_as_fp8(dev, st, mp + ".routed_expert_down_proj.weight", 0, ModelConfig::MOE_LATENT_DIM, D, m.down_proj_fp8);
            } else {
                upload_bf16_rows(dev, st, mp + ".routed_expert_down_proj.weight", 0, ModelConfig::MOE_LATENT_DIM, D, m.down_proj);
            }
            upload_bf16_rows(dev, st, mp + ".routed_expert_norm.weight",      0, 1, ModelConfig::MOE_LATENT_DIM, m.expert_norm);
            if (moe_proj_is_fp8_) {
                upload_bf16_rows_as_fp8(dev, st, mp + ".routed_expert_up_proj.weight", 0, D, ModelConfig::MOE_LATENT_DIM, m.up_proj_fp8);
            } else {
                upload_bf16_rows(dev, st, mp + ".routed_expert_up_proj.weight", 0, D, ModelConfig::MOE_LATENT_DIM, m.up_proj);
            }
            upload_fp8_rows(dev, st,  mp + ".shared_experts.w1.weight", sh_off, sh_cnt, D, m.shared_w1);
            upload_fp8_cols(dev, st,  mp + ".shared_experts.w2.weight", D, sh_off, sh_cnt, ModelConfig::MOE_SHARED_HIDDEN, m.shared_w2);
        }

        if (blk.spec.moe_placement == MoePlacement::VramTP) {
            // Inverse-tilted Intra-Expert TP (1792 on GPU 0 : 2304 on GPU 1)
            constexpr int E = ModelConfig::MOE_NUM_EXPERTS;
            constexpr int H_lat = ModelConfig::MOE_LATENT_DIM;
            constexpr int I_full = ModelConfig::MOE_EXPERT_HIDDEN;
            for (int dev = 0; dev < 2; ++dev) {
                const int i_off = (dev == 0) ? 0 : plan_.vram_moe_hidden[0];
                const int i_cnt = plan_.vram_moe_hidden[dev];
                auto & m = blk.moe[dev];
                m.vram_I_exp = i_cnt;

                const size_t w1_e = static_cast<size_t>(i_cnt) * (H_lat / 2);
                const size_t s1_e = static_cast<size_t>(i_cnt) * (H_lat / 32);
                const size_t w2_e = static_cast<size_t>(H_lat) * (i_cnt / 2);
                const size_t s2_e = static_cast<size_t>(H_lat) * (i_cnt / 32);

                std::vector<uint8_t> tw1(E * w1_e), ts1(E * s1_e), tw2(E * w2_e), ts2(E * s2_e);
                parallel_for(E, 6, [&](int e0, int e1) {
                    for (int e = e0; e < e1; ++e) {
                        const std::string ep = mp + ".experts." + std::to_string(e);
                        const auto * w1_src = static_cast<const uint8_t *>(st.data_ptr(ep + ".w1.weight"));
                        const auto * s1_src = static_cast<const uint8_t *>(st.data_ptr(ep + ".w1.weight_scale"));
                        const auto * w2_src = static_cast<const uint8_t *>(st.data_ptr(ep + ".w2.weight"));
                        const auto * s2_src = static_cast<const uint8_t *>(st.data_ptr(ep + ".w2.weight_scale"));

                        std::memcpy(tw1.data() + e * w1_e, w1_src + static_cast<size_t>(i_off) * (H_lat / 2), w1_e);
                        std::memcpy(ts1.data() + e * s1_e, s1_src + static_cast<size_t>(i_off) * (H_lat / 32), s1_e);
                        for (int r = 0; r < H_lat; ++r) {
                            std::memcpy(tw2.data() + e * w2_e + r * (i_cnt / 2),
                                        w2_src + r * (I_full / 2) + (i_off / 2),
                                        i_cnt / 2);
                            std::memcpy(ts2.data() + e * s2_e + r * (i_cnt / 32),
                                        s2_src + r * (I_full / 32) + (i_off / 32),
                                        i_cnt / 32);
                        }
                    }
                });

                m.w1_vram = static_cast<uint8_t *>(alloc_gpu(dev, tw1.size()));
                m.s1_vram = static_cast<uint8_t *>(alloc_gpu(dev, ts1.size()));
                m.w2_vram = static_cast<uint8_t *>(alloc_gpu(dev, tw2.size()));
                m.s2_vram = static_cast<uint8_t *>(alloc_gpu(dev, ts2.size()));
                HIP_CHECK(hipSetDevice(dev));
                HIP_CHECK(hipMemcpy(m.w1_vram, tw1.data(), tw1.size(), hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(m.s1_vram, ts1.data(), ts1.size(), hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(m.w2_vram, tw2.data(), tw2.size(), hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(m.s2_vram, ts2.data(), ts2.size(), hipMemcpyHostToDevice));
            }
        } else {
            const bool is_a1 = (blk.spec.moe_placement == MoePlacement::HostArena1Gtt);
            uint8_t *& cur = is_a1 ? arena1_cur : arena2_cur;
            blk.host_w1 = cur; cur += kLayerW1Bytes;
            blk.host_s1 = cur; cur += kLayerS1Bytes;
            blk.host_w2 = cur; cur += kLayerW2Bytes;
            blk.host_s2 = cur; cur += kLayerS2Bytes;

            parallel_for(ModelConfig::MOE_NUM_EXPERTS, 6, [&](int e0, int e1) {
                for (int e = e0; e < e1; ++e) {
                    const std::string ep = mp + ".experts." + std::to_string(e);
                    std::memcpy(blk.host_w1 + e * kExpertW1Bytes, st.data_ptr(ep + ".w1.weight"),       kExpertW1Bytes);
                    std::memcpy(blk.host_s1 + e * kExpertS1Bytes, st.data_ptr(ep + ".w1.weight_scale"), kExpertS1Bytes);
                    std::memcpy(blk.host_w2 + e * kExpertW2Bytes, st.data_ptr(ep + ".w2.weight"),       kExpertW2Bytes);
                    std::memcpy(blk.host_s2 + e * kExpertS2Bytes, st.data_ptr(ep + ".w2.weight_scale"), kExpertS2Bytes);
                }
            });

            if (is_a1) {
                HIP_CHECK(hipSetDevice(1));
                void * p = nullptr;
                HIP_CHECK(hipHostGetDevicePointer(&p, blk.host_w1, 0)); blk.d1_alias_w1 = static_cast<uint8_t *>(p);
                HIP_CHECK(hipHostGetDevicePointer(&p, blk.host_s1, 0)); blk.d1_alias_s1 = static_cast<uint8_t *>(p);
                HIP_CHECK(hipHostGetDevicePointer(&p, blk.host_w2, 0)); blk.d1_alias_w2 = static_cast<uint8_t *>(p);
                HIP_CHECK(hipHostGetDevicePointer(&p, blk.host_s2, 0)); blk.d1_alias_s2 = static_cast<uint8_t *>(p);
            }
        }
    }

    blk.loaded = true;
    return true;
}

bool ModelWeights::load_block_single(const SafetensorsModel & st, BlockWeights & blk, std::string & err) {
    (void)err;
    constexpr int D = ModelConfig::DIM;
    const std::string mp = "layers." + std::to_string(blk.spec.mixer_sublayer);
    load_wide_conn(st, mp + ".attention_connection", blk.attn_conn);
    upload_bf16_rows(0, st, mp + ".attention_norm.weight", 0, 1, D, blk.attn_norm[0]);

    if (blk.spec.mixer == MixerType::GDP) {
        const std::string ap = mp + ".attention";
        auto & g = blk.gdp[0];
        const int h_cnt = ModelConfig::GDP_N_QK_HEADS;
        g.n_heads = h_cnt;

        std::vector<uint16_t> fused_w(static_cast<size_t>(h_cnt) * 772 * D);
        uint16_t * dst = fused_w.data();
        auto append_rows = [&](const std::string & name, int rcnt, int cols) {
            const auto * src = static_cast<const uint16_t *>(st.data_ptr(name));
            std::memcpy(dst, src, static_cast<size_t>(rcnt) * cols * sizeof(uint16_t));
            dst += static_cast<size_t>(rcnt) * cols;
        };
        append_rows(ap + ".wq.weight",      h_cnt * 128,     D);
        append_rows(ap + ".wk.weight",      h_cnt * 3 * 128, D);
        append_rows(ap + ".wv.weight",      h_cnt * 3 * 64,  D);
        append_rows(ap + ".wo_gate.weight", h_cnt * 64,      D);
        append_rows(ap + ".w_decay.weight", h_cnt,           D);
        append_rows(ap + ".w_beta.weight",  h_cnt * 3,       D);
        if (gdp_is_fp8_) {
            upload_bf16_buf_as_fp8(0, fused_w.data(), h_cnt * 772, D, g.wqkv_gdb_fp8);
        } else {
            g.wqkv_gdb = static_cast<uint16_t *>(alloc_gpu(0, fused_w.size() * 2));
            HIP_CHECK(hipSetDevice(0));
            HIP_CHECK(hipMemcpy(g.wqkv_gdb, fused_w.data(), fused_w.size() * 2, hipMemcpyHostToDevice));
        }

        std::vector<uint16_t> fused_c(static_cast<size_t>(h_cnt) * 704 * 4);
        dst = fused_c.data();
        append_rows(ap + ".q_conv1d.weight", h_cnt * 128,     4);
        append_rows(ap + ".k_conv1d.weight", h_cnt * 3 * 128, 4);
        append_rows(ap + ".v_conv1d.weight", h_cnt * 3 * 64,  4);
        g.qkv_conv = static_cast<uint16_t *>(alloc_gpu(0, fused_c.size() * 2));
        HIP_CHECK(hipSetDevice(0));
        HIP_CHECK(hipMemcpy(g.qkv_conv, fused_c.data(), fused_c.size() * 2, hipMemcpyHostToDevice));

        if (gdp_is_fp8_) {
            upload_bf16_rows_as_fp8(0, st, ap + ".wo.weight", 0, D, ModelConfig::GDP_O_DIM, g.wo_fp8);
        } else {
            upload_bf16_rows(0, st, ap + ".wo.weight", 0, D, ModelConfig::GDP_O_DIM, g.wo);
        }
        upload_bf16_as_f32_slice(0, st, ap + ".decay.A_log",   0, h_cnt, g.A_log);
        upload_bf16_as_f32_slice(0, st, ap + ".decay.dt_bias", 0, h_cnt, g.dt_bias);
        upload_bf16_rows(0, st, ap + ".o_norm.weight", 0, ModelConfig::GDP_O_DIM, 1, g.o_norm);
    } else {
        const std::string ap = mp + ".attention";
        auto & d = blk.dsa[0];
        d.n_q_heads = ModelConfig::DSA_N_HEADS;
        upload_fp8_rows(0, st, ap + ".wq.weight", 0, 4096, D, d.wq);
        upload_fp8_rows(0, st, ap + ".wk.weight", 0, 256,  D, d.wk);
        upload_fp8_rows(0, st, ap + ".wv.weight", 0, 256,  D, d.wv);
        upload_fp8_rows(0, st, ap + ".wo.weight", 0, D, 4096, d.wo);
        const std::string ip = ap + ".indexer";
        upload_bf16_rows(0, st, ip + ".q_input_norm.weight", 0, 1, D, d.idx_q_in_w);
        upload_bf16_rows(0, st, ip + ".q_input_norm.bias",   0, 1, D, d.idx_q_in_b);
        upload_fp8_rows(0, st,  ip + ".wq_b.weight",         0, 512, D, d.idx_wq_b);
        upload_bf16_rows(0, st, ip + ".wk.weight",           0, 128, D, d.idx_wk);
        upload_bf16_rows(0, st, ip + ".weights_proj.weight", 0, 4,   D, d.idx_wproj);
        upload_bf16_rows(0, st, ip + ".k_norm.weight",       0, 1, 128, d.idx_k_w);
        upload_bf16_rows(0, st, ip + ".k_norm.bias",         0, 1, 128, d.idx_k_b);
    }

    if (blk.spec.ffn == FfnType::Dense) {
        const std::string fp = "layers." + std::to_string(blk.spec.ffn_sublayer);
        load_wide_conn(st, fp + ".ffn_connection", blk.ffn_conn);
        upload_bf16_rows(0, st, fp + ".ffn_norm.weight", 0, 1, D, blk.ffn_norm[0]);
        blk.dense_ffn[0].hidden = ModelConfig::DENSE_HIDDEN_DIM;
        upload_fp8_rows(0, st, fp + ".ffn.ffn.w1.weight", 0, ModelConfig::DENSE_HIDDEN_DIM, D, blk.dense_ffn[0].w1);
        upload_fp8_rows(0, st, fp + ".ffn.ffn.w2.weight", 0, D, ModelConfig::DENSE_HIDDEN_DIM, blk.dense_ffn[0].w2);
    } else if (blk.spec.ffn == FfnType::MoE) {
        load_wide_conn(st, mp + ".ffn_connection", blk.ffn_conn);
        load_read_factors(st, mp + ".shortcut_moe_reader.read_logit", blk.sc_read_f);
        upload_bf16_rows(0, st, mp + ".ffn_norm.weight", 0, 1, D, blk.ffn_norm[0]);
        auto & m = blk.moe[0];
        m.shared_hidden = ModelConfig::MOE_SHARED_HIDDEN;
        upload_bf16_rows(0, st, mp + ".shortcut_moe_pre_norm.weight",   0, 1, D, m.sc_pre_norm);
        upload_bf16_rows(0, st, mp + ".gate.weight",                    0, ModelConfig::MOE_NUM_EXPERTS, D, m.gate_w);
        upload_f32(0, st,       mp + ".router_biases",                  m.router_biases);
        if (moe_proj_is_fp8_) {
            upload_bf16_rows_as_fp8(0, st, mp + ".routed_expert_down_proj.weight", 0, ModelConfig::MOE_LATENT_DIM, D, m.down_proj_fp8);
        } else {
            upload_bf16_rows(0, st, mp + ".routed_expert_down_proj.weight", 0, ModelConfig::MOE_LATENT_DIM, D, m.down_proj);
        }
        upload_bf16_rows(0, st, mp + ".routed_expert_norm.weight",      0, 1, ModelConfig::MOE_LATENT_DIM, m.expert_norm);
        if (moe_proj_is_fp8_) {
            upload_bf16_rows_as_fp8(0, st, mp + ".routed_expert_up_proj.weight", 0, D, ModelConfig::MOE_LATENT_DIM, m.up_proj_fp8);
        } else {
            upload_bf16_rows(0, st, mp + ".routed_expert_up_proj.weight", 0, D, ModelConfig::MOE_LATENT_DIM, m.up_proj);
        }
        upload_fp8_rows(0, st,  mp + ".shared_experts.w1.weight", 0, ModelConfig::MOE_SHARED_HIDDEN, D, m.shared_w1);
        upload_fp8_rows(0, st,  mp + ".shared_experts.w2.weight", 0, D, ModelConfig::MOE_SHARED_HIDDEN, m.shared_w2);

        m.vram_I_exp = ModelConfig::MOE_EXPERT_HIDDEN;
        std::vector<uint8_t> tw1(kLayerW1Bytes), ts1(kLayerS1Bytes), tw2(kLayerW2Bytes), ts2(kLayerS2Bytes);
        parallel_for(ModelConfig::MOE_NUM_EXPERTS, 6, [&](int e0, int e1) {
            for (int e = e0; e < e1; ++e) {
                const std::string ep = mp + ".experts." + std::to_string(e);
                std::memcpy(tw1.data() + e * kExpertW1Bytes, st.data_ptr(ep + ".w1.weight"),       kExpertW1Bytes);
                std::memcpy(ts1.data() + e * kExpertS1Bytes, st.data_ptr(ep + ".w1.weight_scale"), kExpertS1Bytes);
                std::memcpy(tw2.data() + e * kExpertW2Bytes, st.data_ptr(ep + ".w2.weight"),       kExpertW2Bytes);
                std::memcpy(ts2.data() + e * kExpertS2Bytes, st.data_ptr(ep + ".w2.weight_scale"), kExpertS2Bytes);
            }
        });
        m.w1_vram = static_cast<uint8_t *>(alloc_gpu(0, tw1.size()));
        m.s1_vram = static_cast<uint8_t *>(alloc_gpu(0, ts1.size()));
        m.w2_vram = static_cast<uint8_t *>(alloc_gpu(0, tw2.size()));
        m.s2_vram = static_cast<uint8_t *>(alloc_gpu(0, ts2.size()));
        HIP_CHECK(hipSetDevice(0));
        HIP_CHECK(hipMemcpy(m.w1_vram, tw1.data(), tw1.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(m.s1_vram, ts1.data(), ts1.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(m.w2_vram, tw2.data(), tw2.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(m.s2_vram, ts2.data(), ts2.size(), hipMemcpyHostToDevice));
    }

    blk.loaded = true;
    return true;
}

bool ModelWeights::load_mtp(const SafetensorsModel & st, bool dual_gpu, std::string & err) {
    (void)err;
    constexpr int D      = ModelConfig::DIM;
    constexpr int E      = ModelConfig::MOE_NUM_EXPERTS;
    constexpr int H_lat  = ModelConfig::MOE_LATENT_DIM;
    constexpr int I_full = ModelConfig::MOE_EXPERT_HIDDEN;
    const int n_devs     = dual_gpu ? 2 : 1;
    const std::string mp = "mtp_layers.0";

    for (int dev = 0; dev < n_devs; ++dev) {
        auto & mtp = mtp_[dev];
        upload_bf16_rows(dev, st, "mtp_norm_e.weight", 0, 1, D, mtp.norm_e);
        upload_bf16_rows(dev, st, "mtp_norm_h.weight", 0, 1, D, mtp.norm_h);
        upload_bf16_rows(dev, st, "mtp_norm.weight",   0, 1, D, mtp.norm_out);
        upload_fp8_rows(dev, st,  "mtp_linear.weight", 0, D, 2 * D, mtp.mtp_linear);
        upload_bf16_rows(dev, st, mp + ".attention_norm.weight", 0, 1, D, mtp.attn_norm);
        upload_bf16_rows(dev, st, mp + ".ffn_norm.weight",       0, 1, D, mtp.ffn_norm);

        // DSA (10:6 sharded in dual-GPU, 16 in single-GPU)
        const std::string ap = mp + ".attention";
        const int q_off = dual_gpu ? ((dev == 0) ? 0 : plan_.dsa_heads[0]) : 0;
        const int q_cnt = dual_gpu ? plan_.dsa_heads[dev] : ModelConfig::DSA_N_HEADS;
        auto & ds = mtp.dsa;
        ds.n_q_heads = q_cnt;
        upload_fp8_rows(dev, st, ap + ".wq.weight", q_off * 256, q_cnt * 256, D, ds.wq);
        upload_fp8_rows(dev, st, ap + ".wk.weight", 0, 256, D, ds.wk);
        upload_fp8_rows(dev, st, ap + ".wv.weight", 0, 256, D, ds.wv);
        upload_fp8_cols(dev, st, ap + ".wo.weight", D, q_off * 256, q_cnt * 256, 4096, ds.wo);
        const std::string ip = ap + ".indexer";
        upload_bf16_rows(dev, st, ip + ".q_input_norm.weight", 0, 1, D, ds.idx_q_in_w);
        upload_bf16_rows(dev, st, ip + ".q_input_norm.bias",   0, 1, D, ds.idx_q_in_b);
        upload_fp8_rows(dev, st,  ip + ".wq_b.weight",         0, 512, D, ds.idx_wq_b);
        upload_bf16_rows(dev, st, ip + ".wk.weight",           0, 128, D, ds.idx_wk);
        upload_bf16_rows(dev, st, ip + ".weights_proj.weight", 0, 4,   D, ds.idx_wproj);
        upload_bf16_rows(dev, st, ip + ".k_norm.weight",       0, 1, 128, ds.idx_k_w);
        upload_bf16_rows(dev, st, ip + ".k_norm.bias",         0, 1, 128, ds.idx_k_b);

        // Shortcut MoE (Shared 2560:1536, Routed VRAM TP 1920:2176)
        const int sh_off = dual_gpu ? ((dev == 0) ? 0 : plan_.shared_hidden[0]) : 0;
        const int sh_cnt = dual_gpu ? plan_.shared_hidden[dev] : ModelConfig::MOE_SHARED_HIDDEN;
        auto & m = mtp.moe;
        m.shared_hidden = sh_cnt;
        upload_bf16_rows(dev, st, mp + ".shortcut_moe_pre_norm.weight",   0, 1, D, m.sc_pre_norm);
        upload_bf16_rows(dev, st, mp + ".gate.weight",                    0, E, D, m.gate_w);
        upload_f32(dev, st,       mp + ".router_biases",                  m.router_biases);
        upload_bf16_rows(dev, st, mp + ".routed_expert_down_proj.weight", 0, H_lat, D, m.down_proj);
        upload_bf16_rows(dev, st, mp + ".routed_expert_norm.weight",      0, 1, H_lat, m.expert_norm);
        upload_bf16_rows(dev, st, mp + ".routed_expert_up_proj.weight",   0, D, H_lat, m.up_proj);
        upload_fp8_rows(dev, st,  mp + ".shared_experts.w1.weight", sh_off, sh_cnt, D, m.shared_w1);
        upload_fp8_cols(dev, st,  mp + ".shared_experts.w2.weight", D, sh_off, sh_cnt, ModelConfig::MOE_SHARED_HIDDEN, m.shared_w2);

        const int i_off = dual_gpu ? ((dev == 0) ? 0 : plan_.vram_moe_hidden[0]) : 0;
        const int i_cnt = dual_gpu ? plan_.vram_moe_hidden[dev] : I_full;
        m.vram_I_exp = i_cnt;
        const size_t w1_e = static_cast<size_t>(i_cnt) * (H_lat / 2);
        const size_t s1_e = static_cast<size_t>(i_cnt) * (H_lat / 32);
        const size_t w2_e = static_cast<size_t>(H_lat) * (i_cnt / 2);
        const size_t s2_e = static_cast<size_t>(H_lat) * (i_cnt / 32);

        std::vector<uint8_t> tw1(E * w1_e), ts1(E * s1_e), tw2(E * w2_e), ts2(E * s2_e);
        parallel_for(E, 6, [&](int e0, int e1) {
            for (int e = e0; e < e1; ++e) {
                const std::string ep = mp + ".experts." + std::to_string(e);
                const auto * w1_src = static_cast<const uint8_t *>(st.data_ptr(ep + ".w1.weight"));
                const auto * s1_src = static_cast<const uint8_t *>(st.data_ptr(ep + ".w1.weight_scale"));
                const auto * w2_src = static_cast<const uint8_t *>(st.data_ptr(ep + ".w2.weight"));
                const auto * s2_src = static_cast<const uint8_t *>(st.data_ptr(ep + ".w2.weight_scale"));
                std::memcpy(tw1.data() + e * w1_e, w1_src + static_cast<size_t>(i_off) * (H_lat / 2), w1_e);
                std::memcpy(ts1.data() + e * s1_e, s1_src + static_cast<size_t>(i_off) * (H_lat / 32), s1_e);
                for (int r = 0; r < H_lat; ++r) {
                    std::memcpy(tw2.data() + e * w2_e + r * (i_cnt / 2),
                                w2_src + r * (I_full / 2) + (i_off / 2), i_cnt / 2);
                    std::memcpy(ts2.data() + e * s2_e + r * (i_cnt / 32),
                                s2_src + r * (I_full / 32) + (i_off / 32), i_cnt / 32);
                }
            }
        });

        m.w1_vram = static_cast<uint8_t *>(alloc_gpu(dev, tw1.size()));
        m.s1_vram = static_cast<uint8_t *>(alloc_gpu(dev, ts1.size()));
        m.w2_vram = static_cast<uint8_t *>(alloc_gpu(dev, tw2.size()));
        m.s2_vram = static_cast<uint8_t *>(alloc_gpu(dev, ts2.size()));
        HIP_CHECK(hipSetDevice(dev));
        HIP_CHECK(hipMemcpy(m.w1_vram, tw1.data(), tw1.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(m.s1_vram, ts1.data(), ts1.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(m.w2_vram, tw2.data(), tw2.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(m.s2_vram, ts2.data(), ts2.size(), hipMemcpyHostToDevice));
    }
    mtp_loaded_ = true;
    return true;
}

bool ModelWeights::load_golden_subset(const std::string & model_dir, std::string & err) {
    free_all();
    dual_gpu_ = false;
    gdp_is_fp8_ = true;
    if (const char * e = std::getenv("NEMOCHONK_GDP_FP8")) gdp_is_fp8_ = (std::atoi(e) != 0);
    moe_proj_is_fp8_ = true;
    if (const char * e = std::getenv("NEMOCHONK_MOE_PROJ_FP8")) moe_proj_is_fp8_ = (std::atoi(e) != 0);
    auto t0 = std::chrono::steady_clock::now();

    SafetensorsModel st;
    if (!st.open(model_dir, err)) return false;

    plan_ = SplitPlan{};
    auto specs = build_block_specs(plan_);
    blocks_.resize(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) blocks_[i].spec = specs[i];

    const size_t emb_bytes = static_cast<size_t>(ModelConfig::VOCAB_SIZE) * ModelConfig::DIM * sizeof(uint16_t);
    if (!arena2_anon_.alloc_anon_ram(emb_bytes)) {
        err = "Failed to allocate Arena 2 for golden subset";
        return false;
    }
    tok_embeddings_host_ = static_cast<uint16_t *>(arena2_anon_.ptr);
    std::memcpy(tok_embeddings_host_, st.data_ptr("tok_embeddings.weight"), emb_bytes);

    if (!load_block_single(st, blocks_[0], err)) return false;
    if (!load_block_single(st, blocks_[3], err)) return false;
    if (!load_mtp(st, false, err)) return false;

    load_read_factors(st, "wide_residual_readout.read_logit", readout_f_);
    upload_bf16_rows(0, st, "norm.weight", 0, 1, ModelConfig::DIM, final_norm_w_[0]);
    st.close();

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("Loaded golden subset (Block 0 + Block 3 + MTP) in %.2f s\n", sec);
    return true;
}

bool ModelWeights::load_full(const std::string & model_dir, const SplitPlan & plan, std::string & err) {
    free_all();
    dual_gpu_ = true;
    plan_     = plan;
    gdp_is_fp8_ = true;
    if (const char * e = std::getenv("NEMOCHONK_GDP_FP8")) gdp_is_fp8_ = (std::atoi(e) != 0);
    moe_proj_is_fp8_ = true;
    if (const char * e = std::getenv("NEMOCHONK_MOE_PROJ_FP8")) moe_proj_is_fp8_ = (std::atoi(e) != 0);
    auto t0 = std::chrono::steady_clock::now();

    SafetensorsModel st;
    if (!st.open(model_dir, err)) return false;

    auto specs = build_block_specs(plan_);
    blocks_.resize(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) blocks_[i].spec = specs[i];

    const size_t emb_bytes    = static_cast<size_t>(ModelConfig::VOCAB_SIZE) * ModelConfig::DIM * sizeof(uint16_t);
    const size_t arena1_bytes = static_cast<size_t>(plan_.arena1_moe_layers) * kMoeLayerTotalBytes;
    const size_t arena2_bytes = static_cast<size_t>(plan_.arena2_moe_layers) * kMoeLayerTotalBytes + emb_bytes;

    std::printf("Allocating Host Arena 1 (GTT Mapped: %.2f GiB) and Arena 2 (Anon RAM: %.2f GiB)...\n",
                arena1_bytes / (1024.0 * 1024.0 * 1024.0),
                arena2_bytes / (1024.0 * 1024.0 * 1024.0));
    if (!arena1_gtt_.alloc_gtt_mapped(arena1_bytes)) {
        err = "Failed to allocate Host Arena 1 (GTT Mapped)";
        return false;
    }
    if (!arena2_anon_.alloc_anon_ram(arena2_bytes)) {
        err = "Failed to allocate Host Arena 2 (Anon RAM)";
        return false;
    }

    uint8_t * a1_cur = static_cast<uint8_t *>(arena1_gtt_.ptr);
    uint8_t * a2_cur = static_cast<uint8_t *>(arena2_anon_.ptr);

    tok_embeddings_host_ = reinterpret_cast<uint16_t *>(a2_cur);
    std::memcpy(tok_embeddings_host_, st.data_ptr("tok_embeddings.weight"), emb_bytes);
    a2_cur += emb_bytes;

    for (size_t i = 0; i < blocks_.size(); ++i) {
        if (!load_block_dual(st, blocks_[i], a1_cur, a2_cur, err)) return false;
        if ((i + 1) % 8 == 0 || i + 1 == blocks_.size()) {
            std::printf("  loaded %zu / %zu blocks (BIA-TP dual-GPU)...\n", i + 1, blocks_.size());
            std::fflush(stdout);
        }
    }

    if (plan_.enable_mtp) {
        if (!load_mtp(st, true, err)) return false;
        std::printf("  loaded mtp_layers.0 (BIA-TP dual-GPU, BF16 KV)...\n");
    }

    load_read_factors(st, "wide_residual_readout.read_logit", readout_f_);
    lm_head_is_fp8_ = true;
    if (const char * env_fp8 = std::getenv("NEMOCHONK_LM_HEAD_FP8")) {
        lm_head_is_fp8_ = (std::atoi(env_fp8) != 0);
    }
    for (int dev = 0; dev < 2; ++dev) {
        upload_bf16_rows(dev, st, "norm.weight", 0, 1, ModelConfig::DIM, final_norm_w_[dev]);
        lm_head_off_[dev]  = (dev == 0) ? 0 : plan_.lm_head_vocab[0];
        lm_head_rows_[dev] = plan_.lm_head_vocab[dev];
        if (lm_head_is_fp8_) {
            upload_bf16_rows_as_fp8(dev, st, "output.weight", lm_head_off_[dev], lm_head_rows_[dev], ModelConfig::DIM, lm_head_fp8_[dev]);
        } else {
            upload_bf16_rows(dev, st, "output.weight", lm_head_off_[dev], lm_head_rows_[dev], ModelConfig::DIM, lm_head_w_[dev]);
        }
    }

    st.close();

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    GpuInfo g0 = query_gpu_info(0);
    GpuInfo g1 = query_gpu_info(1);
    std::printf("Full BIA-TP model loaded in %.2f s | VRAM free: GPU0=%.0f MiB, GPU1=%.0f MiB | GTT used=%.2f GiB\n",
                sec,
                g0.free_vram / (1024.0 * 1024.0),
                g1.free_vram / (1024.0 * 1024.0),
                g1.gtt_used / (1024.0 * 1024.0 * 1024.0));
    return true;
}

} // namespace nemochonk
