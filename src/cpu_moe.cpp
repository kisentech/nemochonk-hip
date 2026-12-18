#include "nemochonk/cpu_moe.hpp"

#include "nemochonk/wtile_mxfp4.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace nemochonk {

namespace {

inline void quantize_block32_q8_eo(const float * __restrict__ src,
                                   int8_t * __restrict__ dst_q,
                                   float & dst_sc) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float a = std::fabs(src[i]);
        if (a > amax) amax = a;
    }
    const float sc = amax / 127.0f;
    dst_sc = sc;
    if (sc == 0.0f) {
        std::memset(dst_q, 0, 32);
        return;
    }
    const float inv = 127.0f / amax;
    // Store 16 even indices [0,2,4..30] in dst_q[0..15] and 16 odd indices [1,3,5..31] in dst_q[16..31]
    // so MXFP4 low-nibble / high-nibble vectors dot directly without unpacklo/unpackhi!
    for (int i = 0; i < 16; ++i) {
        int qe = static_cast<int>(std::nearbyint(src[2 * i] * inv));
        int qo = static_cast<int>(std::nearbyint(src[2 * i + 1] * inv));
        if (qe > 127) qe = 127; else if (qe < -127) qe = -127;
        if (qo > 127) qo = 127; else if (qo < -127) qo = -127;
        dst_q[i]      = static_cast<int8_t>(qe);
        dst_q[16 + i] = static_cast<int8_t>(qo);
    }
}

// Fast AVX2 vpmaddubsw/vpmaddwd 4-row MXFP4 x Q8 (even/odd split) dot product!
inline void dot_mxfp4_q8_4rows_avx2(const int8_t * __restrict__ x_q8,
                                    const float * __restrict__ x_sc,
                                    const uint8_t * __restrict__ w0, const uint8_t * __restrict__ s0,
                                    const uint8_t * __restrict__ w1, const uint8_t * __restrict__ s1,
                                    const uint8_t * __restrict__ w2, const uint8_t * __restrict__ s2,
                                    const uint8_t * __restrict__ w3, const uint8_t * __restrict__ s3,
                                    int K, float out4[4]) {
    static const __m256i kAbsLut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, 1, 2, 3, 4, 6, 8, 12));
    static const __m256i kSgnLut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 1, 1, 1, 1, 1, 1,
        0, -1, -1, -1, -1, -1, -1, -1));
    const __m128i kMask128 = _mm_set1_epi8(0x0F);
    const __m256i kOnes16  = _mm256_set1_epi16(1);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    const int K_groups = K >> 5; // K / 32

    auto dot_group = [&](const uint8_t * wp, uint8_t sb, __m256i xq, float xsc_half, __m256 & acc) {
        const float sc = ue8m0_to_f32(sb) * xsc_half;
        const __m128i raw128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wp));
        const __m128i lo128  = _mm_and_si128(raw128, kMask128);
        const __m128i hi128  = _mm_and_si128(_mm_srli_epi16(raw128, 4), kMask128);
        const __m256i nibs   = _mm256_set_m128i(hi128, lo128);

        const __m256i abs_w  = _mm256_shuffle_epi8(kAbsLut, nibs);
        const __m256i sgn_w  = _mm256_shuffle_epi8(kSgnLut, nibs);
        const __m256i sx     = _mm256_sign_epi8(xq, sgn_w);
        const __m256i prod16 = _mm256_maddubs_epi16(abs_w, sx);
        const __m256i sum32  = _mm256_madd_epi16(prod16, kOnes16);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum32), _mm256_set1_ps(sc), acc);
    };

    for (int g = 0; g < K_groups; ++g) {
        const float xsc_raw = x_sc[g];
        if (xsc_raw == 0.0f) continue; // Skip all-zero ReLU^2 blocks without touching DDR4!
        const int off = g * 16;
        if (g + 4 < K_groups) {
            _mm_prefetch(reinterpret_cast<const char *>(w0 + off + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(w1 + off + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(w2 + off + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(w3 + off + 64), _MM_HINT_T0);
        }
        const __m256i xq = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x_q8 + g * 32));
        const float xsc_half = xsc_raw * 0.5f;
        dot_group(w0 + off, s0[g], xq, xsc_half, acc0);
        dot_group(w1 + off, s1[g], xq, xsc_half, acc1);
        dot_group(w2 + off, s2[g], xq, xsc_half, acc2);
        dot_group(w3 + off, s3[g], xq, xsc_half, acc3);
    }

    auto hsum = [](__m256 v) -> float {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        __m128 sh = _mm_movehdup_ps(s4);
        __m128 s2 = _mm_add_ps(s4, sh);
        return _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(sh, s2)));
    };
    out4[0] = hsum(acc0);
    out4[1] = hsum(acc1);
    out4[2] = hsum(acc2);
    out4[3] = hsum(acc3);
}

// P1 Prefill kernel: unpack 1 MXFP4 weight row ONCE and dot against up to 4 tokens simultaneously!
// Amortizes vpshufb/unpack/scale across 4 tokens with zero YMM register spill and bit-exact FMA order.
inline void dot_mxfp4_q8_1row_ntok_avx2(const int8_t * const xq_ptrs[4],
                                        const float * const xs_ptrs[4],
                                        int n_tok,
                                        const uint8_t * __restrict__ w,
                                        const uint8_t * __restrict__ s,
                                        int K, float out[4]) {
    static const __m256i kAbsLut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, 1, 2, 3, 4, 6, 8, 12));
    static const __m256i kSgnLut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 1, 1, 1, 1, 1, 1,
        0, -1, -1, -1, -1, -1, -1, -1));
    const __m128i kMask128 = _mm_set1_epi8(0x0F);
    const __m256i kOnes16  = _mm256_set1_epi16(1);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    const int K_groups = K >> 5;
    for (int g = 0; g < K_groups; ++g) {
        const float xs0 = xs_ptrs[0][g];
        const float xs1 = (n_tok > 1) ? xs_ptrs[1][g] : 0.0f;
        const float xs2 = (n_tok > 2) ? xs_ptrs[2][g] : 0.0f;
        const float xs3 = (n_tok > 3) ? xs_ptrs[3][g] : 0.0f;
        if (xs0 == 0.0f && xs1 == 0.0f && xs2 == 0.0f && xs3 == 0.0f) continue;

        const float wsc_half = ue8m0_to_f32(s[g]) * 0.5f;
        const __m128i raw128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w + g * 16));
        const __m128i lo128  = _mm_and_si128(raw128, kMask128);
        const __m128i hi128  = _mm_and_si128(_mm_srli_epi16(raw128, 4), kMask128);
        const __m256i nibs   = _mm256_set_m128i(hi128, lo128);
        const __m256i abs_w  = _mm256_shuffle_epi8(kAbsLut, nibs);
        const __m256i sgn_w  = _mm256_shuffle_epi8(kSgnLut, nibs);

        auto accum_tok = [&](const int8_t * xqp, float xs, __m256 & acc) {
            const __m256i xq     = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xqp + g * 32));
            const __m256i sx     = _mm256_sign_epi8(xq, sgn_w);
            const __m256i prod16 = _mm256_maddubs_epi16(abs_w, sx);
            const __m256i sum32  = _mm256_madd_epi16(prod16, kOnes16);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum32), _mm256_set1_ps(wsc_half * xs), acc);
        };
        if (xs0 != 0.0f) accum_tok(xq_ptrs[0], xs0, acc0);
        if (xs1 != 0.0f) accum_tok(xq_ptrs[1], xs1, acc1);
        if (xs2 != 0.0f) accum_tok(xq_ptrs[2], xs2, acc2);
        if (xs3 != 0.0f) accum_tok(xq_ptrs[3], xs3, acc3);
    }

    auto hsum = [](__m256 v) -> float {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        __m128 sh = _mm_movehdup_ps(s4);
        __m128 s2 = _mm_add_ps(s4, sh);
        return _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(sh, s2)));
    };
    out[0] = hsum(acc0);
    if (n_tok > 1) out[1] = hsum(acc1);
    if (n_tok > 2) out[2] = hsum(acc2);
    if (n_tok > 3) out[3] = hsum(acc3);
}

inline float clamped_relu2_scalar(float v) {
    if (v <= 0.0f) return 0.0f; // tanh(v*0.0625) <= 0 => ReLU^2 is identically 0!
    float c = 16.0f * std::tanh(v * 0.0625f);
    float c_bf16 = bf16_to_f32(f32_to_bf16(c));
    return bf16_to_f32(f32_to_bf16(c_bf16 * c_bf16));
}

} // namespace

CpuMoePool::CpuMoePool(int num_threads) {
    if (num_threads < 1) num_threads = 1;
    num_threads_ = num_threads;
    // Main calling thread participates as tid=0; spawn only (num_threads - 1) helper threads!
    workers_.reserve(num_threads_ - 1);
    for (int i = 1; i < num_threads_; ++i) {
        workers_.emplace_back(&CpuMoePool::worker_loop, this, i);
    }
    async_thread_ = std::thread([this]() {
        std::unique_lock<std::mutex> lk(async_mtx_);
        while (true) {
            async_cv_.wait(lk, [&]() { return async_stop_ || async_has_job_; });
            if (async_stop_) break;
            Job job = pending_job_;
            async_has_job_ = false;
            lk.unlock();

            run_sync(job.layer, job.latent_bf16, job.topk_ids, job.topk_w,
                     job.out_bf16, job.T, job.K_top, job.H_lat, job.I_exp,
                     job.k_start, job.k_end);

            async_done_.store(true, std::memory_order_release);
            lk.lock();
        }
    });
}

CpuMoePool::~CpuMoePool() {
    {
        std::lock_guard<std::mutex> lk(async_mtx_);
        async_stop_ = true;
    }
    async_cv_.notify_all();
    if (async_thread_.joinable()) async_thread_.join();

    stop_.store(true, std::memory_order_release);
    gen_.fetch_add(1, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(wake_mtx_);
    }
    wake_cv_.notify_all();
    for (auto & th : workers_) {
        if (th.joinable()) th.join();
    }
}

void CpuMoePool::worker_loop(int tid) {
    uint64_t local_gen = 0;
    while (true) {
        // Spin briefly (~2 ms) so active decode layers wake in <1 us with zero mutex traffic,
        // then park on wake_cv_ so idle server / Arena 1 prefill burns 0% CPU.
        uint64_t g = gen_.load(std::memory_order_acquire);
        int spins = 0;
        while (g == local_gen) {
            if (stop_.load(std::memory_order_acquire)) return;
            if (++spins < 16000) {
                _mm_pause();
            } else {
                std::unique_lock<std::mutex> lk(wake_mtx_);
                sleeping_.fetch_add(1, std::memory_order_acq_rel);
                wake_cv_.wait(lk, [&]() {
                    return stop_.load(std::memory_order_acquire) ||
                           gen_.load(std::memory_order_acquire) != local_gen;
                });
                sleeping_.fetch_sub(1, std::memory_order_acq_rel);
                spins = 0;
            }
            g = gen_.load(std::memory_order_acquire);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        local_gen = g;

        execute_stage(tid, active_job_);
        remaining_.fetch_sub(1, std::memory_order_release);
    }
}

void CpuMoePool::execute_stage(int tid, const Job & job) {
    const int nthreads = num_threads_;
    const int T     = job.T;
    const int K_top = job.K_top;
    const int k_beg = job.k_start;
    const int k_end = job.k_end;
    const int k_cnt = k_end - k_beg;
    const int H_lat = job.H_lat;
    const int I_exp = job.I_exp;

    if (job.stage == 0) {
        // Stage 0: w1 [I_exp, H_lat] + clamped_relu2 + immediate block-32 q8 quantization of h!
        const size_t w1_stride = static_cast<size_t>(I_exp) * (H_lat / 2);
        const size_t s1_stride = static_cast<size_t>(I_exp) * (H_lat / 32);
        const int blocks_per_exp = I_exp / 32;
        const int row_bytes = H_lat / 2;
        const int scl_bytes = H_lat / 32;
        float tmp32[32];

        if (T >= 2) {
            // P1: Expert-grouped Stage 0. Each work item is (active_expert, 32-row block = 12 KB w1)
            // so the 32 rows of w1 load from DDR4 into L1d ONCE and are reused across all tokens for that expert!
            const int n_act = static_cast<int>(active_experts_.size());
            const int total_items = n_act * blocks_per_exp;
            const int it0 = (total_items * tid) / nthreads;
            const int it1 = (total_items * (tid + 1)) / nthreads;
            for (int it = it0; it < it1; ++it) {
                const int eid = active_experts_[it / blocks_per_exp];
                const int blk = it % blocks_per_exp;
                const int i0  = blk * 32;
                const int beg = exp_off_[eid];
                const int end = exp_off_[eid + 1];
                const uint8_t * wp_base = job.layer.w1_all + static_cast<size_t>(eid) * w1_stride + static_cast<size_t>(i0) * row_bytes;
                const uint8_t * sp_base = job.layer.s1_all + static_cast<size_t>(eid) * s1_stride + static_cast<size_t>(i0) * scl_bytes;

                float tmp4x32[4][32];
                for (int base = beg; base < end; base += 4) {
                    const int n_tok = std::min(4, end - base);
                    int tks[4];
                    const int8_t * xq_ptrs[4];
                    const float *  xs_ptrs[4];
                    for (int u = 0; u < n_tok; ++u) {
                        tks[u] = exp_tks_[base + u];
                        int t  = tks[u] / K_top;
                        xq_ptrs[u] = x_q8_.data() + static_cast<size_t>(t) * H_lat;
                        xs_ptrs[u] = x_sc_.data() + static_cast<size_t>(t) * (H_lat / 32);
                    }
                    if (n_tok == 1) {
                        for (int r = 0; r < 32; r += 4) {
                            const uint8_t * wp = wp_base + static_cast<size_t>(r) * row_bytes;
                            const uint8_t * sp = sp_base + static_cast<size_t>(r) * scl_bytes;
                            float out4[4];
                            dot_mxfp4_q8_4rows_avx2(xq_ptrs[0], xs_ptrs[0],
                                                    wp + 0 * row_bytes, sp + 0 * scl_bytes,
                                                    wp + 1 * row_bytes, sp + 1 * scl_bytes,
                                                    wp + 2 * row_bytes, sp + 2 * scl_bytes,
                                                    wp + 3 * row_bytes, sp + 3 * scl_bytes,
                                                    H_lat, out4);
                            tmp4x32[0][r + 0] = clamped_relu2_scalar(out4[0]);
                            tmp4x32[0][r + 1] = clamped_relu2_scalar(out4[1]);
                            tmp4x32[0][r + 2] = clamped_relu2_scalar(out4[2]);
                            tmp4x32[0][r + 3] = clamped_relu2_scalar(out4[3]);
                        }
                    } else {
                        for (int r = 0; r < 32; ++r) {
                            float out_t[4];
                            dot_mxfp4_q8_1row_ntok_avx2(xq_ptrs, xs_ptrs, n_tok,
                                                        wp_base + static_cast<size_t>(r) * row_bytes,
                                                        sp_base + static_cast<size_t>(r) * scl_bytes,
                                                        H_lat, out_t);
                            for (int u = 0; u < n_tok; ++u) {
                                tmp4x32[u][r] = clamped_relu2_scalar(out_t[u]);
                            }
                        }
                    }
                    for (int u = 0; u < n_tok; ++u) {
                        int8_t * hq_dst = h_q8_.data() + static_cast<size_t>(tks[u]) * I_exp + i0;
                        float &  hs_dst = h_sc_[static_cast<size_t>(tks[u]) * blocks_per_exp + blk];
                        quantize_block32_q8_eo(tmp4x32[u], hq_dst, hs_dst);
                    }
                }
            }
        } else {
            const int total_blocks = k_cnt * blocks_per_exp;
            const int b0 = (total_blocks * tid) / nthreads;
            const int b1 = (total_blocks * (tid + 1)) / nthreads;
            const int8_t * xq = x_q8_.data();
            const float *  xs = x_sc_.data();
            for (int b = b0; b < b1; ++b) {
                const int tk  = k_beg + (b / blocks_per_exp);
                const int blk = b % blocks_per_exp;
                const int eid = job.topk_ids[tk];
                const int i0  = blk * 32;

                const uint8_t * wp_base = job.layer.w1_all + static_cast<size_t>(eid) * w1_stride;
                const uint8_t * sp_base = job.layer.s1_all + static_cast<size_t>(eid) * s1_stride;

                for (int r = 0; r < 32; r += 4) {
                    const int i = i0 + r;
                    const uint8_t * wp = wp_base + static_cast<size_t>(i) * row_bytes;
                    const uint8_t * sp = sp_base + static_cast<size_t>(i) * scl_bytes;
                    float out4[4];
                    dot_mxfp4_q8_4rows_avx2(xq, xs,
                                            wp + 0 * row_bytes, sp + 0 * scl_bytes,
                                            wp + 1 * row_bytes, sp + 1 * scl_bytes,
                                            wp + 2 * row_bytes, sp + 2 * scl_bytes,
                                            wp + 3 * row_bytes, sp + 3 * scl_bytes,
                                            H_lat, out4);
                    tmp32[r + 0] = clamped_relu2_scalar(out4[0]);
                    tmp32[r + 1] = clamped_relu2_scalar(out4[1]);
                    tmp32[r + 2] = clamped_relu2_scalar(out4[2]);
                    tmp32[r + 3] = clamped_relu2_scalar(out4[3]);
                }
                int8_t * hq_dst = h_q8_.data() + static_cast<size_t>(tk) * I_exp + i0;
                float &  hs_dst = h_sc_[static_cast<size_t>(tk) * blocks_per_exp + blk];
                quantize_block32_q8_eo(tmp32, hq_dst, hs_dst);
            }
        }
    } else if (job.stage == 1) {
        const size_t w2_stride = static_cast<size_t>(H_lat) * (I_exp / 2);
        const size_t s2_stride = static_cast<size_t>(H_lat) * (I_exp / 32);
        const int row_bytes = I_exp / 2;
        const int scl_bytes = I_exp / 32;
        const int h_sc_stride = I_exp / 32;

        if (T >= 2) {
            // P1: Expert-grouped Stage 1a. Each work item is (active_expert, 8-row block = 16 KB w2)
            // so the 8 rows of w2 load from DDR4 into L1d ONCE and are reused across all tokens for that expert!
            const int d_blocks = H_lat / 8;
            const int n_act    = static_cast<int>(active_experts_.size());
            const int total_items = n_act * d_blocks;
            const int it0 = (total_items * tid) / nthreads;
            const int it1 = (total_items * (tid + 1)) / nthreads;
            for (int it = it0; it < it1; ++it) {
                const int eid = active_experts_[it / d_blocks];
                const int d0  = (it % d_blocks) * 8;
                const int beg = exp_off_[eid];
                const int end = exp_off_[eid + 1];
                const uint8_t * wp_base = job.layer.w2_all + static_cast<size_t>(eid) * w2_stride + static_cast<size_t>(d0) * row_bytes;
                const uint8_t * sp_base = job.layer.s2_all + static_cast<size_t>(eid) * s2_stride + static_cast<size_t>(d0) * scl_bytes;

                for (int base = beg; base < end; base += 4) {
                    const int n_tok = std::min(4, end - base);
                    int tks[4];
                    float wts[4];
                    const int8_t * hq_ptrs[4];
                    const float *  hs_ptrs[4];
                    for (int u = 0; u < n_tok; ++u) {
                        tks[u]     = exp_tks_[base + u];
                        wts[u]     = job.topk_w[tks[u]];
                        hq_ptrs[u] = h_q8_.data() + static_cast<size_t>(tks[u]) * I_exp;
                        hs_ptrs[u] = h_sc_.data() + static_cast<size_t>(tks[u]) * h_sc_stride;
                    }
                    if (n_tok == 1) {
                        float * dst = grp_y_.data() + static_cast<size_t>(tks[0]) * H_lat + d0;
                        for (int r = 0; r < 8; r += 4) {
                            const uint8_t * wp = wp_base + static_cast<size_t>(r) * row_bytes;
                            const uint8_t * sp = sp_base + static_cast<size_t>(r) * scl_bytes;
                            float out4[4];
                            dot_mxfp4_q8_4rows_avx2(hq_ptrs[0], hs_ptrs[0],
                                                    wp + 0 * row_bytes, sp + 0 * scl_bytes,
                                                    wp + 1 * row_bytes, sp + 1 * scl_bytes,
                                                    wp + 2 * row_bytes, sp + 2 * scl_bytes,
                                                    wp + 3 * row_bytes, sp + 3 * scl_bytes,
                                                    I_exp, out4);
                            dst[r + 0] = wts[0] * out4[0];
                            dst[r + 1] = wts[0] * out4[1];
                            dst[r + 2] = wts[0] * out4[2];
                            dst[r + 3] = wts[0] * out4[3];
                        }
                    } else {
                        for (int r = 0; r < 8; ++r) {
                            float out_t[4];
                            dot_mxfp4_q8_1row_ntok_avx2(hq_ptrs, hs_ptrs, n_tok,
                                                        wp_base + static_cast<size_t>(r) * row_bytes,
                                                        sp_base + static_cast<size_t>(r) * scl_bytes,
                                                        I_exp, out_t);
                            for (int u = 0; u < n_tok; ++u) {
                                grp_y_[static_cast<size_t>(tks[u]) * H_lat + d0 + r] = wts[u] * out_t[u];
                            }
                        }
                    }
                }
            }
        } else {
            // Decode (T == 1): direct deterministic fixed-order sum over k_i in [k_beg, k_end)
            const int total_out4 = H_lat / 4;
            const int g0 = (total_out4 * tid) / nthreads;
            const int g1 = (total_out4 * (tid + 1)) / nthreads;
            for (int g = g0; g < g1; ++g) {
                const int d = g * 4;
                float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int k_i = k_beg; k_i < k_end; ++k_i) {
                    const int eid = job.topk_ids[k_i];
                    const float wt = job.topk_w[k_i];
                    const int8_t * hq = h_q8_.data() + static_cast<size_t>(k_i) * I_exp;
                    const float *  hs = h_sc_.data() + static_cast<size_t>(k_i) * h_sc_stride;
                    const uint8_t * wp = job.layer.w2_all + static_cast<size_t>(eid) * w2_stride + static_cast<size_t>(d) * row_bytes;
                    const uint8_t * sp = job.layer.s2_all + static_cast<size_t>(eid) * s2_stride + static_cast<size_t>(d) * scl_bytes;
                    float out4[4];
                    dot_mxfp4_q8_4rows_avx2(hq, hs,
                                            wp + 0 * row_bytes, sp + 0 * scl_bytes,
                                            wp + 1 * row_bytes, sp + 1 * scl_bytes,
                                            wp + 2 * row_bytes, sp + 2 * scl_bytes,
                                            wp + 3 * row_bytes, sp + 3 * scl_bytes,
                                            I_exp, out4);
                    total[0] += wt * out4[0];
                    total[1] += wt * out4[1];
                    total[2] += wt * out4[2];
                    total[3] += wt * out4[3];
                }
                uint16_t * dst = job.out_bf16 + d;
                dst[0] = f32_to_bf16(total[0]);
                dst[1] = f32_to_bf16(total[1]);
                dst[2] = f32_to_bf16(total[2]);
                dst[3] = f32_to_bf16(total[3]);
            }
        }
    } else {
        // Stage 2 (T >= 2): deterministic reduction in exact k_i = k_beg..k_end-1 order -> BF16
        const int t0 = (T * tid) / nthreads;
        const int t1 = (T * (tid + 1)) / nthreads;
        for (int t = t0; t < t1; ++t) {
            uint16_t * dst = job.out_bf16 + static_cast<size_t>(t) * H_lat;
            for (int d = 0; d < H_lat; ++d) {
                float sum = 0.0f;
                for (int k_i = k_beg; k_i < k_end; ++k_i) {
                    sum += grp_y_[static_cast<size_t>(t * K_top + k_i) * H_lat + d];
                }
                dst[d] = f32_to_bf16(sum);
            }
        }
    }
}

void CpuMoePool::run_sync(const CpuMoeLayerView & layer,
                          const uint16_t * latent_bf16,
                          const int32_t * topk_ids,
                          const float * topk_w,
                          uint16_t * out_bf16,
                          int T, int K_top, int H_lat, int I_exp,
                          int k_start, int k_end) {
    if (k_end < 0) k_end = K_top;
    x_q8_.resize(static_cast<size_t>(T) * H_lat);
    x_sc_.resize(static_cast<size_t>(T) * (H_lat / 32));
    h_q8_.resize(static_cast<size_t>(T) * K_top * I_exp);
    h_sc_.resize(static_cast<size_t>(T) * K_top * (I_exp / 32));

    float tmp32[32];
    for (int t = 0; t < T; ++t) {
        for (int g = 0; g < H_lat / 32; ++g) {
            const uint16_t * src = latent_bf16 + static_cast<size_t>(t) * H_lat + g * 32;
            for (int i = 0; i < 32; ++i) tmp32[i] = bf16_to_f32(src[i]);
            quantize_block32_q8_eo(tmp32, x_q8_.data() + static_cast<size_t>(t) * H_lat + g * 32,
                                   x_sc_[static_cast<size_t>(t) * (H_lat / 32) + g]);
        }
    }

    if (T >= 2) {
        constexpr int kNumExp = 512;
        const int k_cnt = k_end - k_start;
        exp_off_.assign(kNumExp + 1, 0);
        for (int t = 0; t < T; ++t) {
            for (int k = k_start; k < k_end; ++k) {
                int eid = topk_ids[t * K_top + k];
                if (eid >= 0 && eid < kNumExp) ++exp_off_[eid + 1];
            }
        }
        active_experts_.clear();
        active_experts_.reserve(kNumExp);
        for (int e = 0; e < kNumExp; ++e) {
            if (exp_off_[e + 1] > 0) active_experts_.push_back(e);
            exp_off_[e + 1] += exp_off_[e];
        }
        exp_tks_.resize(static_cast<size_t>(T) * k_cnt);
        int32_t cur[kNumExp];
        std::memcpy(cur, exp_off_.data(), kNumExp * sizeof(int32_t));
        for (int t = 0; t < T; ++t) {
            for (int k = k_start; k < k_end; ++k) {
                int tk  = t * K_top + k;
                int eid = topk_ids[tk];
                if (eid >= 0 && eid < kNumExp) exp_tks_[cur[eid]++] = tk;
            }
        }
        grp_y_.resize(static_cast<size_t>(T) * K_top * H_lat);
    }

    auto dispatch = [&](int stage) {
        active_job_.layer       = layer;
        active_job_.latent_bf16 = latent_bf16;
        active_job_.topk_ids    = topk_ids;
        active_job_.topk_w      = topk_w;
        active_job_.out_bf16    = out_bf16;
        active_job_.T           = T;
        active_job_.K_top       = K_top;
        active_job_.k_start     = k_start;
        active_job_.k_end       = k_end;
        active_job_.H_lat       = H_lat;
        active_job_.I_exp       = I_exp;
        active_job_.stage       = stage;
        const int n_helpers = static_cast<int>(workers_.size());
        if (n_helpers > 0) {
            remaining_.store(n_helpers, std::memory_order_release);
            gen_.fetch_add(1, std::memory_order_release);
            if (sleeping_.load(std::memory_order_acquire) > 0) {
                std::lock_guard<std::mutex> lk(wake_mtx_);
                wake_cv_.notify_all();
            }
        }
        // Main thread executes tid=0 directly (zero extra spin-wait thread on 6-core CPU!)
        execute_stage(0, active_job_);
        while (remaining_.load(std::memory_order_acquire) > 0) {
            _mm_pause();
        }
    };

    dispatch(0);
    dispatch(1);
    if (T >= 2) {
        dispatch(2);
    }
}

void CpuMoePool::submit_async(const CpuMoeLayerView & layer,
                              const uint16_t * latent_bf16,
                              const int32_t * topk_ids,
                              const float * topk_w,
                              uint16_t * out_bf16,
                              int T, int K_top, int H_lat, int I_exp,
                              int k_start, int k_end) {
    if (k_end < 0) k_end = K_top;
    {
        std::lock_guard<std::mutex> lk(async_mtx_);
        pending_job_.layer       = layer;
        pending_job_.latent_bf16 = latent_bf16;
        pending_job_.topk_ids    = topk_ids;
        pending_job_.topk_w      = topk_w;
        pending_job_.out_bf16    = out_bf16;
        pending_job_.T           = T;
        pending_job_.K_top       = K_top;
        pending_job_.k_start     = k_start;
        pending_job_.k_end       = k_end;
        pending_job_.H_lat       = H_lat;
        pending_job_.I_exp       = I_exp;
        async_has_job_           = true;
        async_done_.store(false, std::memory_order_release);
    }
    async_cv_.notify_one();
}

void CpuMoePool::wait() {
    while (!async_done_.load(std::memory_order_acquire)) {
        _mm_pause();
    }
}

} // namespace nemochonk
