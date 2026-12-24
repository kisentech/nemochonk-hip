#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "nemochonk/config.hpp"
#include "nemochonk/engine.hpp"
#include "nemochonk/hip_utils.hpp"
#include "nemochonk/json.hpp"
#include "nemochonk/model.hpp"
#include "nemochonk/safetensors.hpp"
#include "nemochonk/server.hpp"
#include "nemochonk/tokenizer_tekken.hpp"
#include "nemochonk/wtile_mxfp4.hpp"

using namespace nemochonk;

namespace {

void print_usage(const char * prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --model <dir>             Model directory (default: $MODEL_DIR or ./NemoChonk-Nano-95B-A7B-Preview)\n"
        "  --ctx <n>                 Context length (default: 32768 for Phase 2 / 131072 for probe)\n"
        "  --threads <n>             CPU MoE threads (default: 6)\n"
        "  --probe                   Probe GPUs, GTT, safetensors shapes, and memory budget\n"
        "  --self-test               Run Phase 1 self-tests (Tekken v15, MXFP4/FP8 CPU vs GPU, Arenas)\n"
        "  --verify-golden           Run Phase 2 single-layer golden verification (~3s)\n"
        "  --bench-micro             Microbenchmark CPU MoE, GPU MoE, GEMV, AR, and H2 DMA (~2s)\n"
        "  --golden <dir>            Golden directory (default: bench/golden)\n"
        "  --chat                    Run full-model generation (use with --prompt)\n"
        "  --serve                   Start OpenAI-compatible HTTP/SSE server\n"
        "  --host <addr>             Server bind address (default: 127.0.0.1)\n"
        "  --port <n>                Server port (default: 8080)\n"
        "  --api-key-file <path>     Path to API key file (e.g., ../api.key)\n"
        "  --prompt <text>           User prompt text\n"
        "  --max-tokens <n>          Max tokens to generate (default: 128 for --chat, 8192 for --serve)\n"
        "  --temp <f>                Sampling temperature (default: 1.0, 0 for greedy)\n"
        "  --top-p <f>               top_p (default: 1.0)\n"
        "  --min-p <f>               min_p (default: 0.005)\n"
        "  --reasoning-effort <s>    low | high | max (default: low for --chat, high for --serve)\n"
        "  --determinism-test        Run greedy generation twice and assert 0/N token mismatch\n"
        "  --routing-stats           Measure 4-token unique expert union for MTP analysis\n"
        "  --mtp                     Enable native 3-token MTP (mtp_layers.0, opt-in)\n"
        "  --bench-pp <n>            Benchmark prefill (n tokens) and decode (--max-tokens)\n",
        prog);
}

int run_probe_cmd(const std::string & model_dir, int max_ctx, bool enable_mtp) {
    run_dual_gpu_probe();

    int count = 0;
    HIP_CHECK(hipGetDeviceCount(&count));
    if (count >= 2) {
        GpuInfo g0 = query_gpu_info(0);
        GpuInfo g1 = query_gpu_info(1);
        SplitPlan plan = make_split_plan(max_ctx, enable_mtp);
        print_memory_budget(plan, g0.free_vram, g1.free_vram, g1.gtt_total);
    }

    std::printf("\n=== Safetensors Inspection (%s) ===\n", model_dir.c_str());
    SafetensorsModel st;
    std::string err;
    if (!st.open(model_dir, err)) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 1;
    }
    std::printf("  Opened %zu shards, %zu tensors total.\n", st.shard_count(), st.tensor_count());
    if (!st.validate_nemochonk_tensors(err)) {
        std::fprintf(stderr, "ERROR: Tensor validation failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("  All NemoChonk-Nano-95B-A7B-Preview text + MTP tensor shapes/dtypes verified OK.\n");
    st.close();
    return 0;
}

int run_self_test_cmd(const std::string & model_dir, const std::string & golden_dir) {
    std::printf("=== Phase 1 Self-Test ===\n");

    std::printf("[1/4] Testing Tekken v15 tokenizer...\n");
    TekkenTokenizer tok;
    std::string err;
    if (!tok.load(model_dir + "/tekken.json", err)) {
        std::fprintf(stderr, "FAIL: tokenizer load: %s\n", err.c_str());
        return 1;
    }
    std::ifstream gfs(golden_dir + "/tokenizer_golden.json");
    if (!gfs) {
        std::fprintf(stderr, "FAIL: cannot open %s/tokenizer_golden.json\n", golden_dir.c_str());
        return 1;
    }
    std::ostringstream goss;
    goss << gfs.rdbuf();
    Json gjson;
    if (!Json::parse(goss.str(), gjson)) {
        std::fprintf(stderr, "FAIL: bad tokenizer_golden.json\n");
        return 1;
    }
    int passed = 0, total = 0;
    for (const auto & item : gjson.find("piece_tests")->as_array()) {
        ++total;
        std::string text = item.find("text")->as_string();
        std::vector<int32_t> exp;
        for (const auto & v : item.find("ids")->as_array()) exp.push_back(static_cast<int32_t>(v.as_int()));
        auto got = tok.encode_piece(text);
        std::string dec = tok.decode(got, false);
        if (got != exp || dec != text) {
            std::fprintf(stderr, "FAIL: piece '%s' mismatch\n", text.c_str());
            return 1;
        }
        ++passed;
    }
    std::printf("  PASS: Tekken v15 %d/%d golden pieces matched 100%%.\n", passed, total);
    if (!run_chat_codec_self_test(tok)) return 1;

    std::printf("[2/4] Testing MXFP4 (e2m1 + ue8m0) CPU vs GPU dequant...\n");
    SafetensorsModel st;
    if (!st.open(model_dir, err)) {
        std::fprintf(stderr, "FAIL: safetensors open: %s\n", err.c_str());
        return 1;
    }
    const auto * e_w = st.find("layers.5.experts.0.w1.weight");
    const auto * e_s = st.find("layers.5.experts.0.w1.weight_scale");
    const int mxfp4_N = static_cast<int>(e_w->shape[0]);
    const int mxfp4_K = static_cast<int>(e_w->shape[1]) * 2;
    const auto * w_ptr = static_cast<const uint8_t *>(st.data_ptr(*e_w));
    const auto * s_ptr = static_cast<const uint8_t *>(st.data_ptr(*e_s));
    std::vector<float> ref_mxfp4(static_cast<size_t>(mxfp4_N) * mxfp4_K);
    dequant_mxfp4_cpu(w_ptr, s_ptr, ref_mxfp4.data(), mxfp4_N, mxfp4_K);

    int gpu_count = 0;
    HIP_CHECK(hipGetDeviceCount(&gpu_count));
    for (int d = 0; d < gpu_count; ++d) {
        float max_err = 0.0f;
        if (!test_gpu_mxfp4_dequant(d, w_ptr, s_ptr, ref_mxfp4.data(), mxfp4_N, mxfp4_K, max_err)) {
            std::fprintf(stderr, "FAIL: GPU %d MXFP4 max_err=%g\n", d, max_err);
            return 1;
        }
        std::printf("  PASS: GPU %d MXFP4 [%d x %d] exact match (max_err=%g).\n", d, mxfp4_N, mxfp4_K, max_err);
    }

    std::printf("[3/4] Testing FP8 (e4m3fn + ue8m0) load-time pack & CPU vs GPU dequant...\n");
    const auto * fw = st.find("layers.1.ffn.ffn.w1.weight");
    const auto * fs = st.find("layers.1.ffn.ffn.w1.qscale_weight");
    const int fp8_N = 1024, fp8_K = static_cast<int>(fw->shape[1]);
    std::vector<uint8_t> packed_q(static_cast<size_t>(fp8_N) * fp8_K);
    std::vector<uint8_t> packed_e(static_cast<size_t>(fp8_N) * (fp8_K / 32));
    std::vector<float>   ref_fp8(static_cast<size_t>(fp8_N) * fp8_K);
    pack_bf16_qscale_to_fp8(
        static_cast<const uint16_t *>(st.data_ptr(*fw)),
        static_cast<const float *>(st.data_ptr(*fs)),
        packed_q.data(), packed_e.data(), fp8_N, fp8_K);
    dequant_fp8_e8m0_cpu(packed_q.data(), packed_e.data(), ref_fp8.data(), fp8_N, fp8_K);
    for (int d = 0; d < gpu_count; ++d) {
        float max_err = 0.0f;
        if (!test_gpu_fp8_dequant(d, packed_q.data(), packed_e.data(), ref_fp8.data(), fp8_N, fp8_K, max_err)) {
            std::fprintf(stderr, "FAIL: GPU %d FP8 max_err=%g\n", d, max_err);
            return 1;
        }
        std::printf("  PASS: GPU %d FP8 [%d x %d] exact match (max_err=%g).\n", d, fp8_N, fp8_K, max_err);
    }
    st.close();

    std::printf("[4/4] Testing 2-tier Host Arena allocation...\n");
    HostArena a1, a2;
    if (!a1.alloc_gtt_mapped(256ull * 1024 * 1024) || !a2.alloc_anon_ram(256ull * 1024 * 1024)) {
        std::fprintf(stderr, "FAIL: HostArena allocation failed\n");
        return 1;
    }
    a1.free();
    a2.free();
    std::printf("  PASS: Arena 1 (GTT Mapped) & Arena 2 (Anon RAM) OK.\n");
    std::printf("=== All Phase 1 Self-Tests PASSED ===\n");
    return 0;
}

int run_bench_micro_cmd() {
    std::printf("=== Phase 3 Microbenchmark ===\n");
    constexpr int H_lat = ModelConfig::MOE_LATENT_DIM;
    constexpr int I_exp = ModelConfig::MOE_EXPERT_HIDDEN;
    constexpr int K_top = ModelConfig::MOE_TOPK;

    // 1. CPU AVX2 MoE: 16 layers worth (16 x 10 experts = 510 MiB)
    {
        constexpr int E = 64; // 64 experts = 204 MiB (> L3 cache 32 MiB)
        const size_t w1_sz = static_cast<size_t>(E) * I_exp * (H_lat / 2);
        const size_t s1_sz = static_cast<size_t>(E) * I_exp * (H_lat / 32);
        const size_t w2_sz = static_cast<size_t>(E) * H_lat * (I_exp / 2);
        const size_t s2_sz = static_cast<size_t>(E) * H_lat * (I_exp / 32);
        HostArena a;
        a.alloc_anon_ram(w1_sz + s1_sz + w2_sz + s2_sz);
        uint8_t * p = static_cast<uint8_t *>(a.ptr);
        CpuMoeLayerView view{p, p + w1_sz, p + w1_sz + s1_sz, p + w1_sz + s1_sz + w2_sz};
        std::memset(p, 0x33, w1_sz + s1_sz + w2_sz + s2_sz);
        std::vector<uint16_t> lat_in(H_lat, 0x3C00), lat_out(H_lat, 0);
        int32_t ids[K_top] = {0, 5, 11, 17, 23, 29, 35, 41, 47, 53};
        float   wts[K_top] = {0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f};

        for (int nt : {6, 12}) {
            CpuMoePool pool(nt);
            pool.run_sync(view, lat_in.data(), ids, wts, lat_out.data(), 1, K_top, H_lat, I_exp);
            auto t0 = std::chrono::steady_clock::now();
            constexpr int N_LAYERS = 16;
            for (int l = 0; l < N_LAYERS; ++l) {
                for (int k = 0; k < K_top; ++k) ids[k] = (ids[k] + 7) % E;
                pool.run_sync(view, lat_in.data(), ids, wts, lat_out.data(), 1, K_top, H_lat, I_exp);
            }
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            double bw = (510.0 / 1024.0) / (ms * 1e-3);
            std::printf("  [CPU AVX2 MoE] %2d threads | 16 layers (510 MiB): %6.2f ms (eff %.1f GiB/s)\n", nt, ms, bw);
        }
        a.free();
    }

    // 2. GPU 0 & GPU 1 GEMV (BF16 & FP8) + MXFP4 MoE (1792 : 2304)
    {
        hipStream_t s[2];
        for (int d = 0; d < 2; ++d) { HIP_CHECK(hipSetDevice(d)); HIP_CHECK(hipStreamCreate(&s[d])); }

        for (int d = 0; d < 2; ++d) {
            HIP_CHECK(hipSetDevice(d));
            uint16_t *dx, *dw, *dy;
            HIP_CHECK(hipMalloc(&dx, 256ull * 3072 * 2));
            HIP_CHECK(hipMalloc(&dw, 4096ull * 3072 * 2));
            HIP_CHECK(hipMalloc(&dy, 256ull * 4096 * 2));
            launch_gemm_bf16(dx, dw, dy, 1, 4096, 3072, s[d]);
            HIP_CHECK(hipStreamSynchronize(s[d]));
            auto t0 = std::chrono::steady_clock::now();
            constexpr int REPS = 50;
            for (int i = 0; i < REPS; ++i) launch_gemm_bf16(dx, dw, dy, 1, 4096, 3072, s[d]);
            HIP_CHECK(hipStreamSynchronize(s[d]));
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            double bytes = static_cast<double>(REPS) * 4096.0 * 3072.0 * 2.0;
            std::printf("  [BF16 GEMV GPU%d] 4096x3072 x%d: %5.2f ms (%.1f GB/s)\n", d, REPS, ms, bytes / (ms * 1e6));

            launch_gemm_bf16(dx, dw, dy, 256, 4096, 3072, s[d]);
            HIP_CHECK(hipStreamSynchronize(s[d]));
            auto tg0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 10; ++i) launch_gemm_bf16(dx, dw, dy, 256, 4096, 3072, s[d]);
            HIP_CHECK(hipStreamSynchronize(s[d]));
            double gms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
            double tflops = (10.0 * 2.0 * 256.0 * 4096.0 * 3072.0) / (gms * 1e9);
            std::printf("  [BF16 GEMM GPU%d] 256x4096x3072 x10: %5.2f ms (%.2f TFLOPS)\n", d, gms, tflops);
            HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dw)); HIP_CHECK(hipFree(dy));
        }

        for (int d = 0; d < 2; ++d) {
            HIP_CHECK(hipSetDevice(d));
            uint16_t *dx, *dy; uint8_t *dq, *de;
            HIP_CHECK(hipMalloc(&dx, 3072 * 2));
            HIP_CHECK(hipMalloc(&dq, 4096ull * 3072));
            HIP_CHECK(hipMalloc(&de, 4096ull * 96));
            HIP_CHECK(hipMalloc(&dy, 4096 * 2));
            launch_gemm_fp8(dx, dq, de, dy, 1, 4096, 3072, s[d]);
            HIP_CHECK(hipStreamSynchronize(s[d]));
            auto t0 = std::chrono::steady_clock::now();
            constexpr int REPS = 50;
            for (int i = 0; i < REPS; ++i) launch_gemm_fp8(dx, dq, de, dy, 1, 4096, 3072, s[d]);
            HIP_CHECK(hipStreamSynchronize(s[d]));
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            double bytes = static_cast<double>(REPS) * (4096.0 * 3072.0 + 4096.0 * 96.0);
            std::printf("  [FP8  GEMV GPU%d] 4096x3072 x%d: %5.2f ms (%.1f GB/s)\n", d, REPS, ms, bytes / (ms * 1e6));
            HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(de)); HIP_CHECK(hipFree(dy));
        }

        const int I_sh[2] = {1792, 2304};
        for (int d = 0; d < 2; ++d) {
            HIP_CHECK(hipSetDevice(d));
            const int I = I_sh[d];
            constexpr int E = 32;
            uint8_t *w1, *s1, *w2, *s2; uint16_t *li, *lo, *sh; int32_t *ids; float *wts;
            HIP_CHECK(hipMalloc(&w1, static_cast<size_t>(E) * I * (H_lat / 2)));
            HIP_CHECK(hipMalloc(&s1, static_cast<size_t>(E) * I * (H_lat / 32)));
            HIP_CHECK(hipMalloc(&w2, static_cast<size_t>(E) * H_lat * (I / 2)));
            HIP_CHECK(hipMalloc(&s2, static_cast<size_t>(E) * H_lat * (I / 32)));
            HIP_CHECK(hipMalloc(&li, H_lat * 2));
            HIP_CHECK(hipMalloc(&lo, H_lat * 2));
            HIP_CHECK(hipMalloc(&sh, K_top * I * 2));
            HIP_CHECK(hipMalloc(&ids, K_top * 4));
            HIP_CHECK(hipMalloc(&wts, K_top * 4));
            int32_t h_ids[K_top] = {0, 3, 6, 9, 12, 15, 18, 21, 24, 27};
            HIP_CHECK(hipMemcpy(ids, h_ids, sizeof(h_ids), hipMemcpyHostToDevice));
            launch_mxfp4_moe_gpu(li, ids, wts, w1, s1, w2, s2, sh, lo, 1, K_top, H_lat, I, s[d]);
            HIP_CHECK(hipStreamSynchronize(s[d]));
            auto t0 = std::chrono::steady_clock::now();
            for (int l = 0; l < 12; ++l) {
                launch_mxfp4_moe_gpu(li, ids, wts, w1, s1, w2, s2, sh, lo, 1, K_top, H_lat, I, s[d]);
            }
            HIP_CHECK(hipStreamSynchronize(s[d]));
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            double bytes = 12.0 * K_top * (I * (H_lat / 2.0 + H_lat / 32.0) + H_lat * (I / 2.0 + I / 32.0));
            std::printf("  [VRAM MoE  GPU%d] 12 layers (I=%d): %5.2f ms (%.1f GB/s)\n", d, I, ms, bytes / (ms * 1e6));
            HIP_CHECK(hipFree(w1)); HIP_CHECK(hipFree(s1)); HIP_CHECK(hipFree(w2)); HIP_CHECK(hipFree(s2));
            HIP_CHECK(hipFree(li)); HIP_CHECK(hipFree(lo)); HIP_CHECK(hipFree(sh));
            HIP_CHECK(hipFree(ids)); HIP_CHECK(hipFree(wts));
        }

        // GPU 1 H2 Mapped Host DMA MoE (12 Arena 1 layers: 4 experts hybrid vs 10 experts full)
        {
            HIP_CHECK(hipSetDevice(1));
            constexpr int E = 32;
            const size_t w1_sz = static_cast<size_t>(E) * I_exp * (H_lat / 2);
            const size_t s1_sz = static_cast<size_t>(E) * I_exp * (H_lat / 32);
            const size_t w2_sz = static_cast<size_t>(E) * H_lat * (I_exp / 2);
            const size_t s2_sz = static_cast<size_t>(E) * H_lat * (I_exp / 32);
            HostArena a1;
            a1.alloc_gtt_mapped(w1_sz + s1_sz + w2_sz + s2_sz);
            uint8_t * hp = static_cast<uint8_t *>(a1.ptr);
            std::memset(hp, 0x33, w1_sz + s1_sz + w2_sz + s2_sz);
            void * dp = nullptr;
            HIP_CHECK(hipHostGetDevicePointer(&dp, hp, 0));
            uint8_t * dw1 = static_cast<uint8_t *>(dp);
            uint8_t * ds1 = dw1 + w1_sz;
            uint8_t * dw2 = ds1 + s1_sz;
            uint8_t * ds2 = dw2 + w2_sz;

            uint16_t *li, *lo, *sh; int32_t *ids; float *wts;
            HIP_CHECK(hipMalloc(&li, H_lat * 2));
            HIP_CHECK(hipMalloc(&lo, H_lat * 2));
            HIP_CHECK(hipMalloc(&sh, K_top * I_exp * 2));
            HIP_CHECK(hipMalloc(&ids, K_top * 4));
            HIP_CHECK(hipMalloc(&wts, K_top * 4));
            int32_t h_ids[K_top] = {0, 3, 6, 9, 12, 15, 18, 21, 24, 27};
            HIP_CHECK(hipMemcpy(ids, h_ids, sizeof(h_ids), hipMemcpyHostToDevice));

            for (int k_cnt : {4, 10}) {
                launch_mxfp4_moe_gpu(li, ids, wts, dw1, ds1, dw2, ds2, sh, lo, 1, K_top, H_lat, I_exp, s[1], 0, k_cnt);
                HIP_CHECK(hipStreamSynchronize(s[1]));
                auto t0 = std::chrono::steady_clock::now();
                for (int l = 0; l < 12; ++l) {
                    launch_mxfp4_moe_gpu(li, ids, wts, dw1, ds1, dw2, ds2, sh, lo, 1, K_top, H_lat, I_exp, s[1], 0, k_cnt);
                }
                HIP_CHECK(hipStreamSynchronize(s[1]));
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                double bytes = 12.0 * k_cnt * (I_exp * (H_lat / 2.0 + H_lat / 32.0) + H_lat * (I_exp / 2.0 + I_exp / 32.0));
                std::printf("  [H2 DMA    GPU1] 12 layers x %2d exp (%.0f MiB): %5.2f ms (%.1f GB/s)\n",
                            k_cnt, bytes / (1024.0 * 1024.0), ms, bytes / (ms * 1e6));
            }
            HIP_CHECK(hipFree(li)); HIP_CHECK(hipFree(lo)); HIP_CHECK(hipFree(sh));
            HIP_CHECK(hipFree(ids)); HIP_CHECK(hipFree(wts));
            a1.free();
        }

        // Coherent AllReduce: 84 calls x 3072 BF16
        {
            uint16_t *loc[2], *out[2], *ar[2][4]; uint32_t *fl[2];
            HIP_CHECK(hipSetDevice(0));
            for (int d = 0; d < 2; ++d) {
                for (int k = 0; k < 4; ++k) HIP_CHECK(hipHostMalloc(&ar[d][k], 3072 * 2, hipHostMallocMapped | hipHostMallocCoherent));
                HIP_CHECK(hipHostMalloc(&fl[d], 4, hipHostMallocMapped | hipHostMallocCoherent));
                *fl[d] = 0;
                HIP_CHECK(hipSetDevice(d));
                HIP_CHECK(hipMalloc(&loc[d], 3072 * 2));
                HIP_CHECK(hipMalloc(&out[d], 3072 * 2));
            }
            uint32_t seq = 0;
            for (int i = 0; i < 4; ++i) {
                ++seq; int sl = seq & 3;
                for (int d = 0; d < 2; ++d) {
                    HIP_CHECK(hipSetDevice(d));
                    launch_ar_bf16(loc[d], ar[d][sl], ar[1 - d][sl], fl[d], fl[1 - d], seq, d, out[d], 3072, s[d]);
                }
            }
            for (int d = 0; d < 2; ++d) { HIP_CHECK(hipSetDevice(d)); HIP_CHECK(hipStreamSynchronize(s[d])); }
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 84; ++i) {
                ++seq; int sl = seq & 3;
                for (int d = 0; d < 2; ++d) {
                    HIP_CHECK(hipSetDevice(d));
                    launch_ar_bf16(loc[d], ar[d][sl], ar[1 - d][sl], fl[d], fl[1 - d], seq, d, out[d], 3072, s[d]);
                }
            }
            for (int d = 0; d < 2; ++d) { HIP_CHECK(hipSetDevice(d)); HIP_CHECK(hipStreamSynchronize(s[d])); }
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("  [Coherent AR]    84 calls x 6 KiB: %5.2f ms (%.1f us/call)\n", ms, (ms * 1000.0) / 84.0);
            for (int d = 0; d < 2; ++d) {
                HIP_CHECK(hipSetDevice(d)); HIP_CHECK(hipFree(loc[d])); HIP_CHECK(hipFree(out[d]));
                for (int k = 0; k < 4; ++k) (void)hipHostFree(ar[d][k]);
                (void)hipHostFree(fl[d]);
            }
        }

        for (int d = 0; d < 2; ++d) { HIP_CHECK(hipSetDevice(d)); HIP_CHECK(hipStreamDestroy(s[d])); }
    }
    return 0;
}

int run_verify_golden_cmd(const std::string & model_dir, const std::string & golden_dir, int cpu_threads) {
    ModelWeights weights;
    std::string err;
    if (!weights.load_golden_subset(model_dir, err)) {
        std::fprintf(stderr, "FAIL: %s\n", err.c_str());
        return 1;
    }
    Engine eng;
    if (!eng.init(&weights, 4096, 16, cpu_threads, err)) {
        std::fprintf(stderr, "FAIL: %s\n", err.c_str());
        return 1;
    }
    return eng.verify_golden(golden_dir) ? 0 : 1;
}

int run_serve_cmd(const std::string & model_dir,
                  int max_ctx,
                  int cpu_threads,
                  bool enable_mtp,
                  const ServerConfig & scfg) {
    TekkenTokenizer tok;
    std::string err;
    if (!tok.load(model_dir + "/tekken.json", err)) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 1;
    }
    SplitPlan plan = make_split_plan(max_ctx, enable_mtp);
    ModelWeights weights;
    if (!weights.load_full(model_dir, plan, err)) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 1;
    }
    Engine eng;
    if (!eng.init(&weights, max_ctx, 256, cpu_threads, err)) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 1;
    }
    return run_http_server(eng, tok, scfg);
}

int run_chat_cmd(const std::string & model_dir,
                 const std::string & prompt,
                 int max_ctx,
                 int max_tokens,
                 int cpu_threads,
                 const SamplingParams & sp,
                 const std::string & reasoning_effort,
                 bool determinism_test,
                 bool routing_stats,
                 bool enable_mtp) {
    TekkenTokenizer tok;
    std::string err;
    if (!tok.load(model_dir + "/tekken.json", err)) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 1;
    }

    SplitPlan plan = make_split_plan(max_ctx, enable_mtp);
    ModelWeights weights;
    if (!weights.load_full(model_dir, plan, err)) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 1;
    }

    Engine eng;
    const int max_batch = 256;
    if (!eng.init(&weights, max_ctx, max_batch, cpu_threads, err)) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 1;
    }
    eng.enable_routing_stats(routing_stats);

    ChatMessage u;
    u.role    = "user";
    u.content = prompt;
    ChatFormatOptions opts;
    opts.reasoning_effort = reasoning_effort;
    auto prompt_ids = tok.format_chat({u}, opts);

    auto run_once = [&](bool print_stream) -> std::vector<int32_t> {
        eng.reset_state();
        const bool is_greedy = (sp.temperature <= 0.0f);
        std::vector<float> logits(is_greedy ? 0 : ModelConfig::VOCAB_SIZE);
        uint64_t rng = sp.seed;
        int32_t next_id = 0;

        auto t_pp0 = std::chrono::steady_clock::now();
        int n_prompt = static_cast<int>(prompt_ids.size());
        for (int off = 0; off < n_prompt; off += max_batch) {
            int chunk = std::min(max_batch, n_prompt - off);
            if (!eng.forward_tokens(prompt_ids.data() + off, chunk,
                                    is_greedy ? nullptr : logits.data(),
                                    is_greedy ? &next_id : nullptr)) {
                std::fprintf(stderr, "ERROR: prefill failed\n");
                return {};
            }
        }
        auto t_pp1 = std::chrono::steady_clock::now();
        double pp_s = std::chrono::duration<double>(t_pp1 - t_pp0).count();

        std::vector<int32_t> gen_ids;
        int total_drafted = 0, total_accepted = 0, mtp_steps = 0;
        auto t_tg0 = std::chrono::steady_clock::now();
        if (enable_mtp && is_greedy && eng.has_mtp()) {
            // First token comes from prefill
            gen_ids.push_back(next_id);
            if (print_stream && next_id != TekkenTokenizer::ID_EOS) {
                std::string piece = tok.decode_token(next_id, true);
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
            }
            int32_t cur_tok = next_id;
            while (static_cast<int>(gen_ids.size()) < max_tokens && cur_tok != TekkenTokenizer::ID_EOS) {
                int rem = max_tokens - static_cast<int>(gen_ids.size());
                int32_t out_buf[4];
                int d_cnt = 0, a_cnt = 0;
                int n_emit = eng.mtp_step_greedy(cur_tok, out_buf, rem, d_cnt, a_cnt);
                if (n_emit <= 0) break;
                total_drafted += d_cnt;
                total_accepted += a_cnt;
                ++mtp_steps;
                for (int i = 0; i < n_emit; ++i) {
                    gen_ids.push_back(out_buf[i]);
                    if (out_buf[i] == TekkenTokenizer::ID_EOS) { cur_tok = TekkenTokenizer::ID_EOS; break; }
                    if (print_stream) {
                        std::string piece = tok.decode_token(out_buf[i], true);
                        std::fwrite(piece.data(), 1, piece.size(), stdout);
                        std::fflush(stdout);
                    }
                }
            }
        } else {
            for (int step = 0; step < max_tokens; ++step) {
                if (!is_greedy) {
                    next_id = Engine::sample_token(logits.data(), ModelConfig::VOCAB_SIZE, sp, rng);
                }
                gen_ids.push_back(next_id);
                if (next_id == TekkenTokenizer::ID_EOS) break;
                if (print_stream) {
                    std::string piece = tok.decode_token(next_id, true);
                    std::fwrite(piece.data(), 1, piece.size(), stdout);
                    std::fflush(stdout);
                }
                if (step + 1 < max_tokens) {
                    if (!eng.forward_tokens(&next_id, 1,
                                            is_greedy ? nullptr : logits.data(),
                                            is_greedy ? &next_id : nullptr)) break;
                }
            }
        }
        auto t_tg1 = std::chrono::steady_clock::now();
        double tg_s = std::chrono::duration<double>(t_tg1 - t_tg0).count();
        if (print_stream) {
            std::printf("\n\n[stats] prompt=%d tok (%.2f s, %.1f tok/s) | gen=%zu tok (%.2f s, %.2f tok/s)\n",
                        n_prompt, pp_s, n_prompt / std::max(pp_s, 1e-6),
                        gen_ids.size(), tg_s,
                        gen_ids.size() > 1 ? (gen_ids.size() - 1) / std::max(tg_s, 1e-6) : 0.0);
            if (mtp_steps > 0) {
                std::printf("[mtp] steps=%d | drafted=%d | accepted=%d (%.1f%%) | avg=%.2f tok/step\n",
                            mtp_steps, total_drafted, total_accepted,
                            total_drafted > 0 ? (100.0 * total_accepted / total_drafted) : 0.0,
                            static_cast<double>(gen_ids.size() - 1) / mtp_steps);
            }
        }
        return gen_ids;
    };

    std::printf("=== Generation (prompt=%zu tokens, temp=%.3f, min_p=%.4f, effort=%s) ===\n",
                prompt_ids.size(), sp.temperature, sp.min_p, reasoning_effort.c_str());
    auto run1 = run_once(true);

    if (routing_stats) {
        const auto & rs = eng.routing_stats();
        std::printf("[routing] 4-token windows=%llu | avg unique experts / 4-tok = %.2f / 40 (%.2fx single-tok)\n",
                    static_cast<unsigned long long>(rs.windows_4tok),
                    rs.avg_unique_per_4tok(),
                    rs.avg_unique_per_4tok() / 10.0);
    }

    if (determinism_test) {
        std::printf("\n=== Determinism Re-run ===\n");
        eng.enable_routing_stats(false);
        auto run2 = run_once(false);
        size_t n = std::min(run1.size(), run2.size());
        size_t mismatches = (run1.size() != run2.size()) ? std::abs(static_cast<long>(run1.size() - run2.size())) : 0;
        for (size_t i = 0; i < n; ++i) {
            if (run1[i] != run2[i]) ++mismatches;
        }
        std::printf("  Determinism check: %zu/%zu mismatches (%s)\n",
                    mismatches, run1.size(), mismatches == 0 ? "PASS" : "FAIL");
        if (mismatches != 0) return 1;
    }

    return 0;
}

int run_bench_pp_cmd(const std::string & model_dir, int pp_tokens, int tg_tokens, int max_ctx, int cpu_threads) {
    std::string err;
    SplitPlan plan = make_split_plan(max_ctx);
    ModelWeights weights;
    if (!weights.load_full(model_dir, plan, err)) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 1;
    }
    Engine eng;
    const int max_batch = 256;
    if (!eng.init(&weights, max_ctx, max_batch, cpu_threads, err)) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 1;
    }

    std::vector<int32_t> prompt_ids(pp_tokens);
    for (int i = 0; i < pp_tokens; ++i) prompt_ids[i] = 1000 + (i % 8192);

    // Warmup 1 token (captures HIP Graph)
    int32_t warm_tok = 1, warm_out = 0;
    eng.forward_tokens(&warm_tok, 1, nullptr, &warm_out);
    eng.reset_state();

    auto t_pp0 = std::chrono::steady_clock::now();
    int32_t next_id = 0;
    for (int off = 0; off < pp_tokens; off += max_batch) {
        int chunk = std::min(max_batch, pp_tokens - off);
        if (!eng.forward_tokens(prompt_ids.data() + off, chunk, nullptr, &next_id)) {
            std::fprintf(stderr, "ERROR: prefill failed\n");
            return 1;
        }
    }
    double pp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pp0).count();

    auto t_tg0 = std::chrono::steady_clock::now();
    int32_t cur = next_id;
    for (int step = 0; step < tg_tokens; ++step) {
        if (!eng.forward_tokens(&cur, 1, nullptr, &cur)) {
            std::fprintf(stderr, "ERROR: decode failed\n");
            return 1;
        }
    }
    double tg_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_tg0).count();

    std::printf("\n=== Phase 5 Benchmark (pp=%d, tg=%d, ctx=%d, threads=%d) ===\n",
                pp_tokens, tg_tokens, max_ctx, cpu_threads);
    std::printf("  pp %4d : %6.2f s (%7.1f tok/s)\n", pp_tokens, pp_s, pp_tokens / std::max(pp_s, 1e-9));
    std::printf("  tg %4d : %6.2f s (%7.2f tok/s, %.2f ms/tok)\n",
                tg_tokens, tg_s, tg_tokens / std::max(tg_s, 1e-9), (tg_s * 1000.0) / std::max(tg_tokens, 1));
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_dir  = "./NemoChonk-Nano-95B-A7B-Preview";
    if (const char * e = std::getenv("MODEL_DIR")) model_dir = e;
    else if (const char * e = std::getenv("NEMOCHONK_MODEL_DIR")) model_dir = e;
    std::string golden_dir = "bench/golden";
    std::string prompt     = "Write a short Python function to compute the nth Fibonacci number, and explain its time complexity in one sentence.";
    std::string effort     = "low";
    int  max_ctx           = 32768;
    int  max_tokens        = 128;
    int  cpu_threads       = 6;
    int  bench_pp_tokens   = 0;
    bool ctx_set           = false;
    bool do_probe          = false;
    bool do_selftest       = false;
    bool do_golden         = false;
    bool do_micro          = false;
    bool do_chat           = false;
    bool do_serve          = false;
    bool do_det            = false;
    bool do_routing        = false;
    bool enable_mtp        = false;
    ServerConfig scfg;
    apply_server_config_env(scfg);
    SamplingParams sp;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (arg == "--golden" && i + 1 < argc) {
            golden_dir = argv[++i];
        } else if (arg == "--ctx" && i + 1 < argc) {
            max_ctx = std::atoi(argv[++i]);
            ctx_set = true;
        } else if (arg == "--threads" && i + 1 < argc) {
            cpu_threads = std::atoi(argv[++i]);
        } else if (arg == "--prompt" && i + 1 < argc) {
            prompt = argv[++i];
        } else if (arg == "--max-tokens" && i + 1 < argc) {
            max_tokens = std::atoi(argv[++i]);
            if (max_tokens > 0) scfg.default_max_tokens = max_tokens;
        } else if (arg == "--temp" && i + 1 < argc) {
            sp.temperature = std::strtof(argv[++i], nullptr);
            scfg.default_temperature = sp.temperature;
        } else if (arg == "--top-p" && i + 1 < argc) {
            sp.top_p = std::strtof(argv[++i], nullptr);
            scfg.default_top_p = sp.top_p;
        } else if (arg == "--min-p" && i + 1 < argc) {
            sp.min_p = std::strtof(argv[++i], nullptr);
            scfg.default_min_p = sp.min_p;
        } else if (arg == "--reasoning-effort" && i + 1 < argc) {
            effort = argv[++i];
            scfg.default_reasoning_effort = effort;
        } else if (arg == "--probe") {
            do_probe = true;
        } else if (arg == "--self-test") {
            do_selftest = true;
        } else if (arg == "--verify-golden") {
            do_golden = true;
        } else if (arg == "--bench-micro") {
            do_micro = true;
        } else if (arg == "--bench-pp" && i + 1 < argc) {
            bench_pp_tokens = std::atoi(argv[++i]);
        } else if (arg == "--chat") {
            do_chat = true;
        } else if (arg == "--serve") {
            do_serve = true;
        } else if (arg == "--host" && i + 1 < argc) {
            scfg.host = argv[++i];
        } else if (arg == "--port" && i + 1 < argc) {
            scfg.port = std::atoi(argv[++i]);
        } else if (arg == "--api-key-file" && i + 1 < argc) {
            std::ifstream kfs(argv[++i]);
            if (kfs) {
                std::getline(kfs, scfg.api_key);
                while (!scfg.api_key.empty() && (scfg.api_key.back() == '\r' || scfg.api_key.back() == '\n' || scfg.api_key.back() == ' ')) {
                    scfg.api_key.pop_back();
                }
            }
        } else if (arg == "--determinism-test") {
            do_det = true;
        } else if (arg == "--routing-stats") {
            do_routing = true;
        } else if (arg == "--mtp") {
            enable_mtp = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!do_probe && !do_selftest && !do_golden && !do_micro && !do_chat && !do_serve && bench_pp_tokens <= 0) {
        print_usage(argv[0]);
        return 0;
    }
    if (do_micro) {
        int rc = run_bench_micro_cmd();
        if (rc != 0) return rc;
    }

    if (do_probe) {
        int rc = run_probe_cmd(model_dir, ctx_set ? max_ctx : 131072, enable_mtp);
        if (rc != 0) return rc;
    }
    if (do_selftest) {
        int rc = run_self_test_cmd(model_dir, golden_dir);
        if (rc != 0) return rc;
    }
    if (do_golden) {
        int rc = run_verify_golden_cmd(model_dir, golden_dir, cpu_threads);
        if (rc != 0) return rc;
    }
    if (bench_pp_tokens > 0) {
        int rc = run_bench_pp_cmd(model_dir, bench_pp_tokens, max_tokens, max_ctx, cpu_threads);
        if (rc != 0) return rc;
    }
    if (do_chat) {
        int rc = run_chat_cmd(model_dir, prompt, max_ctx, max_tokens, cpu_threads, sp, effort, do_det, do_routing, enable_mtp);
        if (rc != 0) return rc;
    }
    if (do_serve) {
        int rc = run_serve_cmd(model_dir, ctx_set ? max_ctx : 131072, cpu_threads, enable_mtp, scfg);
        if (rc != 0) return rc;
    }
    return 0;
}
