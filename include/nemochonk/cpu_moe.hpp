#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace nemochonk {

struct CpuMoeLayerView {
    const uint8_t * w1_all = nullptr; // [512, 4096, 384]
    const uint8_t * s1_all = nullptr; // [512, 4096, 24]
    const uint8_t * w2_all = nullptr; // [512, 768, 2048]
    const uint8_t * s2_all = nullptr; // [512, 768, 128]
};

class CpuMoePool {
public:
    explicit CpuMoePool(int num_threads = 6);
    ~CpuMoePool();

    CpuMoePool(const CpuMoePool &)            = delete;
    CpuMoePool & operator=(const CpuMoePool &) = delete;

    // Synchronous execution of top-K MXFP4 Latent MoE on CPU (AVX2 vpmaddubsw + lock-free spin barrier).
    // Supports processing a slice of experts [k_start, k_end) for Hybrid H1+H2 split!
    void run_sync(const CpuMoeLayerView & layer,
                  const uint16_t * latent_bf16,
                  const int32_t * topk_ids,
                  const float * topk_w,
                  uint16_t * out_bf16,
                  int T, int K_top = 10, int H_lat = 768, int I_exp = 4096,
                  int k_start = 0, int k_end = -1);

    // Asynchronous dispatch for Shortcut MoE overlap with GPU Attention + Shared Expert
    void submit_async(const CpuMoeLayerView & layer,
                      const uint16_t * latent_bf16,
                      const int32_t * topk_ids,
                      const float * topk_w,
                      uint16_t * out_bf16,
                      int T, int K_top = 10, int H_lat = 768, int I_exp = 4096,
                      int k_start = 0, int k_end = -1);

    void wait();

    int num_threads() const { return num_threads_; }

private:
    struct Job {
        CpuMoeLayerView  layer;
        const uint16_t * latent_bf16 = nullptr;
        const int32_t *  topk_ids    = nullptr;
        const float *    topk_w      = nullptr;
        uint16_t *       out_bf16    = nullptr;
        int              T           = 0;
        int              K_top       = 10;
        int              k_start     = 0;
        int              k_end       = 10;
        int              H_lat       = 768;
        int              I_exp       = 4096;
        int              stage       = 0; // 0 = w1+act+quant_h, 1 = w2+sum
    };

    void worker_loop(int tid);
    void execute_stage(int tid, const Job & job);

    int                      num_threads_ = 6;
    std::vector<std::thread> workers_;
    // Quantized q8_0 activations for AVX2 vpmaddubsw (1 scale per 32 elements)
    std::vector<int8_t>      x_q8_;           // [T, H_lat]
    std::vector<float>       x_sc_;           // [T, H_lat/32]
    std::vector<int8_t>      h_q8_;           // [T, K_top, I_exp]
    std::vector<float>       h_sc_;           // [T, K_top, I_exp/32]
    // Expert-grouped CSR + partial outputs for prefill (T >= 2)
    std::vector<int32_t>     exp_off_;        // [513]
    std::vector<int32_t>     exp_tks_;        // [T * k_cnt]
    std::vector<int32_t>     active_experts_; // list of non-empty expert IDs
    std::vector<float>       grp_y_;          // [T * K_top, H_lat]

    // Coordinator thread for async submit
    std::thread              async_thread_;
    std::mutex               async_mtx_;
    std::condition_variable  async_cv_;
    bool                     async_stop_    = false;
    bool                     async_has_job_ = false;
    std::atomic<bool>        async_done_{true};
    Job                      pending_job_;

    // Lock-free atomic spin barrier for worker threads, parking on CV after ~1 ms idle
    std::atomic<bool>        stop_{false};
    std::atomic<uint64_t>    gen_{0};
    std::atomic<int>         remaining_{0};
    std::atomic<int>         sleeping_{0};
    std::mutex               wake_mtx_;
    std::condition_variable  wake_cv_;
    Job                      active_job_;
};

} // namespace nemochonk
