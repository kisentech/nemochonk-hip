#include "nemochonk/hip_utils.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

namespace nemochonk {

namespace {

__device__ __constant__ float kDevE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

__device__ __forceinline__ float dev_ue8m0_to_f32(uint8_t e) {
    return (e == 0) ? 0.0f : __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float dev_fp8_e4m3fn_to_f32(uint8_t q) {
    uint32_t sign = (q & 0x80u) ? 0x80000000u : 0u;
    uint32_t exp  = (q >> 3) & 0x0Fu;
    uint32_t mant = q & 0x07u;
    if (exp == 0) {
        float v = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    uint32_t u = sign | ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(u);
}

__global__ void vram_copy_kernel(const float4 * __restrict__ src,
                                 float4 * __restrict__ dst,
                                 size_t n_vec4) {
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_vec4; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void dequant_mxfp4_kernel(const uint8_t * __restrict__ w_u8,
                                     const uint8_t * __restrict__ s_u8,
                                     float * __restrict__ out,
                                     int N,
                                     int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_pairs = N * (K / 2);
    if (idx >= total_pairs) return;
    const int n = idx / (K / 2);
    const int pair = idx % (K / 2);
    const int k0 = pair * 2;
    const int g = k0 / 32;
    const float sc = dev_ue8m0_to_f32(s_u8[n * (K / 32) + g]);
    const uint8_t byte = w_u8[idx];
    out[n * K + k0]     = kDevE2M1Lut[byte & 0x0Fu] * sc;
    out[n * K + k0 + 1] = kDevE2M1Lut[(byte >> 4) & 0x0Fu] * sc;
}

__global__ void dequant_fp8_kernel(const uint8_t * __restrict__ q_u8,
                                   const uint8_t * __restrict__ e_u8,
                                   float * __restrict__ out,
                                   int N,
                                   int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = N * K;
    if (idx >= total) return;
    const int n = idx / K;
    const int k = idx % K;
    const float sc = dev_ue8m0_to_f32(e_u8[n * (K / 32) + (k / 32)]);
    out[idx] = dev_fp8_e4m3fn_to_f32(q_u8[idx]) * sc;
}

bool read_sysfs_u64(const std::string & path, size_t & out) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    ifs >> out;
    return !ifs.fail();
}

void query_gtt_for_pci_bus(int pci_bus_id, size_t & gtt_total, size_t & gtt_used) {
    char bus_str[32];
    std::snprintf(bus_str, sizeof(bus_str), "0000:%02x:00.0", pci_bus_id);
    std::string base = std::string("/sys/bus/pci/devices/") + bus_str;
    read_sysfs_u64(base + "/mem_info_gtt_total", gtt_total);
    read_sysfs_u64(base + "/mem_info_gtt_used", gtt_used);
}

double measure_vram_bandwidth_gbps(int device_id, size_t bytes, int iters) {
    HIP_CHECK(hipSetDevice(device_id));
    float4 * d_src = nullptr;
    float4 * d_dst = nullptr;
    HIP_CHECK(hipMalloc(&d_src, bytes));
    HIP_CHECK(hipMalloc(&d_dst, bytes));
    HIP_CHECK(hipMemset(d_src, 1, bytes));

    const size_t n_vec4 = bytes / sizeof(float4);
    hipLaunchKernelGGL(vram_copy_kernel, dim3(1024), dim3(256), 0, 0, d_src, d_dst, n_vec4);
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));
    HIP_CHECK(hipEventRecord(ev0, 0));
    for (int i = 0; i < iters; ++i) {
        hipLaunchKernelGGL(vram_copy_kernel, dim3(1024), dim3(256), 0, 0, d_src, d_dst, n_vec4);
    }
    HIP_CHECK(hipEventRecord(ev1, 0));
    HIP_CHECK(hipEventSynchronize(ev1));

    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    HIP_CHECK(hipFree(d_src));
    HIP_CHECK(hipFree(d_dst));

    return (2.0 * static_cast<double>(bytes) * iters) / (static_cast<double>(ms) * 1e6);
}

void measure_pcie_bandwidth(int device_id, size_t bytes, int iters, double & h2d_gbps, double & d2h_gbps) {
    HIP_CHECK(hipSetDevice(device_id));
    void * h_buf = nullptr;
    void * d_buf = nullptr;
    HIP_CHECK(hipHostMalloc(&h_buf, bytes, hipHostMallocMapped));
    HIP_CHECK(hipMalloc(&d_buf, bytes));

    HIP_CHECK(hipMemcpy(d_buf, h_buf, bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(h_buf, d_buf, bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));

    HIP_CHECK(hipEventRecord(ev0, 0));
    for (int i = 0; i < iters; ++i) {
        HIP_CHECK(hipMemcpyAsync(d_buf, h_buf, bytes, hipMemcpyHostToDevice, 0));
    }
    HIP_CHECK(hipEventRecord(ev1, 0));
    HIP_CHECK(hipEventSynchronize(ev1));
    float ms_h2d = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms_h2d, ev0, ev1));

    HIP_CHECK(hipEventRecord(ev0, 0));
    for (int i = 0; i < iters; ++i) {
        HIP_CHECK(hipMemcpyAsync(h_buf, d_buf, bytes, hipMemcpyDeviceToHost, 0));
    }
    HIP_CHECK(hipEventRecord(ev1, 0));
    HIP_CHECK(hipEventSynchronize(ev1));
    float ms_d2h = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms_d2h, ev0, ev1));

    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    HIP_CHECK(hipFree(d_buf));
    HIP_CHECK(hipHostFree(h_buf));

    h2d_gbps = (static_cast<double>(bytes) * iters) / (static_cast<double>(ms_h2d) * 1e6);
    d2h_gbps = (static_cast<double>(bytes) * iters) / (static_cast<double>(ms_d2h) * 1e6);
}

} // namespace

GpuInfo query_gpu_info(int device_id) {
    hipDeviceProp_t prop {};
    HIP_CHECK(hipGetDeviceProperties(&prop, device_id));
    HIP_CHECK(hipSetDevice(device_id));

    size_t free_b = 0, total_b = 0;
    HIP_CHECK(hipMemGetInfo(&free_b, &total_b));

    GpuInfo info;
    info.device_id  = device_id;
    info.name       = prop.name;
    info.gcn_arch   = prop.gcnArchName;
    info.total_vram = total_b;
    info.free_vram  = free_b;
    info.cu_count   = prop.multiProcessorCount;
    info.warp_size  = prop.warpSize;
    info.pci_bus_id = prop.pciBusID;
    query_gtt_for_pci_bus(info.pci_bus_id, info.gtt_total, info.gtt_used);
    return info;
}

void run_dual_gpu_probe() {
    int count = 0;
    HIP_CHECK(hipGetDeviceCount(&count));
    std::printf("=== HIP Devices (%d) ===\n", count);

    for (int i = 0; i < count; ++i) {
        GpuInfo g = query_gpu_info(i);
        double vram_gbps = measure_vram_bandwidth_gbps(i, 256ull * 1024 * 1024, 20);
        double h2d = 0.0, d2h = 0.0;
        measure_pcie_bandwidth(i, 64ull * 1024 * 1024, 10, h2d, d2h);

        std::printf("  ROCm%d [PCI %02x:00.0] %s (%s) | CUs=%d wave=%d | VRAM %.0f/%.0f MiB free\n",
                    g.device_id, g.pci_bus_id, g.name.c_str(), g.gcn_arch.c_str(),
                    g.cu_count, g.warp_size,
                    g.free_vram / (1024.0 * 1024.0), g.total_vram / (1024.0 * 1024.0));
        std::printf("         VRAM copy: %.1f GB/s | PCIe H2D: %.2f GB/s, D2H: %.2f GB/s | GTT: %.2f/%.2f GiB used\n",
                    vram_gbps, h2d, d2h,
                    g.gtt_used / (1024.0 * 1024.0 * 1024.0),
                    g.gtt_total / (1024.0 * 1024.0 * 1024.0));
    }
}

bool test_gpu_mxfp4_dequant(int device_id,
                            const uint8_t * h_w,
                            const uint8_t * h_scale,
                            const float * h_ref,
                            int N,
                            int K,
                            float & max_abs_err) {
    HIP_CHECK(hipSetDevice(device_id));
    const size_t w_bytes   = static_cast<size_t>(N) * (K / 2);
    const size_t s_bytes   = static_cast<size_t>(N) * (K / 32);
    const size_t out_bytes = static_cast<size_t>(N) * K * sizeof(float);

    uint8_t * d_w = nullptr;
    uint8_t * d_s = nullptr;
    float *   d_o = nullptr;
    HIP_CHECK(hipMalloc(&d_w, w_bytes));
    HIP_CHECK(hipMalloc(&d_s, s_bytes));
    HIP_CHECK(hipMalloc(&d_o, out_bytes));
    HIP_CHECK(hipMemcpy(d_w, h_w, w_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_s, h_scale, s_bytes, hipMemcpyHostToDevice));

    const int pairs = N * (K / 2);
    const int threads = 256;
    const int blocks  = (pairs + threads - 1) / threads;
    hipLaunchKernelGGL(dequant_mxfp4_kernel, dim3(blocks), dim3(threads), 0, 0, d_w, d_s, d_o, N, K);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> h_out(static_cast<size_t>(N) * K);
    HIP_CHECK(hipMemcpy(h_out.data(), d_o, out_bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_w));
    HIP_CHECK(hipFree(d_s));
    HIP_CHECK(hipFree(d_o));

    max_abs_err = 0.0f;
    for (size_t i = 0; i < h_out.size(); ++i) {
        float err = std::fabs(h_out[i] - h_ref[i]);
        if (err > max_abs_err) max_abs_err = err;
    }
    return max_abs_err == 0.0f;
}

bool test_gpu_fp8_dequant(int device_id,
                          const uint8_t * h_q,
                          const uint8_t * h_e8m0,
                          const float * h_ref,
                          int N,
                          int K,
                          float & max_abs_err) {
    HIP_CHECK(hipSetDevice(device_id));
    const size_t q_bytes   = static_cast<size_t>(N) * K;
    const size_t e_bytes   = static_cast<size_t>(N) * (K / 32);
    const size_t out_bytes = static_cast<size_t>(N) * K * sizeof(float);

    uint8_t * d_q = nullptr;
    uint8_t * d_e = nullptr;
    float *   d_o = nullptr;
    HIP_CHECK(hipMalloc(&d_q, q_bytes));
    HIP_CHECK(hipMalloc(&d_e, e_bytes));
    HIP_CHECK(hipMalloc(&d_o, out_bytes));
    HIP_CHECK(hipMemcpy(d_q, h_q, q_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_e, h_e8m0, e_bytes, hipMemcpyHostToDevice));

    const int total   = N * K;
    const int threads = 256;
    const int blocks  = (total + threads - 1) / threads;
    hipLaunchKernelGGL(dequant_fp8_kernel, dim3(blocks), dim3(threads), 0, 0, d_q, d_e, d_o, N, K);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> h_out(static_cast<size_t>(N) * K);
    HIP_CHECK(hipMemcpy(h_out.data(), d_o, out_bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_q));
    HIP_CHECK(hipFree(d_e));
    HIP_CHECK(hipFree(d_o));

    max_abs_err = 0.0f;
    for (size_t i = 0; i < h_out.size(); ++i) {
        float err = std::fabs(h_out[i] - h_ref[i]);
        if (err > max_abs_err) max_abs_err = err;
    }
    return max_abs_err == 0.0f;
}

} // namespace nemochonk
