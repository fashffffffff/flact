#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

__global__ void autotune_vram_read_kernel(const uint4* __restrict__ src, size_t n_u4, uint32_t* __restrict__ sink) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = idx; i < n_u4; i += stride) {
        uint4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) sink[0] = acc;
}

extern "C" {

struct GpuHwReport {
    int ok;
    char name[128];
    int sm_major;
    int sm_minor;
    int multi_processors;
    size_t total_vram_bytes;
    size_t free_vram_bytes;
    double vram_read_gbps;
    double pcie_h2d_gbps;
    double pcie_d2h_gbps;
};

void flact_autotune_probe_gpu(GpuHwReport* rep) {
    memset(rep, 0, sizeof(*rep));
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return;

    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return;
    strncpy(rep->name, prop.name, sizeof(rep->name) - 1);
    rep->sm_major = prop.major;
    rep->sm_minor = prop.minor;
    rep->multi_processors = prop.multiProcessorCount;

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return;
    rep->total_vram_bytes = total_b;
    rep->free_vram_bytes = free_b;

    // Allocate 256 MiB VRAM buffer (>> L2 cache) + 64 MiB pinned host buffer for exact BW measurement
    const size_t vram_bytes = 256ull * 1024 * 1024;
    const size_t pcie_bytes = 64ull * 1024 * 1024;
    uint8_t* d_buf = nullptr;
    uint32_t* d_sink = nullptr;
    uint8_t* h_pin = nullptr;
    if (cudaMalloc(&d_buf, vram_bytes) != cudaSuccess) return;
    if (cudaMalloc(&d_sink, 4) != cudaSuccess) { cudaFree(d_buf); return; }
    if (cudaMallocHost(&h_pin, pcie_bytes) != cudaSuccess) { cudaFree(d_buf); cudaFree(d_sink); return; }

    cudaMemset(d_buf, 0x5A, vram_bytes);
    memset(h_pin, 0xA5, pcie_bytes);
    cudaDeviceSynchronize();

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    // 1. VRAM sustained streaming read BW
    autotune_vram_read_kernel<<<256, 256>>>(reinterpret_cast<const uint4*>(d_buf), vram_bytes / 16, d_sink);
    cudaDeviceSynchronize();
    const int v_iters = 16;
    cudaEventRecord(e0);
    for (int i = 0; i < v_iters; ++i) {
        autotune_vram_read_kernel<<<256, 256>>>(reinterpret_cast<const uint4*>(d_buf), vram_bytes / 16, d_sink);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float v_ms = 0.0f;
    cudaEventElapsedTime(&v_ms, e0, e1);
    rep->vram_read_gbps = ((double)vram_bytes * v_iters / 1e9) / ((double)v_ms / 1000.0);

    // 2. PCIe H2D pinned BW
    cudaMemcpy(d_buf, h_pin, pcie_bytes, cudaMemcpyHostToDevice);
    const int p_iters = 8;
    cudaEventRecord(e0);
    for (int i = 0; i < p_iters; ++i) cudaMemcpy(d_buf, h_pin, pcie_bytes, cudaMemcpyHostToDevice);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float h2d_ms = 0.0f;
    cudaEventElapsedTime(&h2d_ms, e0, e1);
    rep->pcie_h2d_gbps = ((double)pcie_bytes * p_iters / 1e9) / ((double)h2d_ms / 1000.0);

    // 3. PCIe D2H pinned BW
    cudaMemcpy(h_pin, d_buf, pcie_bytes, cudaMemcpyDeviceToHost);
    cudaEventRecord(e0);
    for (int i = 0; i < p_iters; ++i) cudaMemcpy(h_pin, d_buf, pcie_bytes, cudaMemcpyDeviceToHost);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float d2h_ms = 0.0f;
    cudaEventElapsedTime(&d2h_ms, e0, e1);
    rep->pcie_d2h_gbps = ((double)pcie_bytes * p_iters / 1e9) / ((double)d2h_ms / 1000.0);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFreeHost(h_pin);
    cudaFree(d_sink);
    cudaFree(d_buf);
    rep->ok = 1;
}

} // extern "C"
