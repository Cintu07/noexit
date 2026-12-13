// Measure achievable DRAM read bandwidth on this GPU.
//
// Decode at batch 1 is a pure weight-streaming problem, so this number is
// the roof every other result in the repo is compared against.
//
//   nvcc -O3 -arch=native bench/bandwidth.cu -o build/bandwidth && build/bandwidth

#include <cstdio>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

template <int UNROLL>
__global__ void read_kernel(const uint4 *__restrict__ p, size_t n, uint32_t *out) {
    uint32_t acc = 0;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + (UNROLL - 1) * stride < n; i += UNROLL * stride) {
        uint4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; u++) v[u] = __ldcs(p + i + u * stride);
#pragma unroll
        for (int u = 0; u < UNROLL; u++) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    for (; i < n; i += stride) { uint4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x12345678u) out[0] = acc;  // keep the loads alive
}

int main() {
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    int clock_khz = 0, bus_bits = 0;
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, 0);
    cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, 0);
    printf("%s  sm_%d%d  %d SMs  L2 %d KB  smem/block optin %zu KB\n", prop.name,
           prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / 1024,
           prop.sharedMemPerBlockOptin / 1024);
    printf("spec bandwidth (driver clock x bus): %.1f GB/s\n",
           2.0 * clock_khz * 1e3 * (bus_bits / 8) / 1e9);

    size_t bytes = (size_t)1 << 30;  // 1 GiB, far past L2
    uint4 *buf;
    uint32_t *out;
    CK(cudaMalloc(&buf, bytes));
    CK(cudaMalloc(&out, 4));
    CK(cudaMemset(buf, 1, bytes));
    size_t n = bytes / sizeof(uint4);

    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    int sms = prop.multiProcessorCount;
    float best = 0;
    for (int bpsm : {1, 2, 4, 8}) {
        for (int threads : {256, 512, 1024}) {
            if (bpsm * threads > prop.maxThreadsPerMultiProcessor) continue;
            std::vector<float> ms;
            for (int r = 0; r < 12; r++) {
                cudaEventRecord(a);
                read_kernel<4><<<sms * bpsm, threads>>>(buf, n, out);
                cudaEventRecord(b);
                cudaEventSynchronize(b);
                float t;
                cudaEventElapsedTime(&t, a, b);
                if (r >= 2) ms.push_back(t);
            }
            std::sort(ms.begin(), ms.end());
            float gbs = bytes / (ms[ms.size() / 2] * 1e-3) / 1e9;
            best = std::max(best, gbs);
            printf("  %d blocks/SM x %4d threads: %6.1f GB/s\n", bpsm, threads, gbs);
        }
    }
    printf("measured peak read bandwidth: %.1f GB/s\n", best);
    CK(cudaGetLastError());
    return 0;
}
