// Can a TMA-fed shared-memory ring reach DRAM peak on a GEMV?
//
// One persistent block per SM. Warp 0 lane 0 streams 16 KB weight pages into
// a ring with cp.async.bulk; the other warps do bf16 x fp32 dot products out
// of shared memory. This is the inner loop of the megakernel, measured alone.
//
//   nvcc -O3 -arch=sm_120 bench/tma_gemv.cu -o build/tma_gemv && build/tma_gemv

#include <cstdio>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

constexpr int K = 1024;
constexpr int PAGE_BYTES = 16384;
constexpr int ROWS_PER_PAGE = PAGE_BYTES / (K * 2);
constexpr int NCONS = 8;

__device__ __forceinline__ uint32_t sa(const void *p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void mbar_init(uint64_t *b, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sa(b)), "r"(n));
}
__device__ __forceinline__ void mbar_expect(uint64_t *b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sa(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t *b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(sa(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t *b, uint32_t parity) {
    uint32_t ok;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(ok) : "r"(sa(b)), "r"(parity) : "memory");
    } while (!ok);
}
__device__ __forceinline__ void tma_load(void *dst, const void *src, uint32_t bytes, uint64_t *bar, uint64_t pol) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 ::"r"(sa(dst)), "l"(src), "r"(bytes), "r"(sa(bar)), "l"(pol) : "memory");
}

template <int NPAGES>
__global__ void __launch_bounds__(32 * (NCONS + 1), 1)
gemv(const __nv_bfloat16 *__restrict__ W, const float *__restrict__ x, float *__restrict__ y, int rows) {
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t *pages = smem;
    float *xs = (float *)(smem + NPAGES * PAGE_BYTES);
    uint64_t *full = (uint64_t *)(xs + K);
    uint64_t *empty = full + NPAGES;

    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (threadIdx.x == 0) {
        for (int i = 0; i < NPAGES; i++) { mbar_init(&full[i], 1); mbar_init(&empty[i], NCONS); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = x[i];
    __syncthreads();

    int npages_total = rows / ROWS_PER_PAGE;
    int per = (npages_total + gridDim.x - 1) / gridDim.x;
    int p0 = blockIdx.x * per, p1 = min(npages_total, p0 + per);

    if (warp == NCONS) {
        if (lane == 0) {
            uint64_t pol;
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
            for (int p = p0, i = 0; p < p1; p++, i++) {
                int s = i % NPAGES;
                if (i >= NPAGES) mbar_wait(&empty[s], ((i / NPAGES) - 1) & 1);
                mbar_expect(&full[s], PAGE_BYTES);
                tma_load(pages + s * PAGE_BYTES, (const uint8_t *)W + (size_t)p * PAGE_BYTES, PAGE_BYTES, &full[s], pol);
            }
        }
        return;
    }
    for (int p = p0, i = 0; p < p1; p++, i++) {
        int s = i % NPAGES;
        mbar_wait(&full[s], (i / NPAGES) & 1);
        const uint4 *row = (const uint4 *)(pages + s * PAGE_BYTES + warp * K * 2);
        float acc = 0;
#pragma unroll
        for (int j = 0; j < K / 256; j++) {
            uint4 w = row[lane + 32 * j];
            const float4 *xv = (const float4 *)(xs + (lane + 32 * j) * 8);
            float4 a = xv[0], b = xv[1];
            const __nv_bfloat162 *h = (const __nv_bfloat162 *)&w;
            float2 f0 = __bfloat1622float2(h[0]), f1 = __bfloat1622float2(h[1]);
            float2 f2 = __bfloat1622float2(h[2]), f3 = __bfloat1622float2(h[3]);
            acc += f0.x * a.x + f0.y * a.y + f1.x * a.z + f1.y * a.w + f2.x * b.x + f2.y * b.y + f3.x * b.z + f3.y * b.w;
        }
        for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
        __syncwarp();
        if (lane == 0) { y[p * ROWS_PER_PAGE + warp] = acc; mbar_arrive(&empty[s]); }
    }
}

template <int NPAGES>
int run(const __nv_bfloat16 *W, const float *x, float *y, int rows, int sms, size_t bytes) {
    size_t smem = NPAGES * PAGE_BYTES + K * 4 + 2 * NPAGES * 8;
    CK(cudaFuncSetAttribute(gemv<NPAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    std::vector<float> ms;
    for (int r = 0; r < 12; r++) {
        cudaEventRecord(a);
        gemv<NPAGES><<<sms, 32 * (NCONS + 1), smem>>>(W, x, y, rows);
        cudaEventRecord(b);
        CK(cudaEventSynchronize(b));
        float t;
        cudaEventElapsedTime(&t, a, b);
        if (r >= 2) ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    printf("  %d pages (%3d KB in flight/SM): %6.1f GB/s\n", NPAGES, NPAGES * PAGE_BYTES / 1024,
           bytes / (ms[ms.size() / 2] * 1e-3) / 1e9);
    return 0;
}

int main() {
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    int rows = 512 * 1024;  // 1 GiB of bf16 weights
    size_t bytes = (size_t)rows * K * 2;
    std::vector<__nv_bfloat16> hw((size_t)rows * K);
    std::vector<float> hx(K);
    uint32_t s = 1;
    auto rnd = [&] { s = s * 1664525u + 1013904223u; return ((s >> 8) & 0xffff) / 65536.f - 0.5f; };
    for (int i = 0; i < 64 * K; i++) hw[i] = __float2bfloat16(rnd());
    for (size_t i = 64 * K; i < hw.size(); i++) hw[i] = hw[i % (64 * K)];
    for (auto &v : hx) v = rnd();

    __nv_bfloat16 *W;
    float *x, *y;
    CK(cudaMalloc(&W, bytes));
    CK(cudaMalloc(&x, K * 4));
    CK(cudaMalloc(&y, rows * 4));
    CK(cudaMemcpy(W, hw.data(), bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x, hx.data(), K * 4, cudaMemcpyHostToDevice));

    printf("bf16 GEMV, %d x %d, %d persistent blocks\n", rows, K, prop.multiProcessorCount);
    run<2>(W, x, y, rows, prop.multiProcessorCount, bytes);
    run<3>(W, x, y, rows, prop.multiProcessorCount, bytes);
    run<4>(W, x, y, rows, prop.multiProcessorCount, bytes);
    run<5>(W, x, y, rows, prop.multiProcessorCount, bytes);

    std::vector<float> hy(rows);
    CK(cudaMemcpy(hy.data(), y, rows * 4, cudaMemcpyDeviceToHost));
    double maxerr = 0;
    for (int r = 0; r < 64; r++) {
        double ref = 0;
        for (int k = 0; k < K; k++) ref += (double)__bfloat162float(hw[(size_t)r * K + k]) * hx[k];
        for (int rep = r; rep < rows; rep += 64 * 997) maxerr = std::max(maxerr, std::abs(ref - hy[rep]));
    }
    printf("max abs error vs fp64: %.2e\n", maxerr);
    return 0;
}
