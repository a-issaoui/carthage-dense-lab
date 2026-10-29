// VRAM bandwidth of this GPU, the denominator of tools/roofline.py: a streaming read (each 16-byte vector read once,
// summed so the loads cannot be dropped), a write, and a device-to-device copy over a buffer far larger than L2.
// Prints one JSON line; the reported figure per kind is the median of the timed repetitions.
//   build/membw [MiB]        (default 1024)
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "membw: %s: %s\n", #x, cudaGetErrorString(e_));                 \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

__global__ void read_kernel(const float4* __restrict__ p, size_t n, float* __restrict__ sink) {
    float acc = 0.f;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float4 v = p[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 1234.5f) *sink = acc;  // never true for the zeroed buffer; keeps the loads
}

__global__ void write_kernel(float4* __restrict__ p, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}

template <class F>
static double median_gbs(F launch, double bytes, int reps) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    launch();  // warm-up
    CK(cudaDeviceSynchronize());
    std::vector<double> gbs;
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(a));
        launch();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, a, b));
        gbs.push_back(bytes / (ms * 1e-3) / 1e9);
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    std::sort(gbs.begin(), gbs.end());
    return gbs[gbs.size() / 2];
}

int main(int argc, char** argv) {
    const size_t mib = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1024;
    if (mib < 64 || mib > 3072) {
        std::fprintf(stderr, "membw: buffer of 64..3072 MiB\n");
        return 2;
    }
    const size_t bytes = mib << 20, n = bytes / sizeof(float4);
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    if (bytes < 8 * (size_t)prop.l2CacheSize) {  // the buffer must stream from VRAM, not stay in L2 after warm-up
        std::fprintf(stderr, "membw: %zu MiB is under 8x the %d-byte L2\n", mib, prop.l2CacheSize);
        return 2;
    }
    float4 *x = nullptr, *y = nullptr;
    float* sink = nullptr;
    CK(cudaMalloc(&x, bytes));
    CK(cudaMalloc(&y, bytes / 2));  // the copy moves half the buffer each way
    CK(cudaMalloc(&sink, sizeof(float)));
    CK(cudaMemset(x, 0, bytes));
    const int threads = 256, blocks = prop.multiProcessorCount * (prop.maxThreadsPerMultiProcessor / threads) * 4;
    const int reps = 21;
    const double rd = median_gbs([&] { read_kernel<<<blocks, threads>>>(x, n, sink); }, (double)bytes, reps);
    const double wr = median_gbs([&] { write_kernel<<<blocks, threads>>>(x, n); }, (double)bytes, reps);
    const double cp = median_gbs([&] { CK(cudaMemcpy(y, x, bytes / 2, cudaMemcpyDeviceToDevice)); }, (double)bytes, reps);
    CK(cudaGetLastError());
    // theoretical: memory clock (kHz, double data rate as reported) x 2 x bus bytes
    int mclk = 0, busw = 0;
    CK(cudaDeviceGetAttribute(&mclk, cudaDevAttrMemoryClockRate, 0));
    CK(cudaDeviceGetAttribute(&busw, cudaDevAttrGlobalMemoryBusWidth, 0));
    const double peak = 2.0 * mclk * 1e3 * (busw / 8.0) / 1e9;
    std::printf("{\"device\": \"%s\", \"pci\": \"%04x:%02x:%02x\", \"buffer_mib\": %zu, \"reps\": %d, \"read_gbs\": %.1f, \"write_gbs\": %.1f, "
                "\"copy_gbs\": %.1f, \"theoretical_gbs\": %.1f}\n",
                prop.name, prop.pciDomainID, prop.pciBusID, prop.pciDeviceID, mib, reps, rd, wr, cp, peak);
    CK(cudaFree(x));
    CK(cudaFree(y));
    CK(cudaFree(sink));
    return 0;
}
