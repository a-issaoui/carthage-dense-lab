#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
    std::exit(1); } } while (0)

__global__ void copy_uint4_kernel(const uint4* __restrict__ src,
                                  uint4* __restrict__ dst,
                                  size_t count) {
    const size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        dst[i] = src[i];
    }
}

static double percentile(std::vector<float> values, double q) {
    std::sort(values.begin(), values.end());
    const size_t i = (size_t)(q * (values.size() - 1));
    return values[i];
}

int main(int argc, char** argv) {
    const size_t mib = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 256;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 100;
    if (mib < 16 || iters < 1) {
        std::fprintf(stderr, "usage: %s [MiB>=16] [iterations>=1]\n", argv[0]);
        return 2;
    }

    int dev = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
    int memory_clock_khz = 0, memory_bus_width = 0;
    CK(cudaDeviceGetAttribute(&memory_clock_khz, cudaDevAttrMemoryClockRate, dev));
    CK(cudaDeviceGetAttribute(&memory_bus_width, cudaDevAttrGlobalMemoryBusWidth, dev));
    const size_t bytes = mib * 1024ull * 1024ull;
    const size_t count = bytes / sizeof(uint4);
    uint4 *src = nullptr, *dst = nullptr;
    CK(cudaMalloc(&src, count * sizeof(uint4)));
    CK(cudaMalloc(&dst, count * sizeof(uint4)));
    CK(cudaMemset(src, 0x5a, count * sizeof(uint4)));
    CK(cudaMemset(dst, 0, count * sizeof(uint4)));

    // A fixed 4 CTAs/SM supplies enough independent requests without making the
    // result dependent on a guessed grid size. The payload is much larger than
    // TU117 L2, and every timed launch reads and writes it once.
    const int blocks = prop.multiProcessorCount * 4;
    const int threads = 256;
    for (int i = 0; i < 10; ++i)
        copy_uint4_kernel<<<blocks, threads>>>(src, dst, count);
    CK(cudaDeviceSynchronize());

    cudaEvent_t beg, end;
    CK(cudaEventCreate(&beg));
    CK(cudaEventCreate(&end));
    std::vector<float> ms;
    ms.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        CK(cudaEventRecord(beg));
        copy_uint4_kernel<<<blocks, threads>>>(src, dst, count);
        CK(cudaEventRecord(end));
        CK(cudaEventSynchronize(end));
        float elapsed = 0.f;
        CK(cudaEventElapsedTime(&elapsed, beg, end));
        ms.push_back(elapsed);
    }
    CK(cudaGetLastError());

    const double med_ms = percentile(ms, 0.50);
    const double p95_ms = percentile(ms, 0.95);
    const double traffic = 2.0 * (double)bytes;  // one DRAM read + one DRAM write
    const double gbps = traffic / (med_ms * 1.0e6);
    const double nominal = 2.0 * (double)memory_clock_khz * 1000.0 *
                           ((double)memory_bus_width / 8.0) / 1.0e9;

    unsigned int first = 0;
    CK(cudaMemcpy(&first, dst, sizeof(first), cudaMemcpyDeviceToHost));
    std::printf("device=%s cc=%d.%d sms=%d memory_mib=%llu bus_bits=%d memory_clock_khz=%d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.totalGlobalMem / (1024ull * 1024ull), memory_bus_width,
                memory_clock_khz);
    std::printf("payload_mib=%zu grid=%d block=%d iterations=%d median_ms=%.6f p95_ms=%.6f "
                "aggregate_gbps=%.3f nominal_gbps=%.3f pct_nominal=%.2f first=0x%08x\n",
                mib, blocks, threads, iters, med_ms, p95_ms, gbps, nominal,
                100.0 * gbps / nominal, first);
    std::printf("@json {\"device\":\"%s\",\"cc\":\"%d.%d\",\"sms\":%d,"
                "\"memory_mib\":%llu,\"payload_mib\":%zu,\"grid\":%d,\"block\":%d,"
                "\"iterations\":%d,\"median_ms\":%.9f,\"p95_ms\":%.9f,"
                "\"aggregate_gbps\":%.6f,\"nominal_gbps\":%.6f,\"pct_nominal\":%.6f}\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.totalGlobalMem / (1024ull * 1024ull), mib, blocks, threads,
                iters, med_ms, p95_ms, gbps, nominal, 100.0 * gbps / nominal);

    CK(cudaEventDestroy(beg));
    CK(cudaEventDestroy(end));
    CK(cudaFree(src));
    CK(cudaFree(dst));
    return 0;
}
