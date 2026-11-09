// G187 probe: per-launch fixed cost of a dependent kernel chain (CUDA graph) vs a persistent kernel with grid barriers.
// nvcc -O3 -arch=sm_75 -o mk_bench mk_bench.cu ; ./mk_bench PHASES BYTES_PER_PHASE [GRID]
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
namespace cg = cooperative_groups;
#define CK(x) do { cudaError_t e = (x); if (e) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

__device__ __forceinline__ unsigned read_phase(const uint4* p, size_t n, unsigned acc) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = __ldg(p + i); acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    return acc;
}
__global__ void phase_kernel(const uint4* p, size_t n, unsigned* out) {
    const unsigned a = read_phase(p, n, 0);
    if (a == 0x12345678u) out[blockIdx.x] = a;  // keeps the loads
}
__global__ void persistent_kernel(const uint4* p, size_t n, int phases, unsigned* out) {
    cg::grid_group g = cg::this_grid();
    unsigned a = 0;
    for (int ph = 0; ph < phases; ++ph) { a = read_phase(p + (size_t)ph * n, n, a); g.sync(); }
    if (a == 0x12345678u) out[blockIdx.x] = a;
}
int main(int argc, char** argv) {
    const int phases = argc > 1 ? atoi(argv[1]) : 250;
    const size_t bytes = argc > 2 ? strtoull(argv[2], 0, 10) : 1330000;
    const size_t n = bytes / 16;
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    int bps = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, persistent_kernel, 256, 0));
    const int grid = argc > 3 ? atoi(argv[3]) : pr.multiProcessorCount * bps;  // argv[3]: a grid to test (<= resident)
    uint4* buf; unsigned* out;
    CK(cudaMalloc(&buf, std::max<size_t>(16, (size_t)phases * n * 16))); CK(cudaMemset(buf, 1, std::max<size_t>(16, (size_t)phases * n * 16)));
    CK(cudaMalloc(&out, 4096 * 4));
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t gr; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int ph = 0; ph < phases; ++ph) phase_kernel<<<grid, 256, 0, st>>>(buf + (size_t)ph * n, n, out);
    CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ge, gr, 0));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto med = [&](auto f) { std::vector<float> t; for (int r = 0; r < 25; ++r) { CK(cudaEventRecord(e0, st)); f(); CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (r >= 5) t.push_back(ms); }
        std::sort(t.begin(), t.end()); return t[t.size() / 2]; };
    const float tg = med([&] { CK(cudaGraphLaunch(ge, st)); });
    int ph_ = phases; size_t n_ = n;
    void* args[] = {&buf, &n_, &ph_, &out};
    const float tp = med([&] { CK(cudaLaunchCooperativeKernel((void*)persistent_kernel, grid, 256, args, 0, st)); });
    const double ideal = (double)phases * n * 16 / 188.1e9 * 1e3;
    printf("SMs %d blocks %d phases %d bytes/phase %zu | graph %.4f ms (%.2f us/phase) | persistent %.4f ms (%.2f us/phase) | "
           "bytes/188.1GB/s %.4f ms | graph-ideal %.2f us/phase, persistent-ideal %.2f us/phase\n", pr.multiProcessorCount, grid,
           phases, n * 16, tg, tg * 1e3 / phases, tp, tp * 1e3 / phases, ideal, (tg - ideal) * 1e3 / phases, (tp - ideal) * 1e3 / phases);
    return 0;
}
