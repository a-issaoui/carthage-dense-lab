// LH1b falsifier (2026-10-11): the LM head of Qwen3-0.6B (W4, N = 151,936, K = 1024, group 64; layout [K/8][N]) timed
// in full vs its first 832 inputs (13 groups = the f ~ 0.8 prefix of results/step5/lh1/RESULT.md) - the prefix pass of
// a pruned argmax is the same GEMV with K = 832 on the same pointers. Cold L2 (64 MB flush). Rule (written before the
// run, docs/BACKLOG.md LH1b): t_full - t_prefix < 60 us -> no room for the survivor + threshold stages -> drop.
//   make build/lh1b_bench
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

void launch_qlinear(int bits, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* qw,
                    const __half* scales, const __half* offsets, const __half* bias, __half* y, int M, int N, int K,
                    int group, cudaStream_t st);
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

__global__ void read_flush(const int4* p, size_t n, int* sink) {
    int4 acc = make_int4(0, 0, 0, 0);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const int4 x = p[i]; acc.x ^= x.x; acc.y ^= x.y;
    }
    if (acc.x == 0x12345678 && acc.y == 1) *sink = 1;
}

int main() {
    const int N = 151936, K = 1024, G = 64;
    std::mt19937 r(1);
    std::vector<uint32_t> q((size_t)K / 8 * N); for (auto& x : q) x = r();
    std::vector<__half> s((size_t)K / G * N, __float2half(0.01f)), o(s.size(), __float2half(-0.08f));
    uint32_t* qw; __half *sc, *of, *y; int32_t *a, *asum; float* xs;
    CK(cudaMalloc(&qw, q.size() * 4)); CK(cudaMemcpy(qw, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&sc, s.size() * 2)); CK(cudaMemcpy(sc, s.data(), s.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&of, o.size() * 2)); CK(cudaMemcpy(of, o.data(), o.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&y, N * 2)); CK(cudaMalloc(&a, K)); CK(cudaMalloc(&asum, K / 64 * 4)); CK(cudaMalloc(&xs, K / 64 * 4));
    CK(cudaMemset(a, 1, K)); CK(cudaMemset(asum, 0, K / 64 * 4)); CK(cudaMemset(xs, 0, K / 64 * 4));
    const size_t FL = (size_t)64 << 20; char* fl; CK(cudaMalloc(&fl, FL));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::vector<float> t[2];
    for (int rep = 0; rep < 105; ++rep)
        for (int w = 0; w < 2; ++w) {
            read_flush<<<56, 256, 0, st>>>((const int4*)fl, FL / 16, (int*)fl);
            CK(cudaEventRecord(e0, st));
            launch_qlinear(4, a, xs, asum, qw, sc, of, nullptr, y, 1, N, w ? 832 : K, G, st);
            CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (rep >= 5) t[w].push_back(ms * 1000.f);
        }
    for (auto& v : t) std::sort(v.begin(), v.end());
    const float full = t[0][50], pre = t[1][50];
    const double mbf = (K / 2.0 * N + 4.0 * K / G * N) / 1e6, mbp = (832 / 2.0 * N + 4.0 * 13 * N) / 1e6;
    printf("LM head full K=1024: %.1f us (%.0f%% of 188 GB/s) | prefix K=832: %.1f us (%.0f%%) | room %.1f us (%.1f%% of the head)\n",
           full, 100 * mbf / (full * 1e-6) / 188e3, pre, 100 * mbp / (pre * 1e-6) / 188e3, full - pre, 100 * (full - pre) / full);
    printf("rule: room < 60 us -> drop LH1b: %s\n", full - pre < 60.f ? "DROP" : "continue");
    return 0;
}
