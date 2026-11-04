// N5 G121: the prefill GEMM's byte-identity claims, tested. launch_qlinear at M > GEMV_MAXM runs qgemm2 (PF2), whose
// last <= 64 rows run on 64-row tiles (PF-T64); CARTHAGE_QGEMM2=0 keeps the legacy qgemm_kernel and
// CARTHAGE_QGEMM_T64=0 whole 128-row tiles (both read once per process). This binary prints one FNV-1a hash of the
// fp16 output per case; tests/test_qgemm_eq.py runs it under the three settings and requires identical lines.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "engine_internal.h"

#undef CK
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); return 1; } } while (0)

template <class T> static T* up(const std::vector<T>& h) {
    T* p = nullptr;
    if (cudaMalloc(&p, h.size() * sizeof(T) + 16) != cudaSuccess) return nullptr;
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

int main() {
    std::mt19937 rng(121);
    std::uniform_int_distribution<uint32_t> word;
    std::normal_distribution<float> nd(0.f, 1.f);
    int cases = 0;
    for (int bits : {4, 8})
        for (int group : {64, 128})
            for (auto nk : std::vector<std::pair<int, int>>{{256, 1536}, {1536, 1536}, {2048, 4096}})
                for (int M : {17, 40, 64, 100, 128, 129, 192, 200, 300}) {  // tails of 1..64 rows and none
                    const int N = nk.first, K = nk.second;
                    std::vector<int32_t> a((size_t)M * K / 4), asum((size_t)M * K / 64);
                    std::vector<float> xs((size_t)M * K / 64);
                    std::vector<uint32_t> qw((size_t)K / (32 / bits) * N);
                    std::vector<__half> sc((size_t)K / group * N), of((size_t)K / group * N), bias(N);
                    for (auto& x : a) x = (int32_t)word(rng);
                    for (auto& x : asum) x = (int32_t)(word(rng) % 2048) - 1024;
                    for (auto& x : xs) x = 0.01f + 0.001f * std::fabs(nd(rng));
                    for (auto& x : qw) x = word(rng);
                    for (auto& x : sc) x = __float2half(0.002f * (1.f + std::fabs(nd(rng))));
                    for (auto& x : of) x = __float2half(0.01f * nd(rng));
                    for (auto& x : bias) x = __float2half(0.1f * nd(rng));
                    int32_t *da = up(a), *dsum = up(asum);
                    float* dxs = up(xs);
                    uint32_t* dqw = up(qw);
                    __half *dsc = up(sc), *dof = up(of), *db = up(bias), *dy = up(std::vector<__half>((size_t)M * N));
                    if (!da || !dsum || !dxs || !dqw || !dsc || !dof || !db || !dy) { printf("cudaMalloc failed\n"); return 1; }
                    launch_qlinear(bits, da, dxs, dsum, dqw, dsc, dof, db, dy, M, N, K, group, 0);
                    CK(cudaDeviceSynchronize());
                    std::vector<__half> y((size_t)M * N);
                    CK(cudaMemcpy(y.data(), dy, y.size() * 2, cudaMemcpyDeviceToHost));
                    uint64_t h = 1469598103934665603ull;
                    const unsigned char* p = (const unsigned char*)y.data();
                    for (size_t i = 0; i < y.size() * 2; ++i) { h ^= p[i]; h *= 1099511628211ull; }
                    printf("bits %d group %d N %d K %d M %d %016llx\n", bits, group, N, K, M, (unsigned long long)h);
                    ++cases;
                    for (void* q : {(void*)da, (void*)dsum, (void*)dxs, (void*)dqw, (void*)dsc, (void*)dof, (void*)db, (void*)dy})
                        cudaFree(q);
                }
    printf("%d cases\n", cases);
    return 0;
}
