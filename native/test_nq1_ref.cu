// NQ1 (2026-10-15): add_rms_norm_quant_reg_kernel vs the certified add_rms_norm_quant_kernel - residual x, h, the
// int8 activations, scales and sums byte for byte. Every dense hidden size class, 1 / 3 / 17 / 64 rows, Hadamard on / off.
//   make build/test_nq1_ref
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "engine_internal.h"

#undef CK  // engine_internal.h's throws; this standalone reference test prints and exits
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
template <class T> static T* up(const std::vector<T>& h) { T* p; CK(cudaMalloc(&p, h.size() * sizeof(T) + 16)); CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
template <class T> static bool same(const std::vector<T>& a, const std::vector<T>& b) { return !memcmp(a.data(), b.data(), a.size() * sizeof(T)); }

int main() {
    std::mt19937 rng(21);
    std::normal_distribution<float> nd(0.f, 1.f);
    int bad = 0, cases = 0, refused = 0;
    for (int K : {64, 128, 192, 896, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 4160, 1000})
        for (int M : {1, 3, 17, 64})
            for (int rot = 0; rot < 2; ++rot)
                for (float scale : {1.f, 40.f}) {
                    std::vector<__half> xh((size_t)M * K), rh((size_t)M * K), wh(K);
                    for (auto& v : xh) v = __float2half(nd(rng) * scale);
                    for (auto& v : rh) v = __float2half(nd(rng) * scale);
                    for (auto& v : wh) v = __float2half(1.f + 0.2f * nd(rng));
                    const int nch = K / 64;
                    __half *xA = up(xh), *xB = up(xh), *r = up(rh), *w = up(wh);
                    std::vector<__half> z((size_t)M * K);
                    __half *yA = up(z), *yB = up(z);
                    std::vector<int32_t> zi((size_t)M * K / 4 + 1), zs((size_t)M * nch + 1);
                    std::vector<float> zf((size_t)M * nch + 1);
                    int32_t *aA = up(zi), *aB = up(zi), *sA = up(zs), *sB = up(zs);
                    float *fA = up(zf), *fB = up(zf);
                    auto release = [&] {
                        for (void* p : {(void*)xA, (void*)xB, (void*)r, (void*)w, (void*)yA, (void*)yB, (void*)aA, (void*)aB,
                                        (void*)sA, (void*)sB, (void*)fA, (void*)fB})
                            cudaFree(p);
                    };
                    // refusal checked first: the certified kernel is only the reference for supported shapes (Codex NQ1 r1 #4, #5)
                    const bool ok = launch_add_rms_norm_quant_nq1(xB, r, w, yB, aB, fB, sB, M, K, 1e-6f, rot, 0);
                    const bool expect = K % 64 == 0 && K <= 4096;
                    if (ok != expect) { ++bad; printf("FAIL K %d: launcher returned %d\n", K, ok); release(); continue; }
                    if (!ok) { ++refused; release(); continue; }
                    launch_add_rms_norm_quant(xA, r, w, yA, aA, fA, sA, M, K, 1e-6f, rot, 0);
                    CK(cudaDeviceSynchronize());
                    const bool same_all = same(down(xA, z.size()), down(xB, z.size())) && same(down(yA, z.size()), down(yB, z.size())) &&
                                          same(down(aA, zi.size()), down(aB, zi.size())) && same(down(sA, zs.size()), down(sB, zs.size())) &&
                                          same(down(fA, zf.size()), down(fB, zf.size()));
                    if (!same_all) { ++bad; if (bad <= 10) printf("FAIL K %d M %d rot %d scale %g\n", K, M, rot, scale); }
                    ++cases;
                    release();
                }
    printf("NQ1 vs certified add_rms_norm_quant: %d / %d cases differ, %d refusals (K %% 64 != 0 or K > 4096)\n", bad, cases, refused);
    return bad ? 1 : 0;
}
