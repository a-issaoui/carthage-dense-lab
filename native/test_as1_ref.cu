// AS1 (kernels/carthage_attention.cu): split long-context decode attention + o-proj quantiser vs the production
// decode_attention_kv1_quant_kernel - byte-identical out / a / xs / asum for P = 2 / 4, contexts 1K-4K, GQA ratios,
// Hadamard on / off, repeated launches (self-resetting tickets) and CUDA-graph replay.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "engine_internal.h"

#undef CK
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
template <class T> static T* up(const std::vector<T>& h) { T* p; CK(cudaMalloc(&p, h.size() * sizeof(T) + 16)); CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
template <class T> static bool same(const std::vector<T>& a, const std::vector<T>& b) { return !memcmp(a.data(), b.data(), a.size() * sizeof(T)); }

int main() {
    std::mt19937 rng(1026);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int D = 128, NS = 2, Tmax = 4200;
    int bad = 0, cases = 0;
    for (auto hk : std::vector<std::pair<int, int>>{{16, 8}, {16, 2}, {12, 2}, {8, 8}})
        for (int T : {1024, 1531, 2048, 4096}) {
            const int H = hk.first, KVH = hk.second, K = H * D;
            const size_t cn = (size_t)NS * KVH * Tmax * D;
            std::vector<__half> kc(cn), vc(cn), q((size_t)K);
            for (auto& x : kc) x = __float2half(nd(rng));
            for (auto& x : vc) x = __float2half(nd(rng));
            for (auto& x : q) x = __float2half(nd(rng) * 1.5f);
            std::vector<int64_t> sl{1}, ps{T - 1};
            __half *dk = up(kc), *dv = up(vc), *dq = up(q);
            int64_t *ds = up(sl), *dp = up(ps);
            std::vector<__half> zo((size_t)K);
            std::vector<int32_t> za((size_t)K), zs((size_t)K / 64), zc((size_t)H, 0);
            std::vector<float> zx((size_t)K / 64), zscr((size_t)as1_scratch_floats(H));
            __half *oA = up(zo), *oB = up(zo);
            int32_t *aA = up(za), *aB = up(za), *sA = up(zs), *sB = up(zs);
            float *xA = up(zx), *xB = up(zx), *scr = up(zscr);
            int* cnt = up(zc);
            const float scale = 0.0883883f;
            for (int rot = 0; rot < 2; ++rot) {
                launch_decode_attention_kv1_quant(dq, dk, dv, ds, dp, oA, aA, xA, sA, 1, H, KVH, Tmax, D, scale, 0, 0.f, rot, 0);
                CK(cudaDeviceSynchronize());
                const auto ro = down(oA, zo.size());
                const auto ra = down(aA, za.size());
                const auto rx = down(xA, zx.size());
                const auto rs = down(sA, zs.size());
                for (int P : {2, 4}) {
                    for (int rep = 0; rep < 3; ++rep) {  // repeated launches: the tickets must reset themselves
                        CK(cudaMemset(oB, 0, zo.size() * 2));
                        if (!launch_decode_attention_as1_quant(dq, dk, dv, ds, dp, oB, aB, xB, sB, 1, H, KVH, Tmax, D, scale, 0, 0.f,
                                                               rot, P, scr, cnt, 0)) { printf("refused\n"); return 1; }
                        CK(cudaDeviceSynchronize());
                        ++cases;
                        if (!same(ro, down(oB, zo.size())) || !same(ra, down(aB, za.size())) || !same(rx, down(xB, zx.size())) ||
                            !same(rs, down(sB, zs.size()))) {
                            printf("FAIL H %d KVH %d T %d rot %d P %d rep %d\n", H, KVH, T, rot, P, rep); ++bad;
                        }
                    }
                    // graph capture + replay
                    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
                    cudaGraph_t g; cudaGraphExec_t ex;
                    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                    launch_decode_attention_as1_quant(dq, dk, dv, ds, dp, oB, aB, xB, sB, 1, H, KVH, Tmax, D, scale, 0, 0.f, rot, P,
                                                      scr, cnt, st);
                    CK(cudaStreamEndCapture(st, &g));
                    CK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
                    for (int r = 0; r < 3; ++r) {
                        CK(cudaMemsetAsync(oB, 0, zo.size() * 2, st));
                        CK(cudaGraphLaunch(ex, st));
                        CK(cudaStreamSynchronize(st));
                        ++cases;
                        if (!same(ro, down(oB, zo.size())) || !same(ra, down(aB, za.size()))) {
                            printf("FAIL graph H %d KVH %d T %d rot %d P %d\n", H, KVH, T, rot, P); ++bad;
                        }
                    }
                    CK(cudaGraphExecDestroy(ex)); CK(cudaGraphDestroy(g)); CK(cudaStreamDestroy(st));
                }
                if (!same(zc, down(cnt, zc.size()))) { printf("FAIL tickets not reset\n"); ++bad; }
            }
            // refusals: window, softcap, M > 1, D != 128, missing scratch
            if (launch_decode_attention_as1_quant(dq, dk, dv, ds, dp, oB, aB, xB, sB, 1, H, KVH, Tmax, D, scale, 64, 0.f, false, 2, scr, cnt, 0) ||
                launch_decode_attention_as1_quant(dq, dk, dv, ds, dp, oB, aB, xB, sB, 1, H, KVH, Tmax, D, scale, 0, 30.f, false, 2, scr, cnt, 0) ||
                launch_decode_attention_as1_quant(dq, dk, dv, ds, dp, oB, aB, xB, sB, 2, H, KVH, Tmax, D, scale, 0, 0.f, false, 2, scr, cnt, 0) ||
                launch_decode_attention_as1_quant(dq, dk, dv, ds, dp, oB, aB, xB, sB, 1, H, KVH, Tmax, D, scale, 0, 0.f, false, 2, nullptr, cnt, 0)) {
                printf("FAIL accepted an unsupported launch\n"); ++bad;
            }
            for (void* p : {(void*)dk, (void*)dv, (void*)dq, (void*)ds, (void*)dp, (void*)oA, (void*)oB, (void*)aA, (void*)aB,
                            (void*)sA, (void*)sB, (void*)xA, (void*)xB, (void*)scr, (void*)cnt}) cudaFree(p);
        }
    printf("AS1 split decode attention vs production: %d / %d cases fail\n", bad, cases);
    return bad ? 1 : 0;
}
