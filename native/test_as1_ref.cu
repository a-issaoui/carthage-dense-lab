// AS1 (kernels/carthage_attention.cu): split long-context decode attention + o-proj quantiser vs the production
// decode_attention_kv1_quant_kernel - byte-identical out / a / xs / asum for P = 2 / 4, contexts 1K-4K, GQA ratios,
// Hadamard on / off, repeated launches (self-resetting tickets) and CUDA-graph replay.
// N5 G613: the attention-only AS1 (launch_decode_attention_as1, the gated-attention layers of qwen3_5_moe, whose gate
// sits between the attention and O's quantiser) vs the one-row production kernel launch_decode_attention_kv1 at head
// dims 64 / 128 / 256 (the tiny q35 model, the dense shape, KAT), contexts 1 .. 24,576, P = 2 / 4, repeated launches
// and graph replay; out byte for byte. Mutant: a dropped block of 64 positions (masked to p = 0 exactly, so the
// production kernel computes the attention without it) must not match.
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

static int gated(int& cases) {
    std::mt19937 rng(613);
    std::normal_distribution<float> nd(0.f, 1.f);
    int bad = 0;
    struct Shape { int H, KVH, D; std::vector<int> Ts; };
    const std::vector<Shape> shapes{{16, 2, 256, {1, 7, 128, 4096, 24576}}, {4, 2, 64, {1, 7, 63, 128, 4096}},
                                    {16, 2, 128, {1, 7, 128, 4096}}, {16, 8, 256, {1, 130, 2048}}};
    for (const Shape& sh : shapes) {
        const int H = sh.H, KVH = sh.KVH, D = sh.D, NS = 2, Tmax = sh.Ts.back() + 8, K = H * D;
        const size_t cn = (size_t)NS * KVH * Tmax * D;
        std::vector<__half> kc(cn), vc(cn), q((size_t)K);
        for (auto& x : kc) x = __float2half(nd(rng));
        for (auto& x : vc) x = __float2half(nd(rng));
        for (auto& x : q) x = __float2half(nd(rng) * 1.5f);
        __half *dk = up(kc), *dv = up(vc), *dq = up(q);
        std::vector<__half> zo((size_t)K);
        std::vector<int> zc((size_t)H, 0);
        __half *oA = up(zo), *oB = up(zo);
        float* scr = up(std::vector<float>((size_t)as1_scratch_floats(H, D)));
        int* cnt = up(zc);
        const float scale = 1.f / sqrtf((float)D);
        for (int T : sh.Ts) {
            std::vector<int64_t> sl{1}, ps{T - 1};
            int64_t *ds = up(sl), *dp = up(ps);
            if (!launch_decode_attention_kv1(dq, dk, dv, ds, dp, oA, 1, H, KVH, Tmax, D, scale, 0, 0.f, 0)) {
                printf("generic refused D %d\n", D); return bad + 1;
            }
            CK(cudaDeviceSynchronize());
            const auto ro = down(oA, zo.size());
            for (int P : {2, 4}) {
                for (int rep = 0; rep < 3; ++rep) {  // repeated launches: the tickets must reset themselves
                    CK(cudaMemset(oB, 0, zo.size() * 2));
                    if (!launch_decode_attention_as1(dq, dk, dv, ds, dp, oB, 1, H, KVH, Tmax, D, scale, 0, 0.f, P, scr, cnt, 0)) {
                        printf("FAIL gated AS1 refused H %d KVH %d D %d P %d\n", H, KVH, D, P); ++bad; break;
                    }
                    CK(cudaDeviceSynchronize());
                    ++cases;
                    if (!same(ro, down(oB, zo.size()))) { printf("FAIL gated H %d KVH %d D %d T %d P %d rep %d\n", H, KVH, D, T, P, rep); ++bad; }
                }
                cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
                cudaGraph_t g; cudaGraphExec_t ex;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                launch_decode_attention_as1(dq, dk, dv, ds, dp, oB, 1, H, KVH, Tmax, D, scale, 0, 0.f, P, scr, cnt, st);
                CK(cudaStreamEndCapture(st, &g));
                CK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
                for (int r = 0; r < 2; ++r) {
                    CK(cudaMemsetAsync(oB, 0, zo.size() * 2, st));
                    CK(cudaGraphLaunch(ex, st));
                    CK(cudaStreamSynchronize(st));
                    ++cases;
                    if (!same(ro, down(oB, zo.size()))) { printf("FAIL gated graph H %d D %d T %d P %d\n", H, D, T, P); ++bad; }
                }
                CK(cudaGraphExecDestroy(ex)); CK(cudaGraphDestroy(g)); CK(cudaStreamDestroy(st));
            }
            if (!same(zc, down(cnt, zc.size()))) { printf("FAIL gated tickets not reset\n"); ++bad; }
            if (T >= 128) {  // the mutant: positions [T / 2, T / 2 + 64) of slot 1 dropped. q made non-negative and the
                // block's K rows -60000: their scores are about -1e6, p = __expf(-1e6) = 0 exactly and corr = 1, so the
                // kernel computes the attention without them (every warp has real positions before the block)
                std::vector<__half> km(kc), qm(q);
                for (int i = 0; i < K; ++i) qm[(size_t)i] = __float2half(fabsf(__half2float(q[(size_t)i])));
                for (int kvh = 0; kvh < KVH; ++kvh)
                    for (int t = T / 2; t < T / 2 + 64; ++t)
                        for (int d = 0; d < D; ++d) km[(((size_t)1 * KVH + kvh) * Tmax + t) * D + d] = __float2half(-60000.f);
                __half *dkm = up(km), *dqm = up(qm);
                launch_decode_attention_kv1(dqm, dk, dv, ds, dp, oA, 1, H, KVH, Tmax, D, scale, 0, 0.f, 0);  // clean
                launch_decode_attention_as1(dqm, dkm, dv, ds, dp, oB, 1, H, KVH, Tmax, D, scale, 0, 0.f, 2, scr, cnt, 0);  // dropped
                CK(cudaDeviceSynchronize());
                ++cases;
                const auto clean = down(oA, zo.size()), dropped = down(oB, zo.size());
                if (same(clean, dropped)) { printf("FAIL mutant (dropped block) matched D %d T %d\n", D, T); ++bad; }
                launch_decode_attention_kv1(dqm, dkm, dv, ds, dp, oA, 1, H, KVH, Tmax, D, scale, 0, 0.f, 0);  // both drop it
                CK(cudaDeviceSynchronize());
                ++cases;
                if (!same(dropped, down(oA, zo.size()))) { printf("FAIL gated masked cache H %d D %d T %d\n", H, D, T); ++bad; }
                cudaFree(dkm); cudaFree(dqm);
            }
            cudaFree(ds); cudaFree(dp);
        }
        if (D == 256 && H == 16 && KVH == 2) {  // kernel time at the longest context [measured, events; not a gate]
            std::vector<int64_t> sl{1}, ps{sh.Ts.back() - 1};
            int64_t *ds = up(sl), *dp = up(ps);
            cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            auto time = [&](auto f) { f(); CK(cudaEventRecord(e0)); for (int r = 0; r < 20; ++r) f(); CK(cudaEventRecord(e1));
                                      CK(cudaEventSynchronize(e1)); float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1)); return ms / 20; };
            const float tg = time([&] { launch_decode_attention_kv1(dq, dk, dv, ds, dp, oA, 1, H, KVH, Tmax, D, scale, 0, 0.f, 0); });
            const float t2 = time([&] { launch_decode_attention_as1(dq, dk, dv, ds, dp, oB, 1, H, KVH, Tmax, D, scale, 0, 0.f, 2, scr, cnt, 0); });
            const float t4 = time([&] { launch_decode_attention_as1(dq, dk, dv, ds, dp, oB, 1, H, KVH, Tmax, D, scale, 0, 0.f, 4, scr, cnt, 0); });
            printf("H 16 KVH 2 D 256 T %d: generic %.3f ms, AS1 P 2 %.3f ms, P 4 %.3f ms per layer [measured]\n",
                   sh.Ts.back(), tg, t2, t4);
            cudaFree(ds); cudaFree(dp);
        }
        {  // refusals: window, softcap, M > 1, a head dim without an instantiation, missing scratch, parts 3
            std::vector<int64_t> sl{1, 1}, ps{0, 1};
            int64_t *ds = up(sl), *dp = up(ps);
            if (launch_decode_attention_as1(dq, dk, dv, ds, dp, oB, 1, H, KVH, Tmax, D, scale, 64, 0.f, 2, scr, cnt, 0) ||
                launch_decode_attention_as1(dq, dk, dv, ds, dp, oB, 1, H, KVH, Tmax, D, scale, 0, 30.f, 2, scr, cnt, 0) ||
                launch_decode_attention_as1(dq, dk, dv, ds, dp, oB, 2, H, KVH, Tmax, D, scale, 0, 0.f, 2, scr, cnt, 0) ||
                launch_decode_attention_as1(dq, dk, dv, ds, dp, oB, 1, H, KVH, Tmax, 96, scale, 0, 0.f, 2, scr, cnt, 0) ||
                launch_decode_attention_as1(dq, dk, dv, ds, dp, oB, 1, H, KVH, Tmax, D, scale, 0, 0.f, 2, nullptr, cnt, 0) ||
                launch_decode_attention_as1(dq, dk, dv, ds, dp, oB, 1, H, KVH, Tmax, D, scale, 0, 0.f, 3, scr, cnt, 0)) {
                printf("FAIL gated AS1 accepted an unsupported launch\n"); ++bad;
            }
            cudaFree(ds); cudaFree(dp);
        }
        for (void* p : {(void*)dk, (void*)dv, (void*)dq, (void*)oA, (void*)oB, (void*)scr, (void*)cnt}) cudaFree(p);
    }
    return bad;
}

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
    int gcases = 0;
    const int gbad = gated(gcases);
    printf("AS1 attention-only (gated layers) vs launch_decode_attention_kv1: %d / %d cases fail\n", gbad, gcases);
    bad += gbad;
    return bad ? 1 : 0;
}
