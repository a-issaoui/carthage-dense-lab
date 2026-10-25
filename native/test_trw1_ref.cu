// TRW1 (kernels/carthage_qlinear.cu, 2026-10-25): launch_qlinear_tri_rope (q/k/v GEMV + the attention cache writer in
// one launch) vs launch_qlinear_tri followed by the separate writer it replaces, byte for byte:
//   kmode 0: rope_kv_norm_kv1 / rope_kv_kv1 (FP16 KV1 cache)
//   kmode 1: rope_kv8, k8 = true (KV8)      kmode 2: rope_kv8, k8 = false (KV8V)
// Compared: q / k / v projections (q and k are normalised in place by the writers), rotated q, the whole K / V cache
// and both scale arrays, and the ticket counters (must be 0 again). Shapes: Qwen3-0.6B (16 x 128 heads / 8 kv),
// Qwen2.5-1.5B (12 / 2), a D = 64 shape; W4 / W8 V; norm on / off; offsets and bias on / off; three positions in a
// row on the same buffers (the counters must reset) and a CUDA-graph replay. The shapes satisfy launch_qlinear_tri's
// block-count rule on a 14-SM GTX 1650 (the 1.5B shape exactly: 28 q + k blocks); elsewhere a refusal is reported.
//   make build/test_trw1_ref
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "engine_internal.h"

#undef CK
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
template <class T> static T* up(const std::vector<T>& h) { T* p; CK(cudaMalloc(&p, h.size() * sizeof(T) + 16)); CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
template <class T> static bool same(const T* a, const T* b, size_t n) { return !memcmp(down(a, n).data(), down(b, n).data(), n * sizeof(T)); }

struct Side {  // one engine's buffers
    __half *qp, *kp, *vp, *qo, *ksc, *vsc;
    void *kc, *vc;
};

int main() {
    std::mt19937 rng(1025);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<uint32_t> ud;
    struct Shape { int K, H, KVH, D; };
    int bad = 0, cases = 0;
    const int NS = 2, L = 48;
    for (Shape sh : {Shape{1024, 16, 8, 128}, Shape{1536, 12, 2, 128}, Shape{1024, 16, 16, 64}})
    for (int bits3 : {4, 8})
    for (int group : {64, 128})
    for (int var = 0; var < 3; ++var)  // 0 plain, 1 offsets, 2 offsets + bias
    for (int norm = 0; norm < 2; ++norm)
    for (int kmode = 0; kmode < 3; ++kmode) {
        const int K = sh.K, H = sh.H, KVH = sh.KVH, D = sh.D;
        const int N[3] = {H * D, KVH * D, KVH * D}, bits[3] = {4, 4, bits3};
        uint32_t* qw[3];
        __half *sc[3], *of[3], *bi[3];
        for (int m = 0; m < 3; ++m) {
            std::vector<uint32_t> hw((size_t)K / (bits[m] == 4 ? 8 : 4) * N[m]);
            for (auto& v : hw) v = ud(rng);
            std::vector<__half> hs((size_t)K / group * N[m]), ho(hs.size()), hb(N[m]);
            for (auto& v : hs) v = __float2half(0.003f * (1.f + 0.2f * nd(rng)));
            for (auto& v : ho) v = __float2half(-0.02f * (1.f + 0.2f * nd(rng)));
            for (auto& v : hb) v = __float2half(0.1f * nd(rng));
            qw[m] = up(hw); sc[m] = up(hs); of[m] = up(ho); bi[m] = up(hb);
        }
        auto off = [&](int m) { return var && bits[m] == 4 ? of[m] : nullptr; };
        auto bias = [&](int m) { return var == 2 ? bi[m] : nullptr; };
        std::vector<__half> hin(K), hqn(D), hkn(D), hcos((size_t)L * D), hsin((size_t)L * D);
        for (auto& v : hin) v = __float2half(2.f * nd(rng));
        for (auto& v : hqn) v = __float2half(1.f + 0.2f * nd(rng));
        for (auto& v : hkn) v = __float2half(1.f + 0.2f * nd(rng));
        for (int p = 0; p < L; ++p)
            for (int d = 0; d < D; ++d) {
                const float th = p * std::pow(10000.f, -(float)(2 * (d % (D / 2))) / D);
                hcos[(size_t)p * D + d] = __float2half(std::cos(th));
                hsin[(size_t)p * D + d] = __float2half(std::sin(th));
            }
        __half *di = up(hin), *qn = up(hqn), *kn = up(hkn), *cosT = up(hcos), *sinT = up(hsin);
        int32_t* a = up(std::vector<int32_t>(K / 4));
        float* xs = up(std::vector<float>(K / 64));
        int32_t* as = up(std::vector<int32_t>(K / 64));
        launch_quantize_per_token_rot(di, a, xs, as, 1, K, true, 0);
        const size_t rows = (size_t)NS * KVH * L, eb = kmode == 0 ? 2 : 1, kb = kmode == 2 ? 2 : eb;
        Side s[2];
        for (Side& x : s) {
            x.qp = up(std::vector<__half>(N[0])); x.kp = up(std::vector<__half>(N[1]));
            x.vp = up(std::vector<__half>(N[2])); x.qo = up(std::vector<__half>(N[0]));
            x.kc = up(std::vector<uint8_t>(rows * D * kb)); x.vc = up(std::vector<uint8_t>(rows * D * eb));
            x.ksc = up(std::vector<__half>(rows * D / 32)); x.vsc = up(std::vector<__half>(rows * D / 32));
        }
        int* cnt = up(std::vector<int>(H + 2 * KVH));
        int64_t* slot = up(std::vector<int64_t>{1});
        int64_t* posd = up(std::vector<int64_t>{0});
        const __half* qnn = norm ? qn : nullptr;
        const __half* knn = norm ? kn : nullptr;
        auto ref = [&](Side& x, cudaStream_t st) {
            if (!launch_qlinear_tri(4, 4, bits3, a, xs, as, qw[0], sc[0], off(0), bias(0), x.qp, N[0], qw[1], sc[1],
                                    off(1), bias(1), x.kp, N[1], qw[2], sc[2], off(2), bias(2), x.vp, N[2], 1, K, K, K,
                                    group, group, group, st))
                return false;
            if (kmode)
                launch_rope_kv8(x.qp, x.kp, x.vp, qnn, knn, 1e-6f, cosT, sinT, slot, posd, x.qo, x.kc, x.vc, x.ksc,
                                x.vsc, 1, H, KVH, D, L, kmode == 1, st);
            else if (norm)
                launch_rope_kv_norm_kv1(x.qp, x.kp, x.vp, qn, kn, 1e-6f, cosT, sinT, slot, posd, x.qo,
                                        (__half*)x.kc, (__half*)x.vc, 1, H, KVH, D, L, st);
            else
                launch_rope_kv_kv1(x.qp, x.kp, x.vp, cosT, sinT, slot, posd, x.qo, (__half*)x.kc, (__half*)x.vc, 1, H,
                                   KVH, D, L, st);
            return true;
        };
        auto fused = [&](Side& x, cudaStream_t st) {
            return launch_qlinear_tri_rope(4, 4, bits3, a, xs, as, qw[0], sc[0], off(0), bias(0), x.qp, N[0], qw[1],
                                           sc[1], off(1), bias(1), x.kp, N[1], qw[2], sc[2], off(2), bias(2), x.vp,
                                           N[2], 1, K, K, K, group, group, group, qnn, knn, 1e-6f, cosT, sinT, slot,
                                           posd, x.qo, x.kc, x.vc, kmode ? x.ksc : nullptr, kmode ? x.vsc : nullptr,
                                           H, KVH, D, L, kmode, cnt, st);
        };
        auto check = [&](const char* what) {
            CK(cudaDeviceSynchronize());
            const auto c = down(cnt, H + 2 * KVH);
            bool zero = true;
            for (int v : c) zero = zero && v == 0;
            const bool ok = zero && same(s[0].qp, s[1].qp, N[0]) && same(s[0].kp, s[1].kp, N[1]) &&
                            same(s[0].vp, s[1].vp, N[2]) && same(s[0].qo, s[1].qo, N[0]) &&
                            same((uint8_t*)s[0].kc, (uint8_t*)s[1].kc, rows * D * kb) &&
                            same((uint8_t*)s[0].vc, (uint8_t*)s[1].vc, rows * D * eb) &&
                            (kmode != 1 || same(s[0].ksc, s[1].ksc, rows * D / 32)) &&
                            (kmode == 0 || same(s[0].vsc, s[1].vsc, rows * D / 32));
            if (!ok && ++bad <= 10)
                printf("FAIL %s K %d H %d KVH %d D %d W%d-V group %d var %d norm %d kmode %d (counters 0: %d)\n", what,
                       K, H, KVH, D, bits3, group, var, norm, kmode, zero);
            ++cases;
        };
        bool refused = false;
        for (int64_t p : {int64_t(0), int64_t(17), int64_t(L - 1)}) {
            CK(cudaMemcpy(posd, &p, 8, cudaMemcpyHostToDevice));
            if (!ref(s[0], 0) || !fused(s[1], 0)) { refused = true; break; }
            check("launch");
        }
        if (refused) { ++bad; printf("FAIL refused K %d H %d KVH %d D %d\n", K, H, KVH, D); }
        else {
            cudaStream_t st;
            CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
            cudaGraph_t g[2];
            cudaGraphExec_t ex[2];
            for (int i = 0; i < 2; ++i) {
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                if (i == 0) ref(s[0], st); else fused(s[1], st);
                CK(cudaStreamEndCapture(st, &g[i]));
                CK(cudaGraphInstantiate(&ex[i], g[i], nullptr, nullptr, 0));
            }
            for (int64_t p : {int64_t(5), int64_t(30)}) {
                CK(cudaMemcpy(posd, &p, 8, cudaMemcpyHostToDevice));
                CK(cudaGraphLaunch(ex[0], st)); CK(cudaGraphLaunch(ex[1], st)); CK(cudaStreamSynchronize(st));
                check("graph replay");
            }
            for (int i = 0; i < 2; ++i) { CK(cudaGraphExecDestroy(ex[i])); CK(cudaGraphDestroy(g[i])); }
            CK(cudaStreamDestroy(st));
        }
        for (int m = 0; m < 3; ++m) { cudaFree(qw[m]); cudaFree(sc[m]); cudaFree(of[m]); cudaFree(bi[m]); }
        for (Side& x : s)
            for (void* q : {(void*)x.qp, (void*)x.kp, (void*)x.vp, (void*)x.qo, x.kc, x.vc, (void*)x.ksc, (void*)x.vsc})
                cudaFree(q);
        for (void* q : {(void*)di, (void*)qn, (void*)kn, (void*)cosT, (void*)sinT, (void*)a, (void*)xs, (void*)as,
                        (void*)cnt, (void*)slot, (void*)posd})
            cudaFree(q);
    }
    // refusals: no counters, D not a multiple of 64, N1 != H D, a KV8 cache without scales
    int dummy = 0;
    const bool acc = launch_qlinear_tri_rope(4, 4, 4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, 2048, nullptr, nullptr, nullptr, nullptr, nullptr, 1024, nullptr,
                                             nullptr, nullptr, nullptr, nullptr, 1024, 1, 1024, 1024, 1024, 64, 64, 64,
                                             nullptr, nullptr, 1e-6f, nullptr, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, nullptr, nullptr, nullptr, 16, 8, 128, 48, 0, nullptr, 0) ||
                     launch_qlinear_tri_rope(4, 4, 4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, 2048, nullptr, nullptr, nullptr, nullptr, nullptr, 1024, nullptr,
                                             nullptr, nullptr, nullptr, nullptr, 1024, 1, 1024, 1024, 1024, 64, 64, 64,
                                             nullptr, nullptr, 1e-6f, nullptr, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, nullptr, nullptr, nullptr, 16, 8, 120, 48, 0, &dummy, 0) ||
                     launch_qlinear_tri_rope(4, 4, 4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, 2048, nullptr, nullptr, nullptr, nullptr, nullptr, 1024, nullptr,
                                             nullptr, nullptr, nullptr, nullptr, 1024, 1, 1024, 1024, 1024, 64, 64, 64,
                                             nullptr, nullptr, 1e-6f, nullptr, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, nullptr, nullptr, nullptr, 8, 8, 128, 48, 0, &dummy, 0) ||
                     launch_qlinear_tri_rope(4, 4, 4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, 2048, nullptr, nullptr, nullptr, nullptr, nullptr, 1024, nullptr,
                                             nullptr, nullptr, nullptr, nullptr, 1024, 1, 1024, 1024, 1024, 64, 64, 64,
                                             nullptr, nullptr, 1e-6f, nullptr, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, nullptr, nullptr, nullptr, 16, 8, 128, 48, 2, &dummy, 0);
    if (acc) { ++bad; printf("FAIL: an unsupported launch was accepted\n"); }
    printf("TRW1 tri + cache writer vs tri + separate writer: %d / %d cases differ\n", bad, cases);
    printf("TRW1 reference: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
