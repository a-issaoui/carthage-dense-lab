// KV8 (kernels/carthage_kv8.cu): INT8 KV cache. The quantisation itself is tier 2, but every piece around it is exact
// and tested byte for byte here:
//   writer : q is byte-identical to the fp16 kv1 writer (rope_kv_kv1 / rope_kv_norm_kv1), and the int8 codes + fp16
//            scales equal a CPU quantiser applied to the fp16 writer's K / V rows;
//   readers: decode_attention_kv8 (M = 1 and M > 1), decode_attention_kv8_quant (o-proj quantiser fused) and PA2-KV8
//            are byte-identical to their fp16 twins run on the DEQUANTISED cache (code * scale rounded to fp16).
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
template <class T> static bool same(const std::vector<T>& a, const std::vector<T>& b) { return a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * sizeof(T)); }

// CPU reference quantiser of one logical row (dims in natural order) -> codes in KV1 order + D / KV8_GROUP fp16 scales,
// one per KV8_GROUP consecutive STORED (permuted) elements
static void quant_ref(const float* x, int D, int8_t* row, __half* sc) {
    std::vector<float> st(D);
    for (int d = 0; d < D; ++d) st[(d % 32) * (D / 32) + d / 32] = x[d];
    for (int g = 0; g < D / KV8_GROUP; ++g) {
        float amax = 0.f;
        for (int j = g * KV8_GROUP; j < (g + 1) * KV8_GROUP; ++j) amax = std::max(amax, std::fabs(st[j]));
        const __half sh = __float2half(amax / 127.f);
        const float s = __half2float(sh);
        for (int j = g * KV8_GROUP; j < (g + 1) * KV8_GROUP; ++j) {
            int c = 0;
            if (s > 0.f) c = std::max(-127, std::min(127, (int)std::nearbyint(st[j] / s)));
            row[j] = (int8_t)c;
        }
        sc[g] = sh;
    }
}

int main() {
    std::mt19937 rng(1025);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int Tmax = 600, NS = 2;
    int bad = 0, cases = 0;
    for (int D : {64, 128})
        for (auto hk : std::vector<std::pair<int, int>>{{16, 8}, {8, 8}, {16, 4}})
            for (int norm = 0; norm < 2; ++norm) {
                const int H = hk.first, KVH = hk.second, E = D / 32;
                const size_t rows = (size_t)NS * KVH * Tmax, cn = rows * D;
                // ---- writer: M rows of slot 1 at positions p0 .. p0 + M - 1 ---------------------------------
                const int M = 40, p0 = 333;
                std::vector<__half> qp((size_t)M * H * D), kp((size_t)M * KVH * D), vp((size_t)M * KVH * D);
                for (auto& x : qp) x = __float2half(nd(rng) * 2.f);
                for (auto& x : kp) x = __float2half(nd(rng) * (1.f + (rng() % 7 == 0 ? 6.f : 0.f)));  // some outliers
                for (auto& x : vp) x = __float2half(nd(rng));
                std::vector<__half> cs((size_t)Tmax * D), sn((size_t)Tmax * D), qn(D), kn(D);
                for (auto& x : cs) x = __float2half(nd(rng) * 0.5f);
                for (auto& x : sn) x = __float2half(nd(rng) * 0.5f);
                for (auto& x : qn) x = __float2half(1.f + 0.1f * nd(rng));
                for (auto& x : kn) x = __float2half(1.f + 0.1f * nd(rng));
                std::vector<int64_t> sl(M, 1), ps(M);
                for (int i = 0; i < M; ++i) ps[i] = p0 + i;
                std::vector<__half> zc(cn), zq((size_t)M * H * D);
                std::vector<int8_t> z8(cn);
                const int NG = D / KV8_GROUP;
                std::vector<__half> zs(rows * NG);
                __half *kc16 = up(zc), *vc16 = up(zc), *qo16 = up(zq), *qo8 = up(zq), *ks = up(zs), *vs = up(zs);
                int8_t *kc8 = up(z8), *vc8 = up(z8);
                __half *qpA = up(qp), *kpA = up(kp), *qpB = up(qp), *kpB = up(kp), *dvp = up(vp);
                __half *dcs = up(cs), *dsn = up(sn), *dqn = up(qn), *dkn = up(kn);
                int64_t *dsl = up(sl), *dps = up(ps);
                if (norm) launch_rope_kv_norm_kv1(qpA, kpA, dvp, dqn, dkn, 1e-6f, dcs, dsn, dsl, dps, qo16, kc16, vc16, M, H, KVH, D, Tmax, 0);
                else launch_rope_kv_kv1(qpA, kpA, dvp, dcs, dsn, dsl, dps, qo16, kc16, vc16, M, H, KVH, D, Tmax, 0);
                launch_rope_kv8(qpB, kpB, dvp, norm ? dqn : nullptr, norm ? dkn : nullptr, 1e-6f, dcs, dsn, dsl, dps, qo8,
                                kc8, vc8, ks, vs, M, H, KVH, D, Tmax, true, 0);
                CK(cudaDeviceSynchronize());
                ++cases;
                if (!same(down(qo16, zq.size()), down(qo8, zq.size()))) { printf("FAIL q D %d H %d KVH %d norm %d\n", D, H, KVH, norm); ++bad; }
                {   // codes / scales vs the CPU quantiser on the fp16 writer's rows
                    const auto k16 = down(kc16, cn), v16 = down(vc16, cn);
                    const auto k8 = down(kc8, cn), v8 = down(vc8, cn);
                    const auto kss = down(ks, rows * NG), vss = down(vs, rows * NG);
                    int wrong = 0;
                    for (int i = 0; i < M; ++i)
                        for (int h = 0; h < KVH; ++h) {
                            const size_t r = ((size_t)1 * KVH + h) * Tmax + ps[i];
                            for (int which = 0; which < 2; ++which) {
                                const auto& src = which ? v16 : k16;
                                std::vector<float> x(D);
                                for (int d = 0; d < D; ++d) x[d] = __half2float(src[r * D + (d % 32) * E + d / 32]);
                                std::vector<int8_t> row(D);
                                std::vector<__half> sc(NG);
                                quant_ref(x.data(), D, row.data(), sc.data());
                                const auto& got = which ? v8 : k8;
                                const auto& gs = which ? vss : kss;
                                if (memcmp(row.data(), got.data() + r * D, D) || memcmp(sc.data(), &gs[r * NG], 2 * NG)) ++wrong;
                            }
                        }
                    if (wrong) { printf("FAIL codes D %d H %d KVH %d norm %d: %d rows\n", D, H, KVH, norm, wrong); ++bad; }
                    {   // KV8V writer (k8 = false): the fp16 writer's K rows bit for bit, the KV8 writer's V codes / scales
                        __half *qpC = up(qp), *kpC = up(kp), *qoC = up(zq), *kcC = up(zc), *vsC = up(zs);
                        int8_t* vcC = up(z8);
                        launch_rope_kv8(qpC, kpC, dvp, norm ? dqn : nullptr, norm ? dkn : nullptr, 1e-6f, dcs, dsn, dsl, dps,
                                        qoC, kcC, vcC, nullptr, vsC, M, H, KVH, D, Tmax, false, 0);
                        CK(cudaDeviceSynchronize());
                        ++cases;
                        if (!same(down(qoC, zq.size()), down(qo16, zq.size())) || !same(down(kcC, cn), k16) ||
                            !same(down(vcC, cn), v8) || !same(down(vsC, rows * NG), vss)) {
                            printf("FAIL kv8v writer D %d H %d KVH %d norm %d\n", D, H, KVH, norm); ++bad;
                        }
                        for (void* p : {(void*)qpC, (void*)kpC, (void*)qoC, (void*)kcC, (void*)vsC, (void*)vcC}) cudaFree(p);
                    }
                    // KV8_SIM: the fp16 cache rounded in place must be exactly fp16(code * scale) of the KV8 writer on
                    // the selected tensor(s), and untouched elsewhere
                    for (int mode = 1; mode <= 3; ++mode) {
                        __half *sk = up(k16), *sv = up(v16);
                        launch_kv8_sim(sk, sv, dsl, dps, M, KVH, D, Tmax, mode, 0);
                        CK(cudaDeviceSynchronize());
                        auto ek = k16, ev = v16;
                        for (int i = 0; i < M; ++i)
                            for (int h = 0; h < KVH; ++h) {
                                const size_t r = ((size_t)1 * KVH + h) * Tmax + ps[i];
                                for (int j = 0; j < D; ++j) {
                                    if (mode & 1) ek[r * D + j] = __float2half((float)k8[r * D + j] * __half2float(kss[r * NG + j / KV8_GROUP]));
                                    if (mode & 2) ev[r * D + j] = __float2half((float)v8[r * D + j] * __half2float(vss[r * NG + j / KV8_GROUP]));
                                }
                            }
                        ++cases;
                        if (!same(down(sk, cn), ek) || !same(down(sv, cn), ev)) { printf("FAIL kv8 sim mode %d D %d H %d KVH %d norm %d\n", mode, D, H, KVH, norm); ++bad; }
                        cudaFree(sk);
                        cudaFree(sv);
                    }
                }
                for (void* p : {(void*)kc16, (void*)vc16, (void*)qo16, (void*)qo8, (void*)ks, (void*)vs, (void*)kc8,
                                (void*)vc8, (void*)qpA, (void*)kpA, (void*)qpB, (void*)kpB, (void*)dvp, (void*)dcs,
                                (void*)dsn, (void*)dqn, (void*)dkn, (void*)dsl, (void*)dps}) cudaFree(p);

                // ---- readers: random int8 cache + scales vs the fp16 kernels on its dequantisation ------------
                std::vector<int8_t> c8k(cn), c8v(cn);
                std::vector<__half> sk(rows * NG), sv(rows * NG), dk(cn), dv(cn);
                for (size_t i = 0; i < cn; ++i) { c8k[i] = (int8_t)((int)(rng() % 255) - 127); c8v[i] = (int8_t)((int)(rng() % 255) - 127); }
                for (size_t r = 0; r < rows * NG; ++r) { sk[r] = __float2half(0.002f + 0.03f * (rng() % 1000) / 1000.f); sv[r] = __float2half(0.002f + 0.03f * (rng() % 1000) / 1000.f); }
                for (size_t r = 0; r < rows; ++r)
                    for (int j = 0; j < D; ++j) {
                        dk[r * D + j] = __float2half((float)c8k[r * D + j] * __half2float(sk[r * NG + j / KV8_GROUP]));
                        dv[r * D + j] = __float2half((float)c8v[r * D + j] * __half2float(sv[r * NG + j / KV8_GROUP]));
                    }
                int8_t *gk8 = up(c8k), *gv8 = up(c8v);
                __half *gsk = up(sk), *gsv = up(sv), *gdk = up(dk), *gdv = up(dv);
                for (int k8 = 0; k8 < 2; ++k8)  // k8 = 0: KV8V (fp16 K = the dequantised K rows, no K scales)
                for (int MM : {1, 5, 40}) {
                    const void* rk = k8 ? (const void*)gk8 : (const void*)gdk;
                    const __half* rks = k8 ? gsk : nullptr;
                    std::vector<__half> q((size_t)MM * H * D), z((size_t)MM * H * D);
                    for (auto& x : q) x = __float2half(nd(rng));
                    std::vector<int64_t> s2(MM, 1), p2(MM);
                    for (int i = 0; i < MM; ++i) p2[i] = (MM == 40 ? 200 : 590 - MM) + i;
                    __half *dq = up(q), *oA = up(z), *oB = up(z);
                    int64_t *ds = up(s2), *dp = up(p2);
                    const float scale = 1.f / std::sqrt((float)D);
                    ++cases;
                    if (MM <= 16) {
                        launch_decode_attention_kv1(dq, gdk, gdv, ds, dp, oA, MM, H, KVH, Tmax, D, scale, 0, 0.f, 0);
                        launch_decode_attention_kv8(dq, rk, gv8, rks, gsv, ds, dp, oB, MM, H, KVH, Tmax, D, scale, 0, 0.f, k8, 0);
                    } else {
                        launch_prefill_attention_pa2(dq, gdk, gdv, ds, dp, oA, MM, H, KVH, Tmax, D, scale, 0, 0.f, true, true, 0);
                        launch_prefill_attention_pa2_kv8(dq, rk, gv8, rks, gsv, ds, dp, oB, MM, H, KVH, Tmax, D, scale, 0, 0.f, true, k8, 0);
                    }
                    CK(cudaDeviceSynchronize());
                    if (!same(down(oA, z.size()), down(oB, z.size()))) { printf("FAIL reader k8 %d M %d D %d H %d KVH %d\n", k8, MM, D, H, KVH); ++bad; }
                    if (MM == 1 && D == 128) {  // the fused o-proj quantiser variant
                        ++cases;
                        const int K = H * D;
                        std::vector<int32_t> za(K), zs2(K / 64);
                        std::vector<float> zx(K / 64);
                        int32_t *aA = up(za), *aB = up(za), *sA = up(zs2), *sB = up(zs2);
                        float *xA = up(zx), *xB = up(zx);
                        launch_decode_attention_kv1_quant(dq, gdk, gdv, ds, dp, oA, aA, xA, sA, 1, H, KVH, Tmax, D, scale, 0, 0.f, true, 0);
                        launch_decode_attention_kv8_quant(dq, rk, gv8, rks, gsv, ds, dp, oB, aB, xB, sB, 1, H, KVH, Tmax, D, scale, 0, 0.f, true, k8, 0);
                        CK(cudaDeviceSynchronize());
                        if (!same(down(oA, z.size()), down(oB, z.size())) || !same(down(aA, za.size()), down(aB, za.size())) ||
                            !same(down(xA, zx.size()), down(xB, zx.size())) || !same(down(sA, zs2.size()), down(sB, zs2.size()))) {
                            printf("FAIL fused quant reader k8 %d H %d KVH %d\n", k8, H, KVH); ++bad;
                        }
                        for (void* p : {(void*)aA, (void*)aB, (void*)sA, (void*)sB, (void*)xA, (void*)xB}) cudaFree(p);
                    }
                    for (void* p : {(void*)dq, (void*)oA, (void*)oB, (void*)ds, (void*)dp}) cudaFree(p);
                }
                for (void* p : {(void*)gk8, (void*)gv8, (void*)gsk, (void*)gsv, (void*)gdk, (void*)gdv}) cudaFree(p);
            }
    printf("KV8 reference: %d / %d cases fail\n", bad, cases);
    return bad ? 1 : 0;
}
