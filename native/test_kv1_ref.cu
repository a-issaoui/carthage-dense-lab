// KV1 (2026-10-15): permuted KV cache rows. The kv1 writers (rope_kv / rope_kv_norm) store exactly the old values at
// the permuted columns, and the kv1 readers (decode M = 1 / M > 1, prefill row tiles) return the old outputs byte for
// byte. Every head_dim, GQA ratios, sliding window, softcap, histories from other sequences.
//   make build/test_kv1_ref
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
static bool same(const std::vector<__half>& a, const std::vector<__half>& b) { return !memcmp(a.data(), b.data(), a.size() * 2); }

int main() {
    std::mt19937 rng(15);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int Tmax = 640, NS = 2;
    int bad = 0, cases = 0;
    for (int D : {32, 64, 96, 128, 160, 192, 256})
        for (auto hk : std::vector<std::pair<int, int>>{{16, 8}, {16, 2}, {12, 2}, {32, 8}, {8, 8}})
            for (int M : {1, 3, 17, 40})
                for (int norm = 0; norm < 2; ++norm)
                    for (int variant = 0; variant < 3; ++variant) {  // 0 plain; 1 window 100; 2 softcap 30
                        const int H = hk.first, KVH = hk.second;
                        const int window = variant == 1 ? 100 : 0;
                        const float cap = variant == 2 ? 30.f : 0.f;
                        if (variant && (D != 128 && D != 64)) continue;
                        const size_t cn = (size_t)NS * KVH * Tmax * D;
                        std::vector<__half> kA(cn), vA(cn), kB(cn), vB(cn);
                        for (size_t i = 0; i < cn; ++i) { kA[i] = __float2half(nd(rng)); vA[i] = __float2half(nd(rng)); }
                        const int E = D / 32;
                        for (size_t r = 0; r < cn / D; ++r)  // history: the same values, permuted columns
                            for (int d = 0; d < D; ++d) {
                                kB[r * D + (d % 32) * E + d / 32] = kA[r * D + d];
                                vB[r * D + (d % 32) * E + d / 32] = vA[r * D + d];
                            }
                        std::vector<__half> qp((size_t)M * H * D), kp((size_t)M * KVH * D), vp((size_t)M * KVH * D);
                        for (auto& x : qp) x = __float2half(nd(rng) * 2.f);
                        for (auto& x : kp) x = __float2half(nd(rng));
                        for (auto& x : vp) x = __float2half(nd(rng));
                        std::vector<__half> cs((size_t)Tmax * D), sn((size_t)Tmax * D), qn(D), kn(D);
                        for (auto& x : cs) x = __float2half(nd(rng) * 0.5f);
                        for (auto& x : sn) x = __float2half(nd(rng) * 0.5f);
                        for (auto& x : qn) x = __float2half(1.f + 0.1f * nd(rng));
                        for (auto& x : kn) x = __float2half(1.f + 0.1f * nd(rng));
                        std::vector<int64_t> sl(M), ps(M);
                        for (int i = 0; i < M; ++i) { sl[i] = M > 3 ? 1 : i % 2; ps[i] = (M > 3 ? 300 : 500 + 7 * i) + (M > 3 ? i : 0); }
                        __half *dkA = up(kA), *dvA = up(vA), *dkB = up(kB), *dvB = up(vB);
                        __half *qpA = up(qp), *kpA = up(kp), *qpB = up(qp), *kpB = up(kp), *dvp = up(vp);
                        __half *dcs = up(cs), *dsn = up(sn), *dqn = up(qn), *dkn = up(kn);
                        int64_t *dsl = up(sl), *dps = up(ps);
                        std::vector<__half> z((size_t)M * H * D);
                        __half *qoA = up(z), *qoB = up(z), *oA = up(z), *oB = up(z);
                        if (norm) {
                            launch_rope_kv_norm(qpA, kpA, dvp, dqn, dkn, 1e-6f, dcs, dsn, dsl, dps, qoA, dkA, dvA, M, H, KVH, D, Tmax, 0);
                            launch_rope_kv_norm_kv1(qpB, kpB, dvp, dqn, dkn, 1e-6f, dcs, dsn, dsl, dps, qoB, dkB, dvB, M, H, KVH, D, Tmax, 0);
                        } else {
                            launch_rope_kv(qpA, kpA, dvp, dcs, dsn, dsl, dps, qoA, dkA, dvA, M, H, KVH, D, Tmax, 0);
                            launch_rope_kv_kv1(qpB, kpB, dvp, dcs, dsn, dsl, dps, qoB, dkB, dvB, M, H, KVH, D, Tmax, 0);
                        }
                        const bool pre = M > 16 && window == 0;
                        bool okA, okB;
                        if (pre) {
                            okA = launch_prefill_attention(qoA, dkA, dvA, dsl, dps, oA, M, H, KVH, Tmax, D, 0.09f, window, cap, 0);
                            okB = launch_prefill_attention_kv1(qoB, dkB, dvB, dsl, dps, oB, M, H, KVH, Tmax, D, 0.09f, window, cap, 0);
                        } else {
                            okA = launch_decode_attention_ext(qoA, dkA, dvA, dsl, dps, oA, M, H, KVH, Tmax, D, 0.09f, window, cap, 0);
                            okB = launch_decode_attention_kv1(qoB, dkB, dvB, dsl, dps, oB, M, H, KVH, Tmax, D, 0.09f, window, cap, 0);
                        }
                        CK(cudaDeviceSynchronize());
                        // cache B must be cache A with permuted columns (new rows included); q / outputs identical
                        auto hkA = down(dkA, cn), hkB = down(dkB, cn), hvA = down(dvA, cn), hvB = down(dvB, cn);
                        bool cache_ok = true;
                        for (size_t r = 0; r < cn / D && cache_ok; ++r)
                            for (int d = 0; d < D; ++d)
                                if (memcmp(&hkB[r * D + (d % 32) * E + d / 32], &hkA[r * D + d], 2) ||
                                    memcmp(&hvB[r * D + (d % 32) * E + d / 32], &hvA[r * D + d], 2)) { cache_ok = false; break; }
                        const bool q_ok = same(down(qoA, z.size()), down(qoB, z.size()));
                        const bool o_ok = same(down(oA, z.size()), down(oB, z.size()));
                        if (!(okA && okB && cache_ok && q_ok && o_ok)) {
                            ++bad;
                            if (bad <= 10) printf("FAIL D %d H %d KVH %d M %d norm %d variant %d: launch %d/%d cache %d q %d out %d\n",
                                                  D, H, KVH, M, norm, variant, okA, okB, cache_ok, q_ok, o_ok);
                        }
                        ++cases;
                        for (void* p : {(void*)dkA, (void*)dvA, (void*)dkB, (void*)dvB, (void*)qpA, (void*)kpA, (void*)qpB,
                                        (void*)kpB, (void*)dvp, (void*)dcs, (void*)dsn, (void*)dqn, (void*)dkn, (void*)dsl,
                                        (void*)dps, (void*)qoA, (void*)qoB, (void*)oA, (void*)oB})
                            cudaFree(p);
                    }
    printf("KV1 permuted cache vs certified: %d / %d cases differ\n", bad, cases);
    return bad ? 1 : 0;
}
