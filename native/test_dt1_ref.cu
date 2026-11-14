// DT1 (kernels/carthage_decode_tiled.cu): tiled GQA long-context decode attention + o-proj quantiser. Tier 2 (the
// summation order differs), so the attention output is checked against an fp64 reference, with the production kernel's
// own error as the yardstick:
//   max |dt1 - ref| <= max(2 * max |prod - ref|, 2^-10 * max |ref|)   (fp16 output rounding is 2^-11 relative)
// and the fused quantiser must be byte-identical to launch_quantize_per_token_rot applied to DT1's own output.
// Covers fp16 and KV8 caches, contexts 64-4K (partial last tiles, parts without tiles), GQA 1/2/4/6/7/8, P 1/4/8/16,
// Hadamard on / off, repeated launches (self-resetting tickets).
//   build/test_dt1_ref              accuracy test
//   build/test_dt1_ref bench H KVH  kernel times vs the production kernel / AS1 at T = 1K, 2K, 4K
//                                   (DT1_BENCH_T / DT1_BENCH_P: comma lists of contexts / part counts; the bench's
//                                   cache is as long as the longest context, e.g. 32K for N5 A13)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <tuple>

#include "engine_internal.h"

#undef CK
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
template <class T> static T* up(const std::vector<T>& h) { T* p; CK(cudaMalloc(&p, h.size() * sizeof(T) + 16)); CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
template <class T> static bool same(const std::vector<T>& a, const std::vector<T>& b) { return a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * sizeof(T)); }

constexpr int D = 128, NS = 2, Tmax = 4200;
static int phys(int d) { return (d % 32) * 4 + d / 32; }

struct Cache {
    int KVH;
    std::vector<__half> k, v;         // fp16 cache (KV1 layout) or the dequantised KV8 cache
    std::vector<int8_t> k8, v8;       // KV8 codes (KV1 layout)
    std::vector<__half> ks, vs;       // KV8 scales [NS, KVH, Tmax, D / KV8_GROUP]
};

static Cache make_cache(int KVH, bool q8, std::mt19937& rng, int tmax = Tmax) {
    std::normal_distribution<float> nd(0.f, 1.f);
    Cache c;
    c.KVH = KVH;
    const size_t n = (size_t)NS * KVH * tmax * D, ns = (size_t)NS * KVH * tmax;
    c.k.resize(n); c.v.resize(n);
    if (!q8) {
        for (auto& x : c.k) x = __float2half(nd(rng));
        for (auto& x : c.v) x = __float2half(nd(rng));
        return c;
    }
    constexpr int NG = D / KV8_GROUP;
    c.k8.resize(n); c.v8.resize(n); c.ks.resize(ns * NG); c.vs.resize(ns * NG);
    std::uniform_int_distribution<int> code(-127, 127);
    for (size_t g = 0; g < ns * NG; ++g) {
        c.ks[g] = __float2half(0.02f + 0.01f * std::fabs(nd(rng)));
        c.vs[g] = __float2half(0.02f + 0.01f * std::fabs(nd(rng)));
    }
    for (size_t r = 0; r < ns; ++r)
        for (int j = 0; j < D; ++j) {
            const size_t i = r * D + j;
            c.k8[i] = (int8_t)code(rng);
            c.v8[i] = (int8_t)code(rng);
            c.k[i] = __float2half((float)c.k8[i] * __half2float(c.ks[r * NG + j / KV8_GROUP]));
            c.v[i] = __float2half((float)c.v8[i] * __half2float(c.vs[r * NG + j / KV8_GROUP]));
        }
    return c;
}

// fp64 reference over the exact cache values (KV8: code * scale in fp64, not the fp16-rounded copy; KV8V: k8 = false,
// K is the fp16 copy)
static std::vector<double> reference(const Cache& c, bool k8, bool v8, const std::vector<__half>& q, int H, int T,
                                     float scale) {
    const int G = H / c.KVH;
    std::vector<double> out((size_t)H * D);
    std::vector<double> s(T);
    for (int h = 0; h < H; ++h) {
        const size_t rb = ((size_t)1 * c.KVH + h / G) * Tmax;
        double mx = -1e300;
        for (int t = 0; t < T; ++t) {
            double a = 0;
            for (int d = 0; d < D; ++d) {
                const size_t i = (rb + t) * D + phys(d);
                const double kv = k8 ? (double)c.k8[i] * __half2float(c.ks[(rb + t) * (D / KV8_GROUP) + phys(d) / KV8_GROUP])
                                     : __half2float(c.k[i]);
                a += (double)__half2float(q[(size_t)h * D + d]) * (double)scale * kv;
            }
            s[t] = a;
            mx = std::max(mx, a);
        }
        double z = 0;
        for (int t = 0; t < T; ++t) z += (s[t] = std::exp(s[t] - mx));
        for (int d = 0; d < D; ++d) {
            double o = 0;
            for (int t = 0; t < T; ++t) {
                const size_t i = (rb + t) * D + phys(d);
                o += s[t] * (v8 ? (double)c.v8[i] * __half2float(c.vs[(rb + t) * (D / KV8_GROUP) + phys(d) / KV8_GROUP])
                                : __half2float(c.v[i]));
            }
            out[(size_t)h * D + d] = o / z;
        }
    }
    return out;
}

static double max_err(const std::vector<__half>& o, const std::vector<double>& r) {
    double e = 0;
    for (size_t i = 0; i < o.size(); ++i) e = std::max(e, std::fabs((double)__half2float(o[i]) - r[i]));
    return e;
}

static int bench(int H, int KVH) {
    std::mt19937 rng(7);
    const char* tl = getenv("DT1_BENCH_T");
    std::vector<int> Ts;
    if (tl) for (const char* p = tl; *p;) { Ts.push_back(atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; }
    else Ts = {1024, 2048, 4096};
    if (Ts.empty() || *std::min_element(Ts.begin(), Ts.end()) <= 0 ||
        *std::max_element(Ts.begin(), Ts.end()) > (1 << 20)) {  // N5 E10: empty -> UB; Codex c2 #4: max + 8 overflowed
        fprintf(stderr, "DT1_BENCH_T must be a comma list of positive contexts up to 1048576 (got \"%s\")\n", tl ? tl : "");
        return 2;
    }
    // DT1_BENCH_ITERS n: no warm-up, one timed batch of n launches per variant, so a sanitizer sees every variant
    // without the ~370 launches each that time out racecheck (N5 G198)
    const char* il = getenv("DT1_BENCH_ITERS");
    const bool iok = !il || (*il && strspn(il, "0123456789") == strlen(il) && strlen(il) <= 4);  // before atoi (Codex #2)
    const int iters = il && iok ? atoi(il) : 0;
    if (il && (!iok || iters < 1 || iters > 1000)) {
        fprintf(stderr, "DT1_BENCH_ITERS must be 1 to 1000 (got \"%s\")\n", il);
        return 2;
    }
    const int warm = il ? 0 : 20, reps = il ? 1 : 7, per = il ? iters : 50;
    const int TB = std::max(Tmax, *std::max_element(Ts.begin(), Ts.end()) + 8);  // the cache covers every context asked
    const Cache c = make_cache(KVH, false, rng, TB);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__half> q((size_t)H * D);
    for (auto& x : q) x = __float2half(nd(rng) * 1.5f);
    __half *dk = up(c.k), *dv = up(c.v), *dq = up(q), *o = up(std::vector<__half>((size_t)H * D));
    std::vector<int8_t> k8((size_t)NS * KVH * TB * D, 3);
    std::vector<__half> s8((size_t)NS * KVH * TB * (D / KV8_GROUP), __float2half(0.01f));
    int8_t *dk8 = up(k8), *dv8 = up(k8);
    __half *dks = up(s8), *dvs = up(s8);
    int32_t* a = up(std::vector<int32_t>((size_t)H * D));
    int32_t* as = up(std::vector<int32_t>((size_t)H * D / 64));
    float* xs = up(std::vector<float>((size_t)H * D / 64));
    float* scr = up(std::vector<float>((size_t)dt1_scratch_floats(H, 32) + as1_scratch_floats(H)));
    int* cnt = up(std::vector<int>((size_t)std::max(H, 64), 0));  // Codex A14 #1: up to H tickets (GB = 1)
    std::vector<int64_t> sl{1};
    int64_t* ds = up(sl);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const char* pl = getenv("DT1_BENCH_P");  // optional: only these part counts (e.g. for ncu)
    auto pon = [&](int P) {
        if (!pl) return true;
        for (const char* p = pl; *p;) { if (atoi(p) == P) return true; while (*p && *p != ',') ++p; if (*p) ++p; }
        return false;
    };
    printf("blocks per SM: fp16 %d  kv8 %d  kv8v %d\n", dt1_blocks_per_sm(H, KVH, true, false, false),
           dt1_blocks_per_sm(H, KVH, true, true, true), dt1_blocks_per_sm(H, KVH, true, false, true));
    for (int T : Ts) {
        int64_t* dp = up(std::vector<int64_t>{T - 1});
        auto time = [&](auto&& f) {
            for (int i = 0; i < warm; ++i) f();
            std::vector<float> ms;
            for (int r = 0; r < reps; ++r) {
                CK(cudaEventRecord(e0));
                for (int i = 0; i < per; ++i) f();
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float m; CK(cudaEventElapsedTime(&m, e0, e1));
                ms.push_back(m * 1000.f / per);
            }
            std::sort(ms.begin(), ms.end());
            return ms[reps / 2];
        };
        const float sc = 0.0883883f;
        const float tp = time([&] { launch_decode_attention_kv1_quant(dq, dk, dv, ds, dp, o, a, xs, as, 1, H, KVH, TB, D, sc, 0, 0.f, true, 0); });
        const float ta = time([&] { launch_decode_attention_as1_quant(dq, dk, dv, ds, dp, o, a, xs, as, 1, H, KVH, TB, D, sc, 0, 0.f, true, 2, scr, cnt, 0); });
        printf("T %d  prod %.1f us  as1 %.1f us", T, tp, ta);
        // 1 / 3 / 5: the short class (N5 D13: P = 1 needs no merge, 3 is today's dt1_parts_short_ for KVH 2 on 14 SMs);
        // 7 / 14 / 21 / 28: whole waves of KVH 2 on 14 SMs
        for (int P : {1, 2, 3, 4, 5, 6, 7, 8, 12, 14, 16, 21, 24, 28, 32}) {
            if (!pon(P)) continue;
            const float t = time([&] { launch_decode_attention_dt1_quant(dq, dk, dv, nullptr, nullptr, ds, dp, o, a, xs, as, 1, H, KVH, TB, D, sc, 0, 0.f, true, false, false, P, scr, cnt, 0); });
            printf("  dt1/P%d %.1f", P, t);
        }
        printf("\n   gb:");  // N5 A14: the group split over blocks (GB query heads per block), fp16 cache
        for (int gb : {1, 2, 4, 6, 7})
            if (gb < H / KVH && (H / KVH) % gb == 0)
                for (int P : {1, 2, 3, 4, 5, 6, 7, 8}) {  // N5 G201: every P <= 8 (the rule can pick any)
                    if (!pon(P)) continue;
                    const float t = time([&] { launch_decode_attention_dt1_quant(dq, dk, dv, nullptr, nullptr, ds, dp, o, a, xs, as, 1, H, KVH, TB, D, sc, 0, 0.f, true, false, false, P, scr, cnt, 0, gb); });
                    printf("  g%d/P%d %.1f", gb, P, t);
                }
        printf("\n   kv8: prod %.1f us", time([&] { launch_decode_attention_kv8_quant(dq, dk8, dv8, dks, dvs, ds, dp, o, a, xs, as, 1, H, KVH, TB, D, sc, 0, 0.f, true, true, 0); }));
        for (int P : {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 32}) {
            if (!pon(P)) continue;
            const float t = time([&] { launch_decode_attention_dt1_quant(dq, dk8, dv8, dks, dvs, ds, dp, o, a, xs, as, 1, H, KVH, TB, D, sc, 0, 0.f, true, true, true, P, scr, cnt, 0); });
            printf("  dt1/P%d %.1f", P, t);
        }
        printf("\n   kv8v: prod %.1f us", time([&] { launch_decode_attention_kv8_quant(dq, dk, dv8, nullptr, dvs, ds, dp, o, a, xs, as, 1, H, KVH, TB, D, sc, 0, 0.f, true, false, 0); }));
        for (int P : {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 32}) {
            if (!pon(P)) continue;
            const float t = time([&] { launch_decode_attention_dt1_quant(dq, dk, dv8, nullptr, dvs, ds, dp, o, a, xs, as, 1, H, KVH, TB, D, sc, 0, 0.f, true, false, true, P, scr, cnt, 0); });
            printf("  dt1/P%d %.1f", P, t);
        }
        printf("\n");
        CK(cudaGetLastError());
    }
    return 0;
}

// DT1R: every row of a multi-row launch is byte-identical to a one-row launch at that row's slot and position, with
// rows mixed across MINPOS (short / long part counts in one launch), the same slot in several rows, and a repeat
// (self-resetting tickets).
static int rows_vs_one(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const int MINPOS = 1024;
    const std::vector<int64_t> slots{0, 1, 0, 1, 0, 1}, poss{100, 1500, 1023, 1024, 4000, 63};
    const int M = (int)slots.size();
    int bad = 0, cases = 0;
    for (int mode = 0; mode < 3; ++mode)
        for (auto hk : std::vector<std::pair<int, int>>{{16, 8}, {16, 2}}) {
            const int H = hk.first, KVH = hk.second, K = H * D;
            const bool q8 = mode > 0, k8 = mode == 1;
            const Cache c = make_cache(KVH, q8, rng);
            __half *dk = up(c.k), *dv = up(c.v);
            int8_t *dk8 = q8 ? up(c.k8) : nullptr, *dv8 = q8 ? up(c.v8) : nullptr;
            __half *dks = q8 ? up(c.ks) : nullptr, *dvs = q8 ? up(c.vs) : nullptr;
            const void* kk = k8 ? (void*)dk8 : (void*)dk;
            const void* vv = q8 ? (void*)dv8 : (void*)dv;
            std::vector<__half> q((size_t)M * K);
            for (auto& x : q) x = __float2half(nd(rng) * 3.f);
            __half* dq = up(q);
            int64_t *ds = up(slots), *dp = up(poss);
            __half* o = up(std::vector<__half>((size_t)M * K));
            __half* o1 = up(std::vector<__half>((size_t)K));
            int32_t *a = up(std::vector<int32_t>((size_t)K)), *as = up(std::vector<int32_t>((size_t)K / 64));
            float* xs = up(std::vector<float>((size_t)K / 64));
            // TPPS > 0 (N5 A14): below MINPOS the parts follow the row's position, at most PS
            for (auto pp : std::vector<std::tuple<int, int, int>>{{1, 7, 0}, {2, 3, 0}, {4, 4, 0}, {2, 7, 7}, {3, 7, 2}, {4, 4, 1}}) {
                const int PS = std::get<0>(pp), PL = std::get<1>(pp), TPPS = std::get<2>(pp), PG = std::max(PS, PL);
                float* scr = up(std::vector<float>((size_t)M * dt1_scratch_floats(H, PG)));
                int* cnt = up(std::vector<int>((size_t)M * KVH, 0));
                for (int rep = 0; rep < 2; ++rep) {
                    CK(cudaMemset(o, 0, (size_t)M * K * 2));
                    if (!launch_decode_attention_dt1_rows(dq, kk, vv, k8 ? dks : nullptr, dvs, ds, dp, o, M, H, KVH, Tmax,
                                                          D, 0.0883883f, 0, 0.f, false, k8, q8, PS, PL, MINPOS, scr, cnt, 0, TPPS)) {
                        printf("DT1R refused H %d KVH %d\n", H, KVH);
                        return 1;
                    }
                    CK(cudaDeviceSynchronize());
                    const auto om = down(o, (size_t)M * K);
                    for (int r = 0; r < M; ++r) {
                        const bool lng = poss[r] >= MINPOS;  // the engine's graph class: long -> PL, short -> PS / TPPS
                        CK(cudaMemset(o1, 0, (size_t)K * 2));
                        launch_decode_attention_dt1_quant(dq + (size_t)r * K, kk, vv, k8 ? dks : nullptr, dvs, ds + r, dp + r,
                                                          o1, a, xs, as, 1, H, KVH, Tmax, D, 0.0883883f, 0, 0.f, false, k8,
                                                          q8, lng ? PL : PS, scr, cnt, 0, 0, lng ? 0 : TPPS);
                        CK(cudaDeviceSynchronize());
                        const auto one = down(o1, (size_t)K);
                        ++cases;
                        if (memcmp(one.data(), om.data() + (size_t)r * K, (size_t)K * 2)) {
                            printf("FAIL DT1R mode %d H %d KVH %d PS %d PL %d TPPS %d rep %d row %d (slot %lld pos %lld)\n", mode, H,
                                   KVH, PS, PL, TPPS, rep, r, (long long)slots[r], (long long)poss[r]);
                            ++bad;
                        }
                    }
                }
                CK(cudaFree(scr));
                CK(cudaFree(cnt));
            }
            for (void* p : {(void*)dq, (void*)ds, (void*)dp, (void*)o, (void*)o1, (void*)a, (void*)as, (void*)xs}) CK(cudaFree(p));
            for (void* p : {(void*)dk, (void*)dv, (void*)dk8, (void*)dv8, (void*)dks, (void*)dvs}) if (p) CK(cudaFree(p));
        }
    // more rows than the per-row scratch / tickets are sized for: refused, not launched (Codex DT1R #1)
    if (launch_decode_attention_dt1_rows(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                         DT1R_MAX_ROWS + 1, 16, 8, Tmax, D, 1.f, 0, 0.f, false, false, false, 1, 1, 1024,
                                         (float*)1, (int*)1, 0)) {
        printf("FAIL DT1R accepted %d rows\n", DT1R_MAX_ROWS + 1);
        ++bad;
    }
    printf("DT1R rows vs one-row DT1: %d / %d rows differ\n", bad, cases);
    return bad;
}

#ifdef CARTHAGE_DT1_PROBE
bool dt1_probe_reset();
int dt1_probe_dump(const char* path);
// N5 G196 drill-down (probe build only): probe H KVH T P CSV - 50 one-row fp16 DT1 launches at context T with P parts,
// the per-block phase timeline written for tools/dt1_probe_report.py
static int probe(int H, int KVH, int T, int P, const char* path) {
    std::mt19937 rng(7);
    const int TB = std::max(Tmax, T + 8);
    const Cache c = make_cache(KVH, false, rng, TB);
    std::vector<__half> q((size_t)H * D, __float2half(0.5f));
    __half *dk = up(c.k), *dv = up(c.v), *dq = up(q), *o = up(std::vector<__half>((size_t)H * D));
    int32_t* a = up(std::vector<int32_t>((size_t)H * D));
    int32_t* as = up(std::vector<int32_t>((size_t)H * D / 64));
    float* xs = up(std::vector<float>((size_t)H * D / 64));
    float* scr = up(std::vector<float>((size_t)dt1_scratch_floats(H, P)));
    int* cnt = up(std::vector<int>((size_t)std::max(H, 64), 0));
    int64_t* ds = up(std::vector<int64_t>{1});
    int64_t* dp = up(std::vector<int64_t>{T - 1});
    auto run = [&] { return launch_decode_attention_dt1_quant(dq, dk, dv, nullptr, nullptr, ds, dp, o, a, xs, as, 1, H, KVH, TB, D, 0.0883883f, 0, 0.f, true, false, false, P, scr, cnt, 0); };
    for (int i = 0; i < 20; ++i) if (!run()) return 2;
    CK(cudaDeviceSynchronize());
    if (!dt1_probe_reset()) return 2;
    for (int i = 0; i < 50; ++i) run();
    CK(cudaDeviceSynchronize());
    const int n = dt1_probe_dump(path);
    printf("probe H %d KVH %d T %d P %d: %d records\n", H, KVH, T, P, n);
    return n > 0 ? 0 : 1;
}
#endif

// dumpout PATH: the raw DT1 output bytes (attention + the fused quantiser's codes / scales) over a grid of head shapes,
// contexts, part counts, GB and cache types, so two builds can be compared byte for byte (N5 G197: a byte_identical
// rewrite of the merge is checked against the build before it)
static int dumpout(const char* path) {
    FILE* f = fopen(path, "wb");
    if (!f) return 2;
    const int shapes[][2] = {{12, 2}, {14, 2}, {16, 2}, {16, 8}, {28, 4}, {8, 8}, {32, 4}, {16, 4}};
    for (const auto& sh : shapes) {
        const int H = sh[0], KVH = sh[1], GQ = H / KVH;
        std::mt19937 rng(11 + H * 7 + KVH);
        const Cache c = make_cache(KVH, true, rng, Tmax);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<__half> q((size_t)H * D);
        for (auto& x : q) x = __float2half(nd(rng) * 1.5f);
        __half *dk = up(c.k), *dv = up(c.v), *dq = up(q), *o = up(std::vector<__half>((size_t)H * D));
        int8_t *dk8 = up(c.k8), *dv8 = up(c.v8);
        __half *dks = up(c.ks), *dvs = up(c.vs);
        int32_t* a = up(std::vector<int32_t>((size_t)H * D));
        int32_t* as = up(std::vector<int32_t>((size_t)H * D / 64));
        float* xs = up(std::vector<float>((size_t)H * D / 64));
        float* scr = up(std::vector<float>((size_t)dt1_scratch_floats(H, 32)));
        int* cnt = up(std::vector<int>((size_t)std::max(H, 64), 0));
        int64_t* ds = up(std::vector<int64_t>{1});
        for (int T : {1, 63, 64, 65, 300, 1000, 2049, 4100})
            for (int P : {1, 2, 3, 5, 7, 8, 16, 32})
                for (int gb : {0, 1, 2})
                    for (int mode = 0; mode < 3; ++mode) {  // fp16, KV8, KV8V
                        if (gb && GQ % gb) continue;
                        int64_t* dp = up(std::vector<int64_t>{T - 1});
                        const bool k8 = mode == 1, v8 = mode >= 1;
                        if (!launch_decode_attention_dt1_quant(dq, k8 ? (void*)dk8 : (void*)dk, v8 ? (void*)dv8 : (void*)dv, k8 ? dks : nullptr,
                                                               v8 ? dvs : nullptr, ds, dp, o, a, xs, as, 1, H, KVH, Tmax, D, 0.0883883f, 0, 0.f,
                                                               true, k8, v8, P, scr, cnt, 0, gb)) {  // every case is launchable
                            fprintf(stderr, "dumpout: H %d KVH %d T %d P %d gb %d mode %d not launched\n", H, KVH, T, P, gb, mode);
                            CK(cudaFree(dp));
                            fclose(f);
                            return 1;
                        }
                        CK(cudaDeviceSynchronize());
                        std::vector<__half> ho((size_t)H * D);
                        std::vector<int32_t> ha((size_t)H * D);
                        std::vector<float> hx((size_t)H * D / 64);
                        CK(cudaMemcpy(ho.data(), o, ho.size() * 2, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(ha.data(), a, ha.size() * 4, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(hx.data(), xs, hx.size() * 4, cudaMemcpyDeviceToHost));
                        fprintf(f, "H %d KVH %d T %d P %d gb %d mode %d\n", H, KVH, T, P, gb, mode);
                        fwrite(ho.data(), 2, ho.size(), f); fwrite(ha.data(), 4, ha.size(), f); fwrite(hx.data(), 4, hx.size(), f);
                        CK(cudaFree(dp));
                    }
        for (void* x : {(void*)dk, (void*)dv, (void*)dq, (void*)o, (void*)dk8, (void*)dv8, (void*)dks, (void*)dvs, (void*)a, (void*)as,
                        (void*)xs, (void*)scr, (void*)cnt, (void*)ds})
            CK(cudaFree(x));
    }
    return fclose(f) == 0 ? 0 : 2;
}

int main(int argc, char** argv) {
    if (argc >= 4 && !strcmp(argv[1], "bench")) return bench(atoi(argv[2]), atoi(argv[3]));
    if (argc >= 3 && !strcmp(argv[1], "dumpout")) return dumpout(argv[2]);
#ifdef CARTHAGE_DT1_PROBE
    if (argc >= 7 && !strcmp(argv[1], "probe")) return probe(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), argv[6]);
#endif
    std::mt19937 rng(1027);
    std::normal_distribution<float> nd(0.f, 1.f);
    int bad = 0, cases = 0, gb_cases = 0;
    double worst_ratio = 0;
    for (int mode = 0; mode < 3; ++mode)  // 0: fp16 cache, 1: KV8, 2: KV8V (fp16 K = the dequantised copy, INT8 V)
        // {24, 2} / {28, 2} / {32, 2}: groups of 12 / 14 / 16 split into GB = 6 / 7 / 8 (Codex A14 #2: several sub-groups)
        for (auto hk : std::vector<std::pair<int, int>>{{16, 8}, {16, 16}, {16, 4}, {12, 2}, {14, 2}, {16, 2}, {24, 2}, {28, 2}, {32, 2}}) {
            const int H = hk.first, KVH = hk.second, K = H * D;
            const bool q8 = mode > 0, k8 = mode == 1;
            const Cache c = make_cache(KVH, q8, rng);
            __half *dk = up(c.k), *dv = up(c.v);
            int8_t *dk8 = q8 ? up(c.k8) : nullptr, *dv8 = q8 ? up(c.v8) : nullptr;
            __half *dks = q8 ? up(c.ks) : nullptr, *dvs = q8 ? up(c.vs) : nullptr;
            for (int T : {64, 100, 1024, 1531, 4096}) {
                if (T > 1600 && hk.second != 8 && hk.second != 2) continue;  // keep the fp64 reference affordable
                for (float qs : {1.5f, 6.f}) {  // 6: peaky softmax
                    std::vector<__half> q((size_t)K);
                    for (auto& x : q) x = __float2half(nd(rng) * qs);
                    const float scale = 0.0883883f;
                    const auto ref = reference(c, k8, q8, q, H, T, scale);
                    double rmax = 0;
                    for (double x : ref) rmax = std::max(rmax, std::fabs(x));
                    __half* dq = up(q);
                    int64_t *ds = up(std::vector<int64_t>{1}), *dp = up(std::vector<int64_t>{T - 1});
                    __half* o = up(std::vector<__half>((size_t)K));
                    int32_t *a = up(std::vector<int32_t>((size_t)K)), *as = up(std::vector<int32_t>((size_t)K / 64));
                    float* xs = up(std::vector<float>((size_t)K / 64));
                    int32_t *a2 = up(std::vector<int32_t>((size_t)K)), *as2 = up(std::vector<int32_t>((size_t)K / 64));
                    float* xs2 = up(std::vector<float>((size_t)K / 64));
                    float* scr = up(std::vector<float>((size_t)dt1_scratch_floats(H, 16)));
                    int* cnt = up(std::vector<int>((size_t)H, 0));  // KVH x G / GB tickets, GB = 1 at most H
                    // the production kernel's error (fp16 cache; KV8: its fused kv8 kernel)
                    if (q8) launch_decode_attention_kv8_quant(dq, k8 ? (void*)dk8 : (void*)dk, dv8, k8 ? dks : nullptr, dvs, ds, dp, o, a, xs, as, 1, H, KVH, Tmax, D, scale, 0, 0.f, false, k8, 0);
                    else launch_decode_attention_kv1_quant(dq, dk, dv, ds, dp, o, a, xs, as, 1, H, KVH, Tmax, D, scale, 0, 0.f, false, 0);
                    CK(cudaDeviceSynchronize());
                    const double ep = max_err(down(o, (size_t)K), ref);
                    const double tol = std::max(2 * ep, rmax / 1024);
                    // the baseline split: the whole group when it is instantiated, else its largest instantiated divisor
                    const int GQ = H / KVH, gbase = GQ <= 8 && GQ != 3 && GQ != 5 ? GQ : GQ % 8 == 0 ? 8 : GQ % 7 == 0 ? 7 : 6;
                    for (int rot = 0; rot < 2; ++rot)
                        for (int P : {1, 4, 8, 16})
                            for (int rep = 0; rep < 2; ++rep) {
                                CK(cudaMemset(o, 0, (size_t)K * 2));
                                if (!launch_decode_attention_dt1_quant(dq, k8 ? (void*)dk8 : (void*)dk, q8 ? (void*)dv8 : (void*)dv, k8 ? dks : nullptr, dvs, ds, dp, o,
                                                                       a, xs, as, 1, H, KVH, Tmax, D, scale, 0, 0.f, rot, k8, q8, P, scr, cnt, 0,
                                                                       gbase == GQ ? 0 : gbase)) {
                                    printf("refused H %d KVH %d\n", H, KVH); return 1;
                                }
                                CK(cudaDeviceSynchronize());
                                const auto od = down(o, (size_t)K);
                                const double e = max_err(od, ref);
                                launch_quantize_per_token_rot(o, a2, xs2, as2, 1, K, rot, 0);
                                CK(cudaDeviceSynchronize());
                                const bool qsame = same(down(a, (size_t)K), down(a2, (size_t)K)) &&
                                                   same(down(xs, (size_t)K / 64), down(xs2, (size_t)K / 64)) &&
                                                   same(down(as, (size_t)K / 64), down(as2, (size_t)K / 64));
                                ++cases;
                                worst_ratio = std::max(worst_ratio, e / std::max(ep, 1e-12));
                                if (!(e <= tol) || !qsame) {
                                    printf("FAIL mode %d H %d KVH %d T %d qs %.1f rot %d P %d rep %d: err %.3g prod %.3g tol %.3g quant %s\n",
                                           mode, H, KVH, T, qs, rot, P, rep, e, ep, tol, qsame ? "same" : "DIFFERS");
                                    ++bad;
                                }
                                // N5 A14: every split of the GQA group over blocks (GB heads per block) is byte-identical
                                // to the whole group: the attention output and the fused quantiser's three outputs
                                const auto ha = down(a, (size_t)K), has = down(as, (size_t)K / 64);
                                const auto hxs = down(xs, (size_t)K / 64);
                                for (int gb : {1, 2, 4, 6, 7, 8}) {
                                    if (gb == gbase || gb > GQ || GQ % gb) continue;
                                    CK(cudaMemset(o, 0, (size_t)K * 2));
                                    launch_decode_attention_dt1_quant(dq, k8 ? (void*)dk8 : (void*)dk, q8 ? (void*)dv8 : (void*)dv, k8 ? dks : nullptr, dvs, ds, dp, o,
                                                                      a, xs, as, 1, H, KVH, Tmax, D, scale, 0, 0.f, rot, k8, q8, P, scr, cnt, 0, gb);
                                    CK(cudaDeviceSynchronize());
                                    ++gb_cases;
                                    if (!same(down(o, (size_t)K), od) || !same(down(a, (size_t)K), ha) ||
                                        !same(down(xs, (size_t)K / 64), hxs) || !same(down(as, (size_t)K / 64), has)) {
                                        printf("FAIL GB mode %d H %d KVH %d T %d qs %.1f rot %d P %d rep %d GB %d: differs from GB = %d\n",
                                               mode, H, KVH, T, qs, rot, P, rep, gb, gbase);
                                        ++bad;
                                    }
                                }
                            }
                    for (void* p : {(void*)dq, (void*)ds, (void*)dp, (void*)o, (void*)a, (void*)as, (void*)xs, (void*)a2,
                                    (void*)as2, (void*)xs2, (void*)scr, (void*)cnt}) CK(cudaFree(p));
                }
            }
            for (void* p : {(void*)dk, (void*)dv, (void*)dk8, (void*)dv8, (void*)dks, (void*)dvs}) if (p) CK(cudaFree(p));
        }
    printf("DT1 heads per block (GB < G) vs the whole group: %d cases compared bitwise\n", gb_cases);
    bad += rows_vs_one(rng);
    printf("DT1 vs fp64 reference: %d / %d cases outside tolerance (worst dt1 / production error ratio %.2f)\n", bad, cases,
           worst_ratio);
    return bad ? 1 : 0;
}
