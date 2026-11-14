// N5 G208 stage 1 (research/n5/plans/2026-11-11_g208_stage1_design.md I.2 / I.4 / I.5, R5): the DT1 family on the
// 7B's KV8V cache (fp16 K, int8 V, KV1 rows), G = 7 / KVH = 4, at the cap's positions. Tests first: written before the
// engine change, so each section prints one PASS / FAIL line and the sections that need the new code say so.
//   build/test_dt1_g208 rows      DT1R row r == the one-row DT1 at its (slot, pos), memcmp (design B.3, amendment 4):
//                                 (H, KVH) (28, 4), M 2..16, positions 0 / 63 / 64 / 65 / 1,023-1,025 / 10,239-10,241 /
//                                 13,695 (= Tmax - 1), slots 0 / 1 / 2 mixed and repeated, (PS, PL) (1, 3) / (1, 7) /
//                                 (1, 32), k8 false, v8 true, rot false, every launch twice (ticket reset)
//   build/test_dt1_g208 ref       family A (DT1 one row, DT1R) and family B (decode_attention_kv8 M = 1, M > 1) and
//                                 PA2_kv8 (81 contiguous rows crossing 10,240, all compared) vs an fp64 reference
//                                 over the exact cache values, at the boundary positions (0 / 63-65 too); yardstick:
//                                 the production kernel's error
//   build/test_dt1_g208 attn_only one-row DT1 with a = xs = asum = nullptr (the 7B's verify: its quantiser is its own,
//                                 G232) equals the fused launch's out, memcmp, P 1 / 3 / 7 (the P == 1 branch and the
//                                 merge branch), GB 0 / 7; the same launch captured in a CUDA graph equals eager
//                                 on each of 2 replays (oA poisoned before each, compared after each)
//   build/test_dt1_g208 mixed_null the C.3 contract: (a == nullptr) == (xs == nullptr) == (asum == nullptr), else the
//                                 launcher returns false (not launched). NEW in stage 1: run only once the launcher has
//                                 it (tests/test_bpts_kv8v_kernels.py checks the source first: a launch with xs null
//                                 and a set would write through a null pointer today)
// Exit status: 0 = every check of the section passed.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "engine_internal.h"

#undef CK
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
// exactly the vector's bytes (round 6 #1): no padding, so a write past the end is out of bounds for memcheck
template <class T> static T* up(const std::vector<T>& h) { T* p; CK(cudaMalloc(&p, h.size() * sizeof(T))); CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

constexpr int D = 128, NG = D / KV8_GROUP, NS = 3, H = 28, KVH = 4, G = H / KVH, K = H * D;
constexpr int Tmax = 13696;  // the design's expected cap (G.3): N - 1 = 13,695 is the last legal position
constexpr int MINPOS = 1024;  // C.5: dt1_parts' default (the dense engine's)
static const std::vector<int64_t> POS{0, 63, 64, 65, 1023, 1024, 1025, 10239, 10240, 10241, 13695};
static int kv1_col(int d) { return (d % 32) * (D / 32) + d / 32; }

struct Cache {  // KV8V: fp16 K rows and int8 V rows, both KV1-permuted; V scales per 32 stored elements
    std::vector<__half> k, vs;
    std::vector<int8_t> v8;
};

static Cache make_cache(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> code(-127, 127);
    Cache c;
    const size_t rows = (size_t)NS * KVH * Tmax;
    c.k.resize(rows * D); c.v8.resize(rows * D); c.vs.resize(rows * NG);
    for (auto& x : c.k) x = __float2half(nd(rng));
    for (auto& x : c.v8) x = (int8_t)code(rng);
    for (auto& x : c.vs) x = __float2half(0.02f + 0.01f * std::fabs(nd(rng)));
    return c;
}

struct Dev {
    __half *k, *vs;
    int8_t* v8;
    explicit Dev(const Cache& c) : k(up(c.k)), vs(up(c.vs)), v8(up(c.v8)) {}
    ~Dev() { cudaFree(k); cudaFree(vs); cudaFree(v8); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

// fp64 attention of one row (slot s, position p) over the exact cache values (V = code * scale in fp64); q natural,
// the cache stored KV1, the output natural - the contract every KV8V reader must meet (design A, "natural order")
static std::vector<double> reference(const Cache& c, const __half* q, int64_t s, int64_t p, float scale) {
    std::vector<double> out((size_t)K, 0.0), sc((size_t)p + 1);
    for (int h = 0; h < H; ++h) {
        const size_t rb = ((size_t)s * KVH + h / G) * Tmax;
        double mx = -1e300;
        for (int64_t t = 0; t <= p; ++t) {
            double dot = 0;
            for (int d = 0; d < D; ++d)
                dot += (double)__half2float(q[(size_t)h * D + d]) * (double)__half2float(c.k[(rb + t) * D + kv1_col(d)]);
            sc[t] = dot * scale;
            mx = std::max(mx, sc[t]);
        }
        double z = 0;
        for (int64_t t = 0; t <= p; ++t) { sc[t] = std::exp(sc[t] - mx); z += sc[t]; }
        for (int d = 0; d < D; ++d) {
            const int j = kv1_col(d);
            double o = 0;
            for (int64_t t = 0; t <= p; ++t)
                o += sc[t] * (double)c.v8[(rb + t) * D + j] * (double)__half2float(c.vs[(rb + t) * NG + j / KV8_GROUP]);
            out[(size_t)h * D + d] = o / z;
        }
    }
    return out;
}

// infinity when either value is non-finite: std::max(e, NaN) keeps e, so a NaN output would otherwise pass
static double max_err(const __half* o, const std::vector<double>& ref) {
    double e = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double y = (double)__half2float(o[i]);
        if (!std::isfinite(y) || !std::isfinite(ref[i])) return HUGE_VAL;
        e = std::max(e, std::fabs(y - ref[i]));
    }
    return e;
}

static double max_abs(const std::vector<double>& v) {
    double m = 0;
    for (double x : v) m = std::max(m, std::fabs(x));
    return m;
}

static int rows_vs_one() {
    std::mt19937 rng(208);
    std::normal_distribution<float> nd(0.f, 1.f);
    const Cache c = make_cache(rng);
    const Dev dc(c);
    const float scale = 1.f / std::sqrt((float)D);
    int bad = 0, cases = 0;
    std::vector<__half> q((size_t)DT1R_MAX_ROWS * K);
    for (auto& x : q) x = __float2half(nd(rng) * 3.f);
    __half* dq = up(q);
    __half* o = up(std::vector<__half>((size_t)DT1R_MAX_ROWS * K));
    __half* o1 = up(std::vector<__half>((size_t)K));
    int32_t *a = up(std::vector<int32_t>((size_t)K)), *as = up(std::vector<int32_t>((size_t)K / 64));
    float* xs = up(std::vector<float>((size_t)K / 64));
    for (auto pp : std::vector<std::pair<int, int>>{{1, 3}, {1, 7}, {1, 32}}) {
        const int PS = pp.first, PL = pp.second, PG = std::max(PS, PL);
        float* scr = up(std::vector<float>((size_t)DT1R_MAX_ROWS * dt1_scratch_floats(H, PG)));
        int* cnt = up(std::vector<int>((size_t)DT1R_MAX_ROWS * KVH, 0));
        for (int M = 2; M <= DT1R_MAX_ROWS; ++M) {
            std::vector<int64_t> sl(M), ps(M);
            for (int r = 0; r < M; ++r) {
                ps[r] = POS[(size_t)(r * 5 + M) % POS.size()];
                sl[r] = (r * M / 3 + r) % NS;  // mixed, and repeated within one launch for M > 3
            }
            int64_t *ds = up(sl), *dp = up(ps);
            for (int rep = 0; rep < 2; ++rep) {
                CK(cudaMemset(o, 0, (size_t)M * K * 2));
                if (!launch_decode_attention_dt1_rows(dq, dc.k, dc.v8, nullptr, dc.vs, ds, dp, o, M, H, KVH, Tmax, D, scale,
                                                      0, 0.f, false, false, true, PS, PL, MINPOS, scr, cnt, 0)) {
                    printf("FAIL DT1R refused M %d (H %d KVH %d)\n", M, H, KVH);
                    return 1;
                }
                CK(cudaDeviceSynchronize());
                const auto om = down(o, (size_t)M * K);
                for (int r = 0; r < M; ++r) {
                    const int P = ps[r] >= MINPOS ? PL : PS;  // design B.3: the host's one-row P
                    CK(cudaMemset(o1, 0, (size_t)K * 2));
                    if (!launch_decode_attention_dt1_quant(dq + (size_t)r * K, dc.k, dc.v8, nullptr, dc.vs, ds + r, dp + r,
                                                           o1, a, xs, as, 1, H, KVH, Tmax, D, scale, 0, 0.f, false, false,
                                                           true, P, scr, cnt, 0, 0, 0)) {
                        printf("FAIL DT1 refused P %d\n", P);
                        return 1;
                    }
                    CK(cudaDeviceSynchronize());
                    ++cases;
                    if (memcmp(down(o1, (size_t)K).data(), om.data() + (size_t)r * K, (size_t)K * 2)) {
                        printf("FAIL DT1R PS %d PL %d M %d rep %d row %d (slot %lld pos %lld)\n", PS, PL, M, rep, r,
                               (long long)sl[r], (long long)ps[r]);
                        ++bad;
                    }
                }
            }
            CK(cudaFree(ds));
            CK(cudaFree(dp));
        }
        CK(cudaFree(scr));
        CK(cudaFree(cnt));
    }
    for (void* p : {(void*)dq, (void*)o, (void*)o1, (void*)a, (void*)as, (void*)xs}) CK(cudaFree(p));
    printf("%s rows: DT1R (G 7, KVH 4, KV8V) vs one-row DT1: %d / %d rows differ\n", bad ? "FAIL" : "PASS", bad, cases);
    return bad ? 1 : 0;
}

static int ref_check() {
    std::mt19937 rng(2081);
    std::normal_distribution<float> nd(0.f, 1.f);
    const Cache c = make_cache(rng);
    const Dev dc(c);
    const float scale = 1.f / std::sqrt((float)D);
    int bad = 0, cases = 0;
    // decode rows: 4 consecutive positions of slot 1 ending at each boundary (a K3 verify), plus one-row decodes; the
    // batches ending at 4 / 64 / 65 / 66 hold positions 0 / 63 / 64 / 65 (the lower boundaries against fp64, not only
    // against each other)
    for (int64_t end : {(int64_t)4, (int64_t)64, (int64_t)65, (int64_t)66, (int64_t)1024, (int64_t)10240, (int64_t)10241,
                        (int64_t)10242, (int64_t)Tmax}) {
        const int M = 4;
        std::vector<int64_t> sl(M, 1), ps(M);
        for (int r = 0; r < M; ++r) ps[r] = end - M + r;
        std::vector<__half> q((size_t)M * K);
        for (auto& x : q) x = __float2half(nd(rng) * 3.f);
        __half* dq = up(q);
        int64_t *ds = up(sl), *dp = up(ps);
        __half *oA = up(std::vector<__half>((size_t)M * K)), *oB = up(std::vector<__half>((size_t)M * K));
        float* scr = up(std::vector<float>((size_t)DT1R_MAX_ROWS * dt1_scratch_floats(H, 7)));
        int* cnt = up(std::vector<int>((size_t)DT1R_MAX_ROWS * KVH, 0));
        const bool okA = launch_decode_attention_dt1_rows(dq, dc.k, dc.v8, nullptr, dc.vs, ds, dp, oA, M, H, KVH, Tmax, D,
                                                          scale, 0, 0.f, false, false, true, 1, 7, MINPOS, scr, cnt, 0);
        const bool okB = launch_decode_attention_kv8(dq, dc.k, dc.v8, nullptr, dc.vs, ds, dp, oB, M, H, KVH, Tmax, D, scale,
                                                     0, 0.f, false, 0);
        CK(cudaDeviceSynchronize());
        if (!okA || !okB) { printf("FAIL refused (DT1R %d, kv8 %d) at %lld\n", okA, okB, (long long)end); return 1; }
        const auto ra = down(oA, (size_t)M * K), rb = down(oB, (size_t)M * K);
        for (int r = 0; r < M; ++r) {
            const auto ref = reference(c, q.data() + (size_t)r * K, sl[r], ps[r], scale);
            const double eA = max_err(ra.data() + (size_t)r * K, ref), eB = max_err(rb.data() + (size_t)r * K, ref);
            const double tol = std::max(2 * eB, std::ldexp(max_abs(ref), -10));  // test_dt1_ref's yardstick
            ++cases;
            if (eA > tol || eB > std::ldexp(max_abs(ref), -8)) {
                printf("FAIL ref pos %lld: DT1R err %.3g, kv8 err %.3g, tol %.3g\n", (long long)ps[r], eA, eB, tol);
                ++bad;
            }
        }
        for (void* p : {(void*)dq, (void*)ds, (void*)dp, (void*)oA, (void*)oB, (void*)scr, (void*)cnt}) CK(cudaFree(p));
    }
    {  // PA2_kv8: one contiguous chunk of 81 rows of slot 2 crossing 10,240 (R1: prefill > 16 rows)
        const int M = 81;
        const int64_t p0 = 10200;
        std::vector<int64_t> sl(M, 2), ps(M);
        for (int r = 0; r < M; ++r) ps[r] = p0 + r;
        std::vector<__half> q((size_t)M * K);
        for (auto& x : q) x = __float2half(nd(rng) * 3.f);
        __half* dq = up(q);
        int64_t *ds = up(sl), *dp = up(ps);
        __half* o = up(std::vector<__half>((size_t)M * K));
        if (!launch_prefill_attention_pa2_kv8(dq, dc.k, dc.v8, nullptr, dc.vs, ds, dp, o, M, H, KVH, Tmax, D, scale, 0, 0.f,
                                              true, false, 0)) {
            printf("FAIL PA2_kv8 refused M %d\n", M);
            return 1;
        }
        CK(cudaDeviceSynchronize());
        const auto ro = down(o, (size_t)M * K);
        for (int r = 0; r < M; ++r) {  // every row: positions 10,200 .. 10,280 (10,239-10,241 among them)
            const auto ref = reference(c, q.data() + (size_t)r * K, sl[r], ps[r], scale);
            const double e = max_err(ro.data() + (size_t)r * K, ref);
            ++cases;
            if (e > std::ldexp(max_abs(ref), -8)) { printf("FAIL PA2_kv8 pos %lld err %.3g\n", (long long)ps[r], e); ++bad; }
        }
        for (void* p : {(void*)dq, (void*)ds, (void*)dp, (void*)o}) CK(cudaFree(p));
    }
    printf("%s ref: KV8V readers vs fp64 at the boundary positions: %d / %d rows fail\n", bad ? "FAIL" : "PASS", bad, cases);
    return bad ? 1 : 0;
}

static int attn_only() {
    std::mt19937 rng(2082);
    std::normal_distribution<float> nd(0.f, 1.f);
    const Cache c = make_cache(rng);
    const Dev dc(c);
    const float scale = 1.f / std::sqrt((float)D);
    int bad = 0, cases = 0;
    std::vector<__half> q((size_t)K);
    for (auto& x : q) x = __float2half(nd(rng) * 3.f);
    __half* dq = up(q);
    __half *oF = up(std::vector<__half>((size_t)K)), *oA = up(std::vector<__half>((size_t)K));
    int32_t *a = up(std::vector<int32_t>((size_t)K)), *as = up(std::vector<int32_t>((size_t)K / 64));
    float* xs = up(std::vector<float>((size_t)K / 64));
    float* scr = up(std::vector<float>((size_t)dt1_scratch_floats(H, 7)));
    int* cnt = up(std::vector<int>((size_t)KVH * G, 0));  // tickets: KVH x G / GB, GB = 1 at most
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    for (int64_t pos : {(int64_t)65, (int64_t)10240, (int64_t)(Tmax - 1)})
        for (int P : {1, 3, 7})
            for (int GB : {0, 7}) {
                int64_t *ds = up(std::vector<int64_t>{1}), *dp = up(std::vector<int64_t>{pos});
                CK(cudaMemset(oF, 0, (size_t)K * 2));
                CK(cudaMemset(oA, 0xff, (size_t)K * 2));
                const bool f = launch_decode_attention_dt1_quant(dq, dc.k, dc.v8, nullptr, dc.vs, ds, dp, oF, a, xs, as, 1, H,
                                                                 KVH, Tmax, D, scale, 0, 0.f, false, false, true, P, scr, cnt,
                                                                 st, GB, 0);
                const bool n = launch_decode_attention_dt1_quant(dq, dc.k, dc.v8, nullptr, dc.vs, ds, dp, oA, nullptr,
                                                                 nullptr, nullptr, 1, H, KVH, Tmax, D, scale, 0, 0.f, false,
                                                                 false, true, P, scr, cnt, st, GB, 0);
                CK(cudaStreamSynchronize(st));
                ++cases;
                const auto rf = down(oF, (size_t)K), ra = down(oA, (size_t)K);
                if (!f || !n || memcmp(rf.data(), ra.data(), (size_t)K * 2)) {
                    printf("FAIL attn_only pos %lld P %d GB %d (fused %d, attention-only %d)\n", (long long)pos, P, GB, f, n);
                    ++bad;
                }
                // the attention-only launch captured into a CUDA graph equals eager on each of two replays: oA is
                // poisoned before each replay and compared right after it (stale tickets would leave replay 2 a no-op)
                cudaGraph_t g;
                cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                const bool cap = launch_decode_attention_dt1_quant(dq, dc.k, dc.v8, nullptr, dc.vs, ds, dp, oA, nullptr,
                                                                   nullptr, nullptr, 1, H, KVH, Tmax, D, scale, 0, 0.f, false,
                                                                   false, true, P, scr, cnt, st, GB, 0);
                CK(cudaStreamEndCapture(st, &g));
                CK(cudaGraphInstantiate(&ge, g, 0));
                for (int replay = 1; replay <= 2; ++replay) {
                    CK(cudaMemsetAsync(oA, 0xff, (size_t)K * 2, st));
                    CK(cudaGraphLaunch(ge, st));
                    CK(cudaStreamSynchronize(st));
                    ++cases;
                    if (!cap || memcmp(down(oA, (size_t)K).data(), rf.data(), (size_t)K * 2)) {
                        printf("FAIL attn_only graph pos %lld P %d GB %d replay %d\n", (long long)pos, P, GB, replay);
                        ++bad;
                    }
                }
                CK(cudaGraphExecDestroy(ge));
                CK(cudaGraphDestroy(g));
                CK(cudaFree(ds));
                CK(cudaFree(dp));
            }
    CK(cudaStreamDestroy(st));
    for (void* p : {(void*)dq, (void*)oF, (void*)oA, (void*)a, (void*)as, (void*)xs, (void*)scr, (void*)cnt}) CK(cudaFree(p));
    printf("%s attn_only: attention-only DT1 vs fused, eager and graph: %d / %d cases differ\n", bad ? "FAIL" : "PASS", bad,
           cases);
    return bad ? 1 : 0;
}

static int mixed_null() {
    // valid buffers everywhere but one quantiser output: the contract says not launched (false), nothing written. Every
    // buffer the launcher could write (out, the quantiser outputs, scratch, tickets) holds a canary before each case and
    // must hold it byte for byte after the refusal and a device synchronize, case by case
    const std::vector<__half> z((size_t)NS * KVH * 64 * D);
    __half *dk = up(z), *dq = up(std::vector<__half>((size_t)K)), *o = up(std::vector<__half>((size_t)K));
    int8_t* dv = up(std::vector<int8_t>(z.size()));
    __half* dvs = up(std::vector<__half>(z.size() / KV8_GROUP));
    int64_t *ds = up(std::vector<int64_t>{0}), *dp = up(std::vector<int64_t>{3});
    int32_t *a = up(std::vector<int32_t>((size_t)K)), *as = up(std::vector<int32_t>((size_t)K / 64));
    float* xs = up(std::vector<float>((size_t)K / 64));
    float* scr = up(std::vector<float>((size_t)dt1_scratch_floats(H, 3)));
    int* cnt = up(std::vector<int>((size_t)KVH * G, 0));
    struct Buf { void* p; size_t n; const char* name; };
    const Buf bufs[] = {{o, (size_t)K * 2, "out"},
                        {a, (size_t)K * 4, "a"},
                        {xs, (size_t)K / 64 * 4, "xs"},
                        {as, (size_t)K / 64 * 4, "asum"},
                        {scr, (size_t)dt1_scratch_floats(H, 3) * 4, "scratch"},
                        {cnt, (size_t)KVH * G * 4, "tickets"}};
    int bad = 0;
    struct Case { int32_t* a; float* xs; int32_t* as; const char* name; };
    // every tuple that breaks (a == nullptr) == (xs == nullptr) == (asum == nullptr): the 6 mixed ones
    for (const Case& cs : {Case{a, nullptr, as, "xs null"}, Case{nullptr, xs, as, "a null"}, Case{a, xs, nullptr, "asum null"},
                           Case{nullptr, nullptr, as, "a, xs null"}, Case{a, nullptr, nullptr, "xs, asum null"},
                           Case{nullptr, xs, nullptr, "a, asum null"}}) {
        for (const Buf& b : bufs) CK(cudaMemset(b.p, 0xA5, b.n));
        CK(cudaDeviceSynchronize());
        if (launch_decode_attention_dt1_quant(dq, dk, dv, nullptr, dvs, ds, dp, o, cs.a, cs.xs, cs.as, 1, H, KVH, 64, D, 0.1f,
                                              0, 0.f, false, false, true, 3, scr, cnt, 0, 0, 0)) {
            printf("FAIL mixed_null: %s accepted\n", cs.name);
            ++bad;
        }
        CK(cudaDeviceSynchronize());
        for (const Buf& b : bufs) {
            const auto h = down((const unsigned char*)b.p, b.n);
            if (std::any_of(h.begin(), h.end(), [](unsigned char x) { return x != 0xA5; })) {
                printf("FAIL mixed_null: %s wrote %s (the canary changed)\n", cs.name, b.name);
                ++bad;
            }
        }
    }
    for (void* p : {(void*)dk, (void*)dq, (void*)o, (void*)dv, (void*)dvs, (void*)ds, (void*)dp, (void*)a, (void*)as,
                    (void*)xs, (void*)scr, (void*)cnt})
        CK(cudaFree(p));
    printf("%s mixed_null: %d failures over 6 mixed-null launches (accepted, or a canary written)\n", bad ? "FAIL" : "PASS",
           bad);
    return bad ? 1 : 0;
}

int main(int argc, char** argv) {
    const std::string s = argc > 1 ? argv[1] : "";
    if (s == "rows") return rows_vs_one();
    if (s == "ref") return ref_check();
    if (s == "attn_only") return attn_only();
    if (s == "mixed_null") return mixed_null();
    fprintf(stderr, "usage: test_dt1_g208 rows|ref|attn_only|mixed_null\n");
    return 2;
}
