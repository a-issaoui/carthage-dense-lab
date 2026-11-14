// PA2 reference test (kernels/carthage_prefill_flash.cu). PA2 is tier 2: it is NOT byte-identical to PA1, so it is
// checked (1) against an fp64 CPU attention with an absolute-error bound that PA1 itself must also meet, and
// (2) for its exactness contract: a row's output bytes depend only on its position and the cache, not on the chunk it
// was computed in (prompt-reuse / chunk independence), and repeated launches are byte-identical.
// Shapes: GQA G = 1, 2, 4; head_dim 64 / 128; plain and KV1 cache layouts; softcap; prompt offsets > 0.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(2); } } while (0)

bool launch_prefill_attention_pa2(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                  const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                                  int window, float softcap, bool kv1, bool contiguous, cudaStream_t st);
bool launch_prefill_attention(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                              const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                              int window, float softcap, cudaStream_t st);
bool launch_prefill_attention_kv1(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                  const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                                  int window, float softcap, cudaStream_t st);

template <class T> static T* dev(const std::vector<T>& h) {
    T* d; CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d;
}

struct Case { int H, KVH, D, M, p0, T; bool kv1; float softcap; float ksd = 0.f; };  // ksd: the keys' sd (0 = 1.5)

// rms[0] / rms[1]: this case's RMS error vs fp64 of PA2 / PA1 (N5 G333: the max alone sits on fp16's output rounding)
static int run(std::mt19937& rng, const Case& c, double* worst_pa2, double* worst_pa1, double* rms) {
    const int NS = 2, slotv = 1, Tmax = c.T, D = c.D, EPL = D / 32;
    const float scale = 1.f / std::sqrt((float)D);
    std::normal_distribution<float> nd(0.f, 1.f);
    // logical caches (fp16-rounded) and their stored layout
    std::vector<__half> kc((size_t)NS * c.KVH * Tmax * D), vc(kc.size());
    std::vector<float> kl(kc.size()), vl(kc.size());
    for (size_t i = 0; i < kc.size(); ++i) {
        kl[i] = __half2float(__float2half(nd(rng) * (c.ksd > 0 ? c.ksd : 1.5f)));
        vl[i] = __half2float(__float2half(nd(rng)));
    }
    for (size_t r = 0; r < kc.size() / D; ++r)
        for (int d = 0; d < D; ++d) {
            const int j = c.kv1 ? (d % 32) * EPL + d / 32 : d;  // KV1: dim d stored at (d % 32) * EPL + d / 32
            kc[r * D + j] = __float2half(kl[r * D + d]);
            vc[r * D + j] = __float2half(vl[r * D + d]);
        }
    std::vector<__half> q((size_t)c.M * c.H * D);
    std::vector<float> ql(q.size());
    for (size_t i = 0; i < q.size(); ++i) { q[i] = __float2half(nd(rng)); ql[i] = __half2float(q[i]); }
    std::vector<int64_t> slot(c.M, slotv), pos(c.M);
    for (int i = 0; i < c.M; ++i) pos[i] = c.p0 + i;

    __half *dq = dev(q), *dk = dev(kc), *dv = dev(vc);
    int64_t *ds = dev(slot), *dp = dev(pos);
    __half *o2, *o1;
    CK(cudaMalloc(&o2, q.size() * 2)); CK(cudaMalloc(&o1, q.size() * 2));
    CK(cudaMemset(o2, 0xff, q.size() * 2));
    int bad = 0;
    if (!launch_prefill_attention_pa2(dq, dk, dv, ds, dp, o2, c.M, c.H, c.KVH, Tmax, D, scale, 0, c.softcap, c.kv1, true, 0)) {
        printf("  PA2 refused a supported shape\n");
        return 1;
    }
    (c.kv1 ? launch_prefill_attention_kv1 : launch_prefill_attention)(dq, dk, dv, ds, dp, o1, c.M, c.H, c.KVH, Tmax, D,
                                                                        scale, 0, c.softcap, 0);
    CK(cudaDeviceSynchronize());
    std::vector<__half> h2(q.size()), h1(q.size());
    CK(cudaMemcpy(h2.data(), o2, q.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h1.data(), o1, q.size() * 2, cudaMemcpyDeviceToHost));

    // fp64 reference
    const int G = c.H / c.KVH;
    double e2 = 0, e1 = 0, q2 = 0, q1 = 0;
    for (int i = 0; i < c.M; ++i)
        for (int h = 0; h < c.H; ++h) {
            const int kvh = h / G;
            const size_t base = ((size_t)slotv * c.KVH + kvh) * Tmax * D;
            const int T = (int)pos[i] + 1;
            std::vector<double> s(T);
            double mx = -1e300;
            for (int t = 0; t < T; ++t) {
                double x = 0;
                for (int d = 0; d < D; ++d) x += (double)ql[((size_t)i * c.H + h) * D + d] * scale * kl[base + (size_t)t * D + d];
                if (c.softcap > 0) x = c.softcap * std::tanh(x / c.softcap);
                s[t] = x; mx = std::max(mx, x);
            }
            double z = 0;
            for (int t = 0; t < T; ++t) { s[t] = std::exp(s[t] - mx); z += s[t]; }
            for (int d = 0; d < D; ++d) {
                double o = 0;
                for (int t = 0; t < T; ++t) o += s[t] * vl[base + (size_t)t * D + d];
                o /= z;
                const size_t idx = ((size_t)i * c.H + h) * D + d;
                const double a2 = std::fabs(__half2float(h2[idx]) - o), a1 = std::fabs(__half2float(h1[idx]) - o);
                if (!(a2 == a2) || a2 > 4e-3) { if (bad < 3) printf("  PA2 row %d head %d dim %d: %g vs %g\n", i, h, d, __half2float(h2[idx]), o); ++bad; }
                e2 = std::max(e2, a2); e1 = std::max(e1, a1);
                q2 += a2 * a2; q1 += a1 * a1;
            }
        }
    *worst_pa2 = std::max(*worst_pa2, e2);
    *worst_pa1 = std::max(*worst_pa1, e1);
    rms[0] = std::sqrt(q2 / q.size()); rms[1] = std::sqrt(q1 / q.size());

    // repeat launch: byte-identical
    std::vector<__half> h3(q.size());
    launch_prefill_attention_pa2(dq, dk, dv, ds, dp, o1, c.M, c.H, c.KVH, Tmax, D, scale, 0, c.softcap, c.kv1, true, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h3.data(), o1, q.size() * 2, cudaMemcpyDeviceToHost));
    if (memcmp(h2.data(), h3.data(), q.size() * 2)) { printf("  PA2 repeat launch differs\n"); ++bad; }

    // chunk independence: rows [0, cut) and [cut, M) as two passes give the same bytes as one pass
    const int cut = c.M / 2 + 3;
    if (cut > 16 && c.M - cut > 16) {
        CK(cudaMemset(o1, 0, q.size() * 2));
        launch_prefill_attention_pa2(dq, dk, dv, ds, dp, o1, cut, c.H, c.KVH, Tmax, D, scale, 0, c.softcap, c.kv1, true, 0);
        launch_prefill_attention_pa2(dq + (size_t)cut * c.H * D, dk, dv, ds + cut, dp + cut, o1 + (size_t)cut * c.H * D,
                                     c.M - cut, c.H, c.KVH, Tmax, D, scale, 0, c.softcap, c.kv1, true, 0);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h3.data(), o1, q.size() * 2, cudaMemcpyDeviceToHost));
        if (memcmp(h2.data(), h3.data(), q.size() * 2)) { printf("  PA2 output depends on the chunking\n"); ++bad; }
    }
    // refusals: windows, non-contiguous rows, short passes
    if (launch_prefill_attention_pa2(dq, dk, dv, ds, dp, o1, c.M, c.H, c.KVH, Tmax, D, scale, 8, 0.f, c.kv1, true, 0) ||
        launch_prefill_attention_pa2(dq, dk, dv, ds, dp, o1, c.M, c.H, c.KVH, Tmax, D, scale, 0, 0.f, c.kv1, false, 0) ||
        launch_prefill_attention_pa2(dq, dk, dv, ds, dp, o1, 16, c.H, c.KVH, Tmax, D, scale, 0, 0.f, c.kv1, true, 0)) {
        printf("  PA2 accepted an unsupported launch\n"); ++bad;
    }
    for (void* p : {(void*)dq, (void*)dk, (void*)dv, (void*)ds, (void*)dp, (void*)o1, (void*)o2}) cudaFree(p);
    return bad;
}

// N5 G274: the 7B's fp16 prefill (H 28, KVH 4, G 7, D 128, plain layout: launch_rope_kv): S 17 / 63 / 64 / 65, ragged
// last key tiles, chunks ending at Tmax (= the engine's max_len). `bpts` runs only these (the compute-sanitizer smoke).
static const Case kBpts[] = {
    {28, 4, 128, 17, 0, 64, false, 0.f},     // the smallest PA2 chunk, first rows
    {28, 4, 128, 63, 100, 256, false, 0.f},  // ragged last key tile
    {28, 4, 128, 64, 192, 256, false, 0.f},  // ends at Tmax on a tile boundary
    {28, 4, 128, 65, 37, 160, false, 0.f},   // one row past a 64-row tile, ragged
    {28, 4, 128, 17, 239, 256, false, 0.f},  // a 17-row chunk ending at Tmax
    {28, 4, 128, 65, 191, 256, false, 0.f},  // a 65-row chunk ending at Tmax
};

// N5 G333 (plans/2026-11-13_g333_reassociation_gate.md R1): `oracle` adds long key lengths (the fp16 cap's last tile)
// and peaked scores (key sd x4: a few keys carry the weight) at the 7B shape and reports PA2's RMS error against
// PA1's; a ratio above 1.10 on any case fails. Kept out of `bpts` (the sanitizer smoke: 10k keys under memcheck).
static const Case kOracle[] = {
    {28, 4, 128, 64, 10176, 10240, false, 0.f},     // the last 64 rows of a 10,240-row cache
    {28, 4, 128, 64, 4032, 4096, false, 0.f},       // mid length
    {28, 4, 128, 65, 191, 256, false, 0.f, 6.f},    // peaked, short
    {28, 4, 128, 64, 10176, 10240, false, 0.f, 6.f},  // peaked, long
};

int main(int argc, char** argv) {
    std::mt19937 rng(20261025);
    const bool oracle = argc > 1 && !strcmp(argv[1], "oracle");
    const bool bpts_only = oracle || (argc > 1 && !strcmp(argv[1], "bpts"));
    const Case cases[] = {
        {16, 8, 128, 64, 0, 64, true, 0.f},     // Qwen3-0.6B shape, first chunk
        {16, 8, 128, 77, 150, 240, true, 0.f},  // later chunk, ragged rows, K tile boundary crossings
        {16, 8, 128, 40, 0, 64, false, 0.f},    // plain layout
        {8, 8, 64, 50, 13, 80, true, 0.f},      // G = 1, D = 64
        {16, 4, 64, 33, 31, 70, false, 0.f},    // G = 4
        {16, 8, 128, 48, 5, 60, true, 30.f},    // softcap
        {12, 2, 128, 77, 150, 240, true, 0.f},  // N1: G = 6 does not divide 64 (Qwen2.5-1.5B), padding vectors
        {12, 2, 128, 40, 0, 64, false, 0.f},    // G = 6, plain layout
        {14, 2, 64, 45, 70, 130, true, 0.f},    // G = 7, D = 64
    };
    int bad = 0, n = 0;
    double w2 = 0, w1 = 0;
    std::vector<Case> all(kBpts, kBpts + sizeof kBpts / sizeof kBpts[0]);
    if (!bpts_only) all.insert(all.begin(), cases, cases + sizeof cases / sizeof cases[0]);
    if (oracle) all.insert(all.end(), kOracle, kOracle + sizeof kOracle / sizeof kOracle[0]);
    for (const Case& c : all) {
        double rms[2] = {0, 0};
        int b = run(rng, c, &w2, &w1, rms);
        if (oracle && !(rms[0] <= 1.10 * rms[1])) { printf("  PA2's RMS error is above 1.10 x PA1's\n"); ++b; }
        printf("  rms error vs fp64: PA2 %.4g, PA1 %.4g (x%.3f), key sd %g\n", rms[0], rms[1],
               rms[1] > 0 ? rms[0] / rms[1] : 0.0, c.ksd > 0 ? c.ksd : 1.5f);
        printf("case H %d KVH %d D %d M %d p0 %d %s softcap %g: %s\n", c.H, c.KVH, c.D, c.M, c.p0, c.kv1 ? "kv1" : "plain",
               c.softcap, b ? "FAIL" : "ok");
        bad += b > 0; ++n;
    }
    printf("max |error| vs fp64: PA2 %.3g, PA1 %.3g\n", w2, w1);
    printf("PA2 prefill attention: %d / %d cases fail\n", bad, n);
    return bad ? 1 : 0;
}
