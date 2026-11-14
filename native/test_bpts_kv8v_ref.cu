// N5 G208 stage 1, tests first (research/n5/plans/2026-11-11_g208_stage1_design.md I.1 / I.3; tests_first.md): the
// 7B's KV8V cache writers and draft readers at the kernel level. Needs the stage-1 code (native/kv_layout.h, the PERM
// ring writers, the KV8V draft attention variants); not in `make tests` until it lands.
//   build/test_bpts_kv8v_ref write   T-W: launch_rope_kv8 (k8 false, qn = kn = nullptr) into KvLayout slabs filled with
//                                    0xA5 writes rows (layer 0 / L-1, every slot, pos 0 / N-1, every head): the fp16 K
//                                    row is the host RoPE oracle's natural row KV1-permuted, the V codes / scales are
//                                    the CPU quantiser's (every scale group), q is the oracle's q; every other byte is
//                                    0xA5
//   build/test_bpts_kv8v_ref ring    T-RING: rope_kv_ring(_rows), destinations poisoned 0xA5A5: the non-PERM ring and q
//                                    equal a host RoPE + address oracle, then PERM ring = the KV1 permutation of the
//                                    non-PERM ring, byte for byte, q unchanged; positions wrapping the 64-row ring
//                                    twice, 3 slots; checked after every launch
//   build/test_bpts_kv8v_ref draft   T-DRAFT: draft_attention_gqa (+ merge) and draft_attention_rows, KV8V variants
//                                    (main rows t < split: fp16 K + int8 V, KV1; ring rows split <= t <= pos: fp16 KV1)
//                                    vs a CPU fp64 natural-order reference: |out - ref| <= 1e-3 + 2e-3 |ref|; the
//                                    identity-V check (every V row = (d - 64) / 64, natural) catches a permuted output
// Exit status 0 = every check of the section passed.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "engine_internal.h"
#include "kv_layout.h"

// native/bpts.cu (declared the same way in engine_bpts.cu). Stage 1, design C.1: PERM = KV1 store index, same values
void launch_rope_kv_ring(const __half* qp, const __half* kp, const __half* vp, const __half* cosT, const __half* sinT,
                         const int64_t* pos, __half* qo, __half* kr, __half* vr, int H, int KVH, int D, int R,
                         cudaStream_t st, bool perm);
void launch_rope_kv_ring_rows(const __half* qp, const __half* kp, const __half* vp, const __half* cosT,
                              const __half* sinT, const int64_t* pos, const int64_t* slot, __half* qo, __half* kr,
                              __half* vr, int M, int H, int KVH, int D, int R, cudaStream_t st, bool perm);
// design C.2: main rows from the KV8V cache (k: fp16 KV1 rows, v8: int8 KV1 rows, vs: their scales; the slot's base
// pointers for gqa, the cache base for rows), ring rows from the fp16 KV1 ring; outputs natural
bool launch_draft_attention_gqa_kv8v(const __half* q, const __half* k, const int8_t* v8, const __half* vs,
                                     const __half* kr, const __half* vr, const int64_t* pos, const int64_t* split,
                                     float* part, __half* out, int H, int KVH, int Tmax, int R, int D, float scale,
                                     cudaStream_t st);
bool launch_draft_attention_rows_kv8v(const __half* q, const __half* k, const int8_t* v8, const __half* vs,
                                      const __half* kr, const __half* vr, const int64_t* pos, const int64_t* split,
                                      const int64_t* slot, __half* out, int M, int H, int KVH, int Tmax, int R, int D,
                                      float scale, cudaStream_t st);
int draft_split_parts(int Tmax, int CH);
int draft_split_chunk();

#undef CK
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
// exactly the vector's bytes (round 6 #1): no padding, so a write past the end is out of bounds for memcheck
template <class T> static T* up(const std::vector<T>& h) { T* p; CK(cudaMalloc(&p, h.size() * sizeof(T))); CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
static uint16_t bits(__half h) { uint16_t b; memcpy(&b, &h, 2); return b; }

constexpr int RING = 64, N = 13696;  // the draft ring (engine_bpts.cu RING); the design's expected cap
static int host_col(int d, int D) { return (d % 32) * (D / 32) + d / 32; }
static int host_dim(int j, int D) { return (j % (D / 32)) * 32 + j / (D / 32); }

// quant_vals_warp's arithmetic (kernels/carthage_kv8.cuh) on one natural row: stored codes + per-group fp16 scales
static void quant_row(const float* x, int D, int8_t* codes, __half* sc) {
    for (int g = 0; g < D / KV8_GROUP; ++g) {
        float m = 0.f;
        for (int j = g * KV8_GROUP; j < (g + 1) * KV8_GROUP; ++j) m = std::max(m, std::fabs(x[host_dim(j, D)]));
        const __half sh = __float2half(m / 127.f);
        const float s = __half2float(sh);
        sc[g] = sh;
        for (int j = g * KV8_GROUP; j < (g + 1) * KV8_GROUP; ++j)
            codes[j] = (int8_t)(s > 0.f ? std::max(-127, std::min(127, (int)std::nearbyint(x[host_dim(j, D)] / s))) : 0);
    }
}

static std::vector<__half> rope_table(int rows, int D, bool sine) {
    std::vector<__half> t((size_t)rows * D);
    for (int p = 0; p < rows; ++p)
        for (int d = 0; d < D; ++d) {
            const double a = p * std::pow(1e6, -2.0 * (d % (D / 2)) / D);
            t[(size_t)p * D + d] = __float2half((float)(sine ? std::sin(a) : std::cos(a)));
        }
    return t;
}

// The host RoPE oracle: rope_kv_body / rope_kv_ring(_rows)'s arithmetic (native/ops.cu, native/bpts.cu: fp16 rounding
// after each product and the sum, rot = [-x[d + D/2], x[d - D/2]]). The writers are checked against it, never against
// another production launcher (a formula or position bug they shared would cancel out)
static __half host_rope(const __half* src, int d, int D, const __half* cr, const __half* sr) {
    const int half = D / 2;
    const float x = __half2float(src[d]), rot = d < half ? -__half2float(src[d + half]) : __half2float(src[d - half]);
    const float a = __half2float(__float2half(x * __half2float(cr[d])));
    const float b = __half2float(__float2half(rot * __half2float(sr[d])));
    return __float2half(a + b);
}

static int write_test() {
    const int L = 3, S = 3, KVH = 4, H = 28, D = 128, NG = D / KV8_GROUP;
    const carthage::KvLayout lay = carthage::KvLayout::make(L, S, KVH, N, D);
    std::mt19937 rng(2083);
    std::normal_distribution<float> nd(0.f, 1.f);
    __half* ks;
    int8_t* vs8;
    __half* ss;
    CK(cudaMalloc(&ks, lay.layer_kv() * L * 2)); CK(cudaMalloc(&vs8, lay.layer_kv() * L)); CK(cudaMalloc(&ss, lay.layer_s() * L * 2));
    CK(cudaMemset(ks, 0xA5, lay.layer_kv() * L * 2)); CK(cudaMemset(vs8, 0xA5, lay.layer_kv() * L)); CK(cudaMemset(ss, 0xA5, lay.layer_s() * L * 2));
    const auto ct = rope_table(N, D, false), st = rope_table(N, D, true);
    __half *dct = up(ct), *dst = up(st);
    std::vector<int64_t> sl, ps;  // every slot at the first and the last legal position
    for (int s = 0; s < S; ++s) for (int64_t p : {(int64_t)0, (int64_t)N - 1}) { sl.push_back(s); ps.push_back(p); }
    const int R = (int)sl.size();
    std::vector<__half> qp((size_t)R * H * D), kp((size_t)R * KVH * D), vp((size_t)R * KVH * D);
    for (auto* v : {&qp, &kp, &vp}) for (auto& x : *v) x = __float2half(nd(rng));
    __half *dqp = up(qp), *dkp = up(kp), *dvp = up(vp), *qo8 = up(qp);
    int64_t *dsl = up(sl), *dps = up(ps);
    // the reference, on the host: q and the natural K row of every (row, head) by host_rope at the row's position
    std::vector<__half> hq(qp.size()), hkn(kp.size());
    for (int r = 0; r < R; ++r) {
        const __half *cr = ct.data() + ps[r] * D, *sr = st.data() + ps[r] * D;
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < D; ++d) hq[((size_t)r * H + h) * D + d] = host_rope(qp.data() + ((size_t)r * H + h) * D, d, D, cr, sr);
        for (int h = 0; h < KVH; ++h)
            for (int d = 0; d < D; ++d) hkn[((size_t)r * KVH + h) * D + d] = host_rope(kp.data() + ((size_t)r * KVH + h) * D, d, D, cr, sr);
    }
    int bad = 0;
    for (int li : {0, L - 1}) {
        launch_rope_kv8(dqp, dkp, dvp, nullptr, nullptr, 0.f, dct, dst, dsl, dps, qo8, ks + lay.layer_kv() * li,
                        vs8 + lay.layer_kv() * li, nullptr, ss + lay.layer_s() * li, R, H, KVH, D, N, false, 0);
        CK(cudaDeviceSynchronize());
    }
    const auto hk = down(ks, lay.layer_kv() * L), hs = down(ss, lay.layer_s() * L), hq8 = down(qo8, qp.size());
    const auto hv = down(vs8, lay.layer_kv() * L);
    if (memcmp(hq8.data(), hq.data(), hq.size() * 2)) { printf("FAIL write: q differs from the host RoPE oracle\n"); ++bad; }
    std::vector<unsigned char> kw(hk.size(), 0), vw(hv.size(), 0), sw(hs.size(), 0);  // the bytes the writer owns
    for (int li : {0, L - 1})
        for (int r = 0; r < R; ++r)
            for (int h = 0; h < KVH; ++h) {
                const int s = (int)sl[r];
                const int64_t p = ps[r];
                const __half* nat = hkn.data() + ((size_t)r * KVH + h) * D;  // host_rope's natural row
                std::vector<float> x(D);
                for (int d = 0; d < D; ++d) x[d] = __half2float(vp[((size_t)r * KVH + h) * D + d]);
                std::vector<int8_t> codes(D);
                std::vector<__half> sc(NG);
                quant_row(x.data(), D, codes.data(), sc.data());
                for (int d = 0; d < D; ++d) {
                    const size_t o = lay.k_off(li, s, h, p, host_col(d, D));
                    kw[o] = vw[o] = 1;
                    if (bits(hk[o]) != bits(nat[d])) { ++bad; if (bad < 5) printf("FAIL write: K li %d s %d h %d p %lld d %d\n", li, s, h, (long long)p, d); }
                }
                for (int j = 0; j < D; ++j)
                    if (hv[lay.v_off(li, s, h, p, j)] != codes[j]) { ++bad; if (bad < 5) printf("FAIL write: V code li %d s %d h %d p %lld j %d\n", li, s, h, (long long)p, j); }
                for (int g = 0; g < NG; ++g) {  // every scale group is compared, and only compared groups are owned
                    const size_t o = lay.s_off(li, s, h, p, g);
                    sw[o] = 1;
                    if (bits(hs[o]) != bits(sc[g])) { ++bad; printf("FAIL write: scale li %d s %d h %d p %lld g %d\n", li, s, h, (long long)p, g); }
                }
            }
    size_t stray = 0;  // canary: nothing outside the written rows changed
    for (size_t i = 0; i < hk.size(); ++i) stray += !kw[i] && bits(hk[i]) != 0xA5A5;
    for (size_t i = 0; i < hv.size(); ++i) stray += !vw[i] && (uint8_t)hv[i] != 0xA5;
    for (size_t i = 0; i < hs.size(); ++i) stray += !sw[i] && bits(hs[i]) != 0xA5A5;
    if (stray) { printf("FAIL write: %zu bytes outside the written rows changed\n", stray); ++bad; }
    for (void* p : {(void*)ks, (void*)vs8, (void*)ss, (void*)dct, (void*)dst, (void*)dqp, (void*)dkp, (void*)dvp, (void*)qo8,
                    (void*)dsl, (void*)dps})
        CK(cudaFree(p));
    printf("%s write: %d checks failed\n", bad ? "FAIL" : "PASS", bad);
    return bad ? 1 : 0;
}

// rope_kv_ring(_rows)'s addressing on the host: ring row ((slot * KVH + h) * R + p % R), natural order; the oracle the
// non-PERM path is checked against before the PERM path is checked as its permutation
static void host_ring(const std::vector<__half>& qp, const std::vector<__half>& kp, const std::vector<__half>& vp,
                      const std::vector<__half>& ct, const std::vector<__half>& st, const std::vector<int64_t>& slots,
                      const std::vector<int64_t>& poss, int H, int KVH, int D, std::vector<__half>& q,
                      std::vector<__half>& kr, std::vector<__half>& vr) {
    for (size_t r = 0; r < poss.size(); ++r) {
        const int64_t p = poss[r];
        const __half *cr = ct.data() + p * D, *sr = st.data() + p * D;
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < D; ++d) q[(r * H + h) * D + d] = host_rope(qp.data() + (r * H + h) * D, d, D, cr, sr);
        for (int h = 0; h < KVH; ++h) {
            const size_t ro = (((size_t)slots[r] * KVH + h) * RING + (size_t)(p % RING)) * D;
            for (int d = 0; d < D; ++d) {
                kr[ro + d] = host_rope(kp.data() + (r * KVH + h) * D, d, D, cr, sr);
                vr[ro + d] = vp[(r * KVH + h) * D + d];
            }
        }
    }
}

static int ring_test() {
    const int H = 28, KVH = 4, D = 128, S = 3;
    std::mt19937 rng(2084);
    std::normal_distribution<float> nd(0.f, 1.f);
    const auto ct = rope_table(N, D, false), st = rope_table(N, D, true);
    __half *dct = up(ct), *dst = up(st);
    const size_t ringn = (size_t)S * KVH * RING * D;
    // every destination poisoned (0xA5A5): a launcher that writes nothing, or writes the wrong row, differs from the
    // oracle, which starts from the same poison
    const std::vector<__half> poison(ringn, __ushort_as_half((unsigned short)0xA5A5));
    __half *kA = up(poison), *vA = up(poison), *kB = up(poison), *vB = up(poison);
    std::vector<__half> hk = poison, hv = poison;  // the host oracle of the non-PERM ring
    const int M = 3;
    std::vector<__half> qp((size_t)M * H * D), kp((size_t)M * KVH * D), vp((size_t)M * KVH * D), hq((size_t)M * H * D);
    const std::vector<__half> qpoison(qp.size(), __ushort_as_half((unsigned short)0xA5A5));
    __half *qoA = up(qpoison), *qoB = up(qpoison);
    int bad = 0, cases = 0;
    auto check = [&](const char* what, int64_t p, size_t qn) {
        const auto a = down(kA, ringn), b = down(kB, ringn), va = down(vA, ringn), vb = down(vB, ringn);
        const auto qa = down(qoA, qn), qb = down(qoB, qn);
        // 1. the non-PERM path equals the host RoPE + address oracle, byte for byte (K, V, q)
        for (size_t i = 0; i < ringn; ++i)
            if (bits(a[i]) != bits(hk[i]) || bits(va[i]) != bits(hv[i])) {
                ++bad;
                printf("FAIL ring %s pos %lld: non-PERM ring elem %zu vs the host oracle\n", what, (long long)p, i);
                return;
            }
        for (size_t i = 0; i < qn; ++i)
            if (bits(qa[i]) != bits(hq[i])) { ++bad; printf("FAIL ring %s pos %lld: q elem %zu vs the host oracle\n", what, (long long)p, i); return; }
        // 2. the PERM path is its KV1 permutation (the poison is permutation-invariant), q unchanged
        for (size_t row = 0; row < ringn / D; ++row)
            for (int d = 0; d < D; ++d)
                if (bits(b[row * D + host_col(d, D)]) != bits(a[row * D + d]) || bits(vb[row * D + host_col(d, D)]) != bits(va[row * D + d])) {
                    ++bad;
                    printf("FAIL ring %s pos %lld row %zu d %d: PERM is not the KV1 permutation\n", what, (long long)p, row, d);
                    return;
                }
        if (memcmp(qa.data(), qb.data(), qn * 2)) { ++bad; printf("FAIL ring %s pos %lld: PERM q differs\n", what, (long long)p); }
    };
    for (int64_t p = 0; p < 2 * RING + 3; ++p) {  // single row (slot 0's section): wraps the ring twice
        for (auto* v : {&qp, &kp, &vp}) for (auto& x : *v) x = __float2half(nd(rng));
        __half *dqp = up(qp), *dkp = up(kp), *dvp = up(vp);
        int64_t* dp = up(std::vector<int64_t>{p});
        launch_rope_kv_ring(dqp, dkp, dvp, dct, dst, dp, qoA, kA, vA, H, KVH, D, RING, 0, false);
        launch_rope_kv_ring(dqp, dkp, dvp, dct, dst, dp, qoB, kB, vB, H, KVH, D, RING, 0, true);
        CK(cudaDeviceSynchronize());
        host_ring(qp, kp, vp, ct, st, {0}, {p}, H, KVH, D, hq, hk, hv);
        ++cases;
        check("one-row", p, (size_t)H * D);
        // batched rows: 3 slots at the positions p, p + 1, N - 1 - p
        const std::vector<int64_t> slots{2, 0, 1}, poss{p, p + 1, N - 1 - p};
        int64_t *ds = up(slots), *dps = up(poss);
        launch_rope_kv_ring_rows(dqp, dkp, dvp, dct, dst, dps, ds, qoA, kA, vA, M, H, KVH, D, RING, 0, false);
        launch_rope_kv_ring_rows(dqp, dkp, dvp, dct, dst, dps, ds, qoB, kB, vB, M, H, KVH, D, RING, 0, true);
        CK(cudaDeviceSynchronize());
        host_ring(qp, kp, vp, ct, st, slots, poss, H, KVH, D, hq, hk, hv);
        ++cases;
        check("rows", p, (size_t)M * H * D);
        for (void* q : {(void*)dqp, (void*)dkp, (void*)dvp, (void*)dp, (void*)ds, (void*)dps}) CK(cudaFree(q));
    }
    for (void* q : {(void*)dct, (void*)dst, (void*)kA, (void*)vA, (void*)kB, (void*)vB, (void*)qoA, (void*)qoB}) CK(cudaFree(q));
    printf("%s ring: non-PERM ring vs the host oracle, PERM ring vs its KV1 permutation: %d failures over %d writes\n",
           bad ? "FAIL" : "PASS", bad, cases);
    return bad ? 1 : 0;
}

struct DraftCache {  // NS slots: main KV8V rows [NS][KVH][N][D] + scales, ring fp16 KV1 [NS][KVH][RING][D]
    int KVH, D;
    std::vector<__half> k, vs, kr, vr;
    std::vector<int8_t> v8;
    std::vector<float> vnat;  // the natural V value of every main row element (for the identity check)
};

static DraftCache draft_cache(int NS, int KVH, int D, bool identity, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    DraftCache c{KVH, D, {}, {}, {}, {}, {}, {}};
    const size_t rows = (size_t)NS * KVH * N, rrows = (size_t)NS * KVH * RING;
    c.k.resize(rows * D); c.v8.resize(rows * D); c.vs.resize(rows * (D / KV8_GROUP));
    c.kr.resize(rrows * D); c.vr.resize(rrows * D);
    std::vector<float> x(D);
    for (size_t r = 0; r < rows; ++r) {
        for (int d = 0; d < D; ++d) {
            c.k[r * D + host_col(d, D)] = __float2half(nd(rng));
            x[d] = identity ? (d - 64) / 64.f : __half2float(__float2half(nd(rng)));
        }
        quant_row(x.data(), D, c.v8.data() + r * D, c.vs.data() + r * (D / KV8_GROUP));
    }
    for (size_t r = 0; r < rrows; ++r)
        for (int d = 0; d < D; ++d) {
            c.kr[r * D + host_col(d, D)] = __float2half(nd(rng));
            c.vr[r * D + host_col(d, D)] = __float2half(identity ? (d - 64) / 64.f : nd(rng));
        }
    return c;
}

// fp64 draft attention of query heads [kvh * G, kvh * G + G) for one row: t < split main (dequantised), else ring
static std::vector<double> draft_ref(const DraftCache& c, const __half* q, int H, int s, int64_t pos, int64_t split, float scale) {
    const int D = c.D, G = H / c.KVH, NG = D / KV8_GROUP;
    std::vector<double> out((size_t)H * D, 0.0), w((size_t)pos + 1);
    for (int h = 0; h < H; ++h) {
        const int kvh = h / G;
        double mx = -1e300;
        for (int64_t t = 0; t <= pos; ++t) {
            const bool main = t < split;
            const __half* kr = main ? c.k.data() + (((size_t)s * c.KVH + kvh) * N + t) * D
                                    : c.kr.data() + (((size_t)s * c.KVH + kvh) * RING + t % RING) * D;
            double dot = 0;
            for (int d = 0; d < D; ++d) dot += (double)__half2float(q[(size_t)h * D + d]) * (double)__half2float(kr[host_col(d, D)]);
            w[t] = dot * scale;
            mx = std::max(mx, w[t]);
        }
        double z = 0;
        for (int64_t t = 0; t <= pos; ++t) { w[t] = std::exp(w[t] - mx); z += w[t]; }
        for (int d = 0; d < D; ++d) {
            const int j = host_col(d, D);
            double o = 0;
            for (int64_t t = 0; t <= pos; ++t) {
                if (t < split) {
                    const size_t r = ((size_t)s * c.KVH + kvh) * N + t;
                    o += w[t] * (double)c.v8[r * D + j] * (double)__half2float(c.vs[r * NG + j / KV8_GROUP]);
                } else {
                    o += w[t] * (double)__half2float(c.vr[(((size_t)s * c.KVH + kvh) * RING + t % RING) * D + j]);
                }
            }
            out[(size_t)h * D + d] = o / z;
        }
    }
    return out;
}

static int draft_test() {
    int bad = 0, cases = 0;
    const int NS = 3;
    for (auto shape : std::vector<std::tuple<int, int, int>>{{128, 28, 4}, {64, 8, 2}})
        for (bool identity : {false, true}) {
            const int D = std::get<0>(shape), H = std::get<1>(shape), KVH = std::get<2>(shape), NG = D / KV8_GROUP;
            const float scale = 1.f / std::sqrt((float)D);
            std::mt19937 rng(2085 + D + identity);
            std::normal_distribution<float> nd(0.f, 1.f);
            const DraftCache c = draft_cache(NS, KVH, D, identity, rng);
            __half *dk = up(c.k), *dvs = up(c.vs), *dkr = up(c.kr), *dvr = up(c.vr);
            int8_t* dv8 = up(c.v8);
            const int parts = draft_split_parts(N, draft_split_chunk());
            float* part = up(std::vector<float>((size_t)H * parts * (D + 2)));
            double qerr = 0;  // identity: the largest |v - dequant(v)| of a main row (the int8 V step, not the reader)
            for (size_t i = 0; i < c.v8.size(); i += D)
                for (int j = 0; j < D; ++j)
                    qerr = std::max(qerr, std::fabs((host_dim(j, D) - 64) / 64.0 - (double)c.v8[i + j] * __half2float(c.vs[i / D * NG + j / KV8_GROUP])));
            for (int64_t pos : {(int64_t)0, (int64_t)63, (int64_t)64, (int64_t)255, (int64_t)256, (int64_t)10239,
                                (int64_t)10240, (int64_t)10241, (int64_t)N - 1}) {
                const int64_t lo = std::max<int64_t>(0, pos - (RING - 1));  // E.2: the live ring span is at most RING
                for (int64_t split : {lo, (lo + pos) / 2, pos}) {
                    std::vector<__half> q((size_t)NS * H * D);
                    for (auto& x : q) x = __float2half(nd(rng) * 2.f);
                    __half* dq = up(q);
                    __half* o = up(std::vector<__half>((size_t)NS * H * D));
                    std::vector<std::vector<double>> refs;
                    for (int s = 0; s < NS; ++s) refs.push_back(draft_ref(c, q.data() + (size_t)s * H * D, H, s, pos, split, scale));
                    auto judge = [&](const char* what, const std::vector<__half>& out, int s) {
                        ++cases;
                        const auto& ref = refs[s];
                        for (int i = 0; i < H * D; ++i) {
                            const double y = __half2float(out[i]), d = i % D;
                            // !isfinite first: fabs(NaN) > tol is false, so a NaN output would otherwise pass
                            const bool fail = identity ? !std::isfinite(y) || std::fabs(y - (d - 64) / 64.0) > 2e-3 + qerr
                                                       : !std::isfinite(y) || !std::isfinite(ref[i]) ||
                                                             std::fabs(y - ref[i]) > 1e-3 + 2e-3 * std::fabs(ref[i]);
                            if (fail) {
                                printf("FAIL draft %s D %d identity %d pos %lld split %lld slot %d elem %d: %.5f vs %.5f\n", what, D,
                                       identity, (long long)pos, (long long)split, s, i, y, identity ? (d - 64) / 64.0 : ref[i]);
                                ++bad;
                                return;
                            }
                        }
                    };
                    int64_t *dpos = up(std::vector<int64_t>{pos}), *dspl = up(std::vector<int64_t>{split});
                    for (int s : {0, NS - 1}) {  // one-row GQA variant on slot s's section (forward_draft's pointers)
                        const size_t kvo = (size_t)s * KVH * N * D, so = (size_t)s * KVH * N * NG, ro = (size_t)s * KVH * RING * D;
                        if (!launch_draft_attention_gqa_kv8v(dq + (size_t)s * H * D, dk + kvo, dv8 + kvo, dvs + so, dkr + ro, dvr + ro,
                                                             dpos, dspl, part, o, H, KVH, N, RING, D, scale, 0)) {
                            printf("FAIL draft gqa_kv8v refused D %d H %d KVH %d\n", D, H, KVH);
                            return 1;
                        }
                        CK(cudaDeviceSynchronize());
                        judge("gqa", down(o, (size_t)H * D), s);
                    }
                    {  // the batched rows variant: one row per slot, base pointers, slot per row
                        const std::vector<int64_t> sl{0, 1, 2}, ps(NS, pos), sp(NS, split);
                        int64_t *dsl = up(sl), *dps = up(ps), *dsp = up(sp);
                        if (!launch_draft_attention_rows_kv8v(dq, dk, dv8, dvs, dkr, dvr, dps, dsp, dsl, o, NS, H, KVH, N, RING, D,
                                                              scale, 0)) {
                            printf("FAIL draft rows_kv8v refused D %d\n", D);
                            return 1;
                        }
                        CK(cudaDeviceSynchronize());
                        const auto all = down(o, (size_t)NS * H * D);
                        for (int s = 0; s < NS; ++s)
                            judge("rows", std::vector<__half>(all.begin() + (size_t)s * H * D, all.begin() + (size_t)(s + 1) * H * D), s);
                        for (void* p : {(void*)dsl, (void*)dps, (void*)dsp}) CK(cudaFree(p));
                    }
                    for (void* p : {(void*)dq, (void*)o, (void*)dpos, (void*)dspl}) CK(cudaFree(p));
                }
            }
            for (void* p : {(void*)dk, (void*)dvs, (void*)dkr, (void*)dvr, (void*)dv8, (void*)part}) CK(cudaFree(p));
        }
    printf("%s draft: KV8V draft attention vs fp64: %d / %d cases fail\n", bad ? "FAIL" : "PASS", bad, cases);
    return bad ? 1 : 0;
}

int main(int argc, char** argv) {
    const std::string s = argc > 1 ? argv[1] : "";
    if (s == "write") return write_test();
    if (s == "ring") return ring_test();
    if (s == "draft") return draft_test();
    fprintf(stderr, "usage: test_bpts_kv8v_ref write|ring|draft\n");
    return 2;
}
