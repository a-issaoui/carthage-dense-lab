// U06d (results/step5/PREREG_U06D.md, 2026-10-18): the three opt-in latency cuts vs the paths they replace, byte for
// byte, on random inputs and the dense decode shapes (0.6B hidden 1024 / 16 x 128 heads / 8 kv; 1.5B 1536 / 12 / 2;
// 3B 2048 / 16 / 2; + edge sizes):
//   -5  launch_add_rms_norm_quant_ilv  vs launch_add_rms_norm_quant_nq1 (x, h, a, xs, asum; refusals agree)
//   -1  launch_decode_attention_kv1_quant vs launch_decode_attention_kv1 + launch_quantize_per_token_rot(att, H D)
//       (attention out, a, xs, asum; window / softcap / short and long contexts; refusals M != 1, D != 128)
// U06e (results/step5/PREREG_U06E.md, 2026-10-18), same rule:
//   -3  launch_qlinear_pair_silu_quant vs launch_qlinear_pair + launch_silu_mul_quant (g, u, m, a, xs, asum; W4 / W8,
//       NC 2 (real shapes) and NC 1 (narrow I), offsets / bias on and off, rot; repeated launches and a CUDA-graph
//       replay: the tickets must reset themselves - outputs identical every time and the counters 0 afterwards)
// ORF1 (2026-10-19):
//   launch_qlinear_resnorm_quant vs W4 qlinear + NQ_ILV (y, residual x, normalized h, a, xs, asum), with its input and
//   output quantisation buffers aliased exactly as in the engine; repeated launches and graph replay test ticket reset.
// Run with CARTHAGE_QUANT unset (the reference quantiser must be the warp path).
//   make build/test_u06d_ref
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include "engine_internal.h"

#undef CK  // engine_internal.h's throws; the tests print and exit
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
template <class T> static T* up(const std::vector<T>& h) { T* p; CK(cudaMalloc(&p, h.size() * sizeof(T) + 16)); CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
template <class T> static bool same(const T* a, const T* b, size_t n) { return !memcmp(down(a, n).data(), down(b, n).data(), n * sizeof(T)); }
static void release(std::initializer_list<void*> ps) { for (void* p : ps) cudaFree(p); }

static int test_nq_ilv(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    int bad = 0, cases = 0, refused = 0;
    for (int K : {64, 128, 192, 512, 896, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 4160, 1000})
        for (int M : {1, 3, 17})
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
                    const bool okA = launch_add_rms_norm_quant_nq1(xA, r, w, yA, aA, fA, sA, M, K, 1e-6f, rot, 0);
                    const bool okB = launch_add_rms_norm_quant_ilv(xB, r, w, yB, aB, fB, sB, M, K, 1e-6f, rot, 0);
                    CK(cudaDeviceSynchronize());
                    if (okA != okB) { ++bad; printf("FAIL nq_ilv K %d: refusal differs (nq1 %d ilv %d)\n", K, okA, okB); }
                    else if (!okA) ++refused;
                    else {
                        const bool ok = same(xA, xB, z.size()) && same(yA, yB, z.size()) && same(aA, aB, zi.size()) &&
                                        same(sA, sB, zs.size()) && same(fA, fB, zf.size());
                        if (!ok && ++bad <= 10) printf("FAIL nq_ilv K %d M %d rot %d scale %g\n", K, M, rot, scale);
                        ++cases;
                    }
                    release({xA, xB, r, w, yA, yB, aA, aB, sA, sB, fA, fB});
                }
    printf("U06d-5 NQ_ILV vs NQ1: %d / %d cases differ, %d refusals (both)\n", bad, cases, refused);
    return bad;
}

// (H, KVH, D): 0.6B, 1.5B, 3B, + 7B-like GQA 4 and the D edges the early kernel accepts
static const std::vector<std::vector<int>> kShapes = {{16, 8, 128}, {12, 2, 128}, {16, 2, 128}, {28, 4, 128},
                                                      {8, 8, 64}, {16, 8, 256}, {12, 2, 96}};


static int test_att_qfuse(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const int Tmax = 640, NS = 2, D = 128;
    int bad = 0, cases = 0;
    for (const auto& sh : kShapes) {
        if (sh[2] != D) continue;
        const int H = sh[0], KVH = sh[1], K = H * D, nch = K / 64;
        for (int p : {0, 4, 7, 8, 31, 100, 512, 575, 639})
            for (int variant = 0; variant < 3; ++variant)  // 0 plain; 1 window 100; 2 softcap 30
                for (int rot = 0; rot < 2; ++rot) {
                    const int window = variant == 1 ? 100 : 0;
                    const float cap = variant == 2 ? 30.f : 0.f;
                    const size_t cn = (size_t)NS * KVH * Tmax * D;
                    std::vector<__half> kc(cn), vc(cn), q((size_t)K);
                    for (auto& x : kc) x = __float2half(nd(rng));
                    for (auto& x : vc) x = __float2half(nd(rng));
                    for (auto& x : q) x = __float2half(nd(rng) * 2.f);
                    std::vector<int64_t> sl{(int64_t)(p % 2)}, ps{(int64_t)p};
                    __half *dk = up(kc), *dv = up(vc), *dq = up(q);
                    int64_t *dsl = up(sl), *dps = up(ps);
                    std::vector<__half> z((size_t)K);
                    __half *oA = up(z), *oB = up(z);
                    std::vector<int32_t> zi((size_t)K / 4), zs((size_t)nch);
                    std::vector<float> zf((size_t)nch);
                    int32_t *aA = up(zi), *aB = up(zi), *sA = up(zs), *sB = up(zs);
                    float *fA = up(zf), *fB = up(zf);
                    const bool okA = launch_decode_attention_kv1(dq, dk, dv, dsl, dps, oA, 1, H, KVH, Tmax, D, 0.09f, window, cap, 0);
                    launch_quantize_per_token_rot(oA, aA, fA, sA, 1, K, rot, 0);
                    const bool okB = launch_decode_attention_kv1_quant(dq, dk, dv, dsl, dps, oB, aB, fB, sB, 1, H, KVH, Tmax, D,
                                                                       0.09f, window, cap, rot, 0);
                    CK(cudaDeviceSynchronize());
                    const bool ok = okA && okB && same(oA, oB, z.size()) && same(aA, aB, zi.size()) &&
                                    same(sA, sB, zs.size()) && same(fA, fB, zf.size());
                    if (!ok && ++bad <= 10)
                        printf("FAIL att_qfuse H %d KVH %d pos %d variant %d rot %d (launched %d/%d)\n", H, KVH, p, variant,
                               rot, okA, okB);
                    ++cases;
                    release({dk, dv, dq, dsl, dps, oA, oB, aA, aB, sA, sB, fA, fB});
                }
    }
    // refusals: M > 1 and D != 128 are not launched (the engine then runs attention + quantize)
    for (auto md : std::vector<std::pair<int, int>>{{2, 128}, {1, 64}, {1, 256}})
        if (launch_decode_attention_kv1_quant(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                              md.first, 16, 8, 640, md.second, 0.09f, 0, 0.f, false, 0)) {
            ++bad;
            printf("FAIL att_qfuse: M %d D %d launched\n", md.first, md.second);
        }
    printf("U06d-1 ATT_QFUSE vs attention + quantize_warp: %d / %d cases differ\n", bad, cases);
    return bad;
}


static int test_pair_silufuse(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<uint32_t> ud;
    int bad = 0, cases = 0;
    // (K = hidden, I): 0.6B, 1.5B, 3B (NC 2 on the GTX 1650's 14 SMs) + narrow I (NC 1: (2 I + 63) / 64 < 2 SMs)
    for (auto ki : std::vector<std::pair<int, int>>{{1024, 3072}, {1536, 8960}, {2048, 11008}, {1024, 256}, {512, 832}, {256, 64}})
        for (int bits : {4, 8})
            for (int group : {64, 128})
                for (int var = 0; var < 3; ++var) {  // 0 symmetric; 1 offsets; 2 offsets + bias
                    const int K = ki.first, I = ki.second, kpw = bits == 4 ? 8 : 4, ng = K / group;
                    const bool rot = (var + group / 64) % 2;
                    std::vector<uint32_t> w1((size_t)(K / kpw) * I), w2((size_t)(K / kpw) * I);
                    for (auto& x : w1) x = ud(rng);
                    for (auto& x : w2) x = ud(rng);
                    std::vector<__half> s1((size_t)ng * I), s2((size_t)ng * I), o1((size_t)ng * I), o2((size_t)ng * I), b1(I),
                        b2(I), hx(K);
                    for (auto& x : s1) x = __float2half(0.002f * (1.f + 0.3f * nd(rng)));
                    for (auto& x : s2) x = __float2half(0.002f * (1.f + 0.3f * nd(rng)));
                    for (auto& x : o1) x = __float2half(-0.01f * (1.f + 0.3f * nd(rng)));
                    for (auto& x : o2) x = __float2half(-0.01f * (1.f + 0.3f * nd(rng)));
                    for (auto& x : b1) x = __float2half(0.5f * nd(rng));
                    for (auto& x : b2) x = __float2half(0.5f * nd(rng));
                    for (auto& x : hx) x = __float2half(nd(rng) * 2.f);
                    uint32_t *dw1 = up(w1), *dw2 = up(w2);
                    __half *ds1 = up(s1), *ds2 = up(s2), *do1 = up(o1), *do2 = up(o2), *db1 = up(b1), *db2 = up(b2), *dh = up(hx);
                    const __half *of1 = var ? do1 : nullptr, *of2 = var ? do2 : nullptr, *bb1 = var == 2 ? db1 : nullptr,
                                 *bb2 = var == 2 ? db2 : nullptr;
                    std::vector<int32_t> zi((size_t)K / 4), zs((size_t)K / 64), zo((size_t)I / 4), zos((size_t)I / 64);
                    std::vector<float> zf((size_t)K / 64), zof((size_t)I / 64);
                    int32_t *a = up(zi), *as = up(zs);
                    float* xs = up(zf);
                    launch_quantize_per_token_rot(dh, a, xs, as, 1, K, rot, 0);  // the pair's input activation
                    std::vector<__half> zI(I);
                    __half *gA = up(zI), *uA = up(zI), *mA = up(zI), *gB = up(zI), *uB = up(zI), *mB = up(zI);
                    int32_t *aA = up(zo), *aB = up(zo), *sA = up(zos), *sB = up(zos), *cnt = up(zos);
                    float *fA = up(zof), *fB = up(zof);
                    const bool okA = launch_qlinear_pair(bits, bits, a, xs, as, dw1, ds1, of1, bb1, gA, I, dw2, ds2, of2, bb2, uA, I,
                                                         1, K, K, group, group, 0);
                    launch_silu_mul_quant(gA, uA, mA, aA, fA, sA, 1, I, rot, 0);
                    auto fused = [&](cudaStream_t st) {
                        return launch_qlinear_pair_silu_quant(bits, bits, a, xs, as, dw1, ds1, of1, bb1, gB, I, dw2, ds2, of2, bb2,
                                                              uB, I, 1, K, K, group, group, mB, aB, fB, sB, cnt, rot, st);
                    };
                    auto check = [&](const char* what) {
                        CK(cudaDeviceSynchronize());
                        const std::vector<int32_t> c = down(cnt, zos.size());
                        bool zero = true;
                        for (int32_t v : c) zero = zero && v == 0;
                        const bool ok = okA && zero && same(gA, gB, I) && same(uA, uB, I) && same(mA, mB, I) &&
                                        same(aA, aB, zo.size()) && same(sA, sB, zos.size()) && same(fA, fB, zof.size());
                        if (!ok && ++bad <= 10)
                            printf("FAIL pair_silufuse %s K %d I %d bits %d group %d var %d rot %d (counters 0: %d)\n", what,
                                   K, I, bits, group, var, rot, zero);
                        ++cases;
                        CK(cudaMemset(gB, 0, I * 2)); CK(cudaMemset(uB, 0, I * 2)); CK(cudaMemset(mB, 0, I * 2)); CK(cudaMemset(aB, 0, I));
                        CK(cudaMemset(sB, 0, I / 64 * 4)); CK(cudaMemset(fB, 0, I / 64 * 4));
                        CK(cudaDeviceSynchronize());  // Codex U06e #2: the clears complete before a non-blocking-stream replay
                    };
                    if (!fused(0)) { ++bad; printf("FAIL pair_silufuse K %d I %d bits %d: refused\n", K, I, bits); }
                    check("launch 1");
                    fused(0);
                    check("launch 2");
                    {   // graph replay: one captured launch replayed three times
                        cudaStream_t st;
                        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
                        cudaGraph_t g;
                        cudaGraphExec_t ex;
                        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                        fused(st);
                        CK(cudaStreamEndCapture(st, &g));
                        CK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
                        for (int r = 0; r < 3; ++r) {
                            CK(cudaGraphLaunch(ex, st));
                            CK(cudaStreamSynchronize(st));
                            check("graph replay");
                        }
                        CK(cudaGraphExecDestroy(ex)); CK(cudaGraphDestroy(g)); CK(cudaStreamDestroy(st));
                    }
                    release({dw1, dw2, ds1, ds2, do1, do2, db1, db2, dh, a, as, xs, gA, uA, mA, gB, uB, mB, aA, aB, sA, sB, cnt,
                             fA, fB});
                }
    // refusals: M > 1, N1 != N2, I % 64 != 0, no counters
    int dummy = 0;
    if (launch_qlinear_pair_silu_quant(4, 4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 3072, nullptr,
                                       nullptr, nullptr, nullptr, nullptr, 3072, 2, 1024, 1024, 128, 128, nullptr, nullptr,
                                       nullptr, nullptr, &dummy, false, 0) ||
        launch_qlinear_pair_silu_quant(4, 4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 3072, nullptr,
                                       nullptr, nullptr, nullptr, nullptr, 1024, 1, 1024, 1024, 128, 128, nullptr, nullptr,
                                       nullptr, nullptr, &dummy, false, 0) ||
        launch_qlinear_pair_silu_quant(4, 4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 3040, nullptr,
                                       nullptr, nullptr, nullptr, nullptr, 3040, 1, 1024, 1024, 128, 128, nullptr, nullptr,
                                       nullptr, nullptr, &dummy, false, 0) ||
        launch_qlinear_pair_silu_quant(4, 4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 3072, nullptr,
                                       nullptr, nullptr, nullptr, nullptr, 3072, 1, 1024, 1024, 128, 128, nullptr, nullptr,
                                       nullptr, nullptr, nullptr, false, 0)) {
        ++bad;
        printf("FAIL pair_silufuse: a refused shape was launched\n");
    }
    printf("U06d-3 PAIR_SILUFUSE vs pair + silu_mul_quant: %d / %d cases differ\n", bad, cases);
    return bad;
}

static int test_o_resfuse(std::mt19937& rng, const ResnormOpts& ro = ResnormOpts()) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<uint32_t> ud;
    constexpr int N = 1024;
    int bad = 0, cases = 0;
    for (int K : {1024, 2048, 3072})
        for (int group : {64, 128})
            for (int var = 0; var < 3; ++var)
                for (int rot = 0; rot < 2; ++rot) {
                    const int ng = K / group;
                    std::vector<uint32_t> hw((size_t)K / 8 * N);
                    for (auto& v : hw) v = ud(rng);
                    std::vector<__half> hs((size_t)ng * N), ho((size_t)ng * N), hb(N), hin(K), hx(N), hn(N);
                    for (auto& v : hs) v = __float2half(0.003f * (1.f + 0.2f * nd(rng)));
                    for (auto& v : ho) v = __float2half(-0.02f * (1.f + 0.2f * nd(rng)));
                    for (auto& v : hb) v = __float2half(0.1f * nd(rng));
                    for (auto& v : hin) v = __float2half(2.f * nd(rng));
                    for (auto& v : hx) v = __float2half(2.f * nd(rng));
                    for (auto& v : hn) v = __float2half(1.f + 0.2f * nd(rng));
                    uint32_t* dw = up(hw);
                    __half *ds = up(hs), *dof = up(ho), *db = up(hb), *di = up(hin), *dx0 = up(hx), *dn = up(hn);
                    const __half* of = var ? dof : nullptr;
                    const __half* bias = var == 2 ? db : nullptr;
                    const size_t qn = (size_t)K / 4, cn = (size_t)K / 64;
                    std::vector<int32_t> zq(qn), zc(cn), zot((size_t)N / 4), zoc((size_t)N / 64);
                    std::vector<float> zf(cn), zof((size_t)N / 64);
                    int32_t *aA = up(zq), *aB = up(zq), *asA = up(zc), *asB = up(zc), *aoA = up(zot);
                    float *xsA = up(zf), *xsB = up(zf), *xoA = up(zof);
                    launch_quantize_per_token_rot(di, aA, xsA, asA, 1, K, rot, 0);
                    launch_quantize_per_token_rot(di, aB, xsB, asB, 1, K, rot, 0);
                    std::vector<__half> zy(N);
                    __half *yA = up(zy), *yB = up(zy), *xA = up(hx), *xB = up(hx), *hA = up(zy), *hB = up(zy);
                    int32_t* cnt = up(std::vector<int32_t>{0});
                    float* split_partial = up(std::vector<float>((size_t)8 * N));
                    launch_qlinear(4, aA, xsA, asA, dw, ds, of, bias, yA, 1, N, K, group, 0);
                    const bool ref = launch_add_rms_norm_quant_ilv(xA, yA, dn, hA, aoA, xoA, asA, 1, N, 1e-6f, rot, 0);
                    auto fused = [&](cudaStream_t st) {
                        return launch_qlinear_resnorm_quant(4, aB, xsB, asB, dw, ds, of, bias, yB, 1, N, K, group,
                                                            xB, dn, hB, aB, xsB, asB, 1e-6f, rot, cnt,
                                                            split_partial, ro, st);
                    };
                    auto reset = [&](cudaStream_t st) {
                        CK(cudaMemcpyAsync(xB, dx0, N * 2, cudaMemcpyDeviceToDevice, st));
                        launch_quantize_per_token_rot(di, aB, xsB, asB, 1, K, rot, st);
                    };
                    auto check = [&](const char* what) {
                        CK(cudaDeviceSynchronize());
                        const bool zero = down(cnt, 1)[0] == 0;
                        const bool ok = ref && zero && same(yA, yB, N) && same(xA, xB, N) && same(hA, hB, N) &&
                                        same(aoA, aB, (size_t)N / 4) && same(xoA, xsB, (size_t)N / 64) &&
                                        same(asA, asB, (size_t)N / 64);
                        if (!ok && ++bad <= 10)
                            printf("FAIL o_resfuse %s K %d group %d var %d rot %d (ref %d counter0 %d)\n",
                                   what, K, group, var, rot, ref, zero);
                        ++cases;
                    };
                    if (!fused(0)) { ++bad; printf("FAIL o_resfuse K %d refused\n", K); }
                    check("launch 1");
                    reset(0); fused(0); check("launch 2");
                    {
                        cudaStream_t st;
                        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
                        cudaGraph_t graph;
                        cudaGraphExec_t ex;
                        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                        reset(st); fused(st);
                        CK(cudaStreamEndCapture(st, &graph));
                        CK(cudaGraphInstantiate(&ex, graph, nullptr, nullptr, 0));
                        for (int r = 0; r < 3; ++r) { CK(cudaGraphLaunch(ex, st)); CK(cudaStreamSynchronize(st)); check("graph replay"); }
                        CK(cudaGraphExecDestroy(ex)); CK(cudaGraphDestroy(graph)); CK(cudaStreamDestroy(st));
                    }
                    release({dw, ds, dof, db, di, dx0, dn, aA, aB, asA, asB, aoA, xsA, xsB, xoA,
                             yA, yB, xA, xB, hA, hB, cnt});
                    CK(cudaFree(split_partial));
                }
    if (launch_qlinear_resnorm_quant(8, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, N,
                                     N, 64, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1e-6f, false,
                                     nullptr, nullptr, ResnormOpts(), 0)) {
        ++bad;
        printf("FAIL o_resfuse: refused W8 shape launched\n");
    }
    printf("ORF1 O_RESFUSE vs qlinear + NQ_ILV: %d / %d cases differ\n", bad, cases);
    return bad;
}

int main() {
    std::mt19937 rng(1018);
    if (const char* only = getenv("CARTHAGE_TEST_PAIR_ONLY"); only && only[0] == '1') {
        setenv("CARTHAGE_PAIR_PREFETCH", "1", 1);
        const int bad = test_pair_silufuse(rng);
        unsetenv("CARTHAGE_PAIR_PREFETCH");
        printf("GP1 gate/up prefetch reference: %s\n", bad ? "FAIL" : "PASS");
        return bad ? 1 : 0;
    }
    ResnormOpts sk1, ri2, rp3, rb2;
    sk1.splitk = true;
    ri2.ilp = 2;
    rp3.ilp = 3;
    rb2.balanced = 2;
    if (const char* only = getenv("CARTHAGE_TEST_SPLIT_ONLY"); only && only[0] == '1') {
        const int bad = test_o_resfuse(rng, sk1);
        printf("SK1 split-K reference: %s\n", bad ? "FAIL" : "PASS");
        return bad ? 1 : 0;
    }
    if (const char* only = getenv("CARTHAGE_TEST_ILP_ONLY"); only && only[0] == '1') {
        const int bad = test_o_resfuse(rng, ri2);
        printf("RI2 regular two-stream residual reference: %s\n", bad ? "FAIL" : "PASS");
        return bad ? 1 : 0;
    }
    if (const char* only = getenv("CARTHAGE_TEST_RP3_ONLY"); only && only[0] == '1') {
        const int bad = test_o_resfuse(rng, rp3);
        printf("RP3 96-column 24-warp residual reference: %s\n", bad ? "FAIL" : "PASS");
        return bad ? 1 : 0;
    }
    int bad = test_nq_ilv(rng) + test_att_qfuse(rng) + test_pair_silufuse(rng);
    bad += test_o_resfuse(rng, rb2);  // RB2 must match the same independent qlinear + NQ reference
    bad += test_o_resfuse(rng, sk1);
    bad += test_o_resfuse(rng, ri2);
    bad += test_o_resfuse(rng, rp3);
    // launch-policy env values are validated once: an unsupported value throws instead of silently dropping the fusion
    for (const char* var : {"CARTHAGE_RES_ILP", "CARTHAGE_RES_BALANCED", "CARTHAGE_HEAD_NC"}) {
        setenv(var, "7", 1);
        bool threw = false;
        try { (void)resnorm_opts_from_env(); (void)head_argmax_opts_from_env(); } catch (const std::runtime_error&) { threw = true; }
        unsetenv(var);
        if (!threw) { ++bad; printf("FAIL %s=7 accepted\n", var); }
    }
    printf("U06d reference: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
