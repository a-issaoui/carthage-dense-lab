// Reference test for the decode GEMV (B12, 2026-10-04): every instantiation must match a CPU reference computed in a
// DEFINED order (fmaf / one rounded multiply per term, split-K slices summed in slice order), independent of what the
// compiler contracts. Cases exercise zero-point offsets (the path that hid the NC=1 contraction bug), bias, widths that
// are not a multiple of 64, groups through 1024, W4 / W8 and 1..16 rows. The instantiation under test is chosen by the
// engine's own env switches (CARTHAGE_GEMV, CARTHAGE_GEMV_NC1), so tests/test_gemv_nc_exact.py runs this binary once per
// setting. Also prints a hash of the activation quantiser's outputs so its instantiations (CARTHAGE_QUANT) can be
// cross-checked byte for byte.
//   make build/test_gemv_ref   (links carthage_qlinear.cu + carthage_moe.cu for the unfused rms_norm)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <random>
#include <vector>

void launch_quantize_per_token(const __half* x, int32_t* a, float* xs, int32_t* asum, int M, int K, cudaStream_t st);
void launch_quantize_per_token_rot(const __half* x, int32_t* a, float* xs, int32_t* asum, int M, int K, bool rot, cudaStream_t st);
void launch_rms_norm(const __half* x, const __half* w, __half* y, int M, int K, float eps, cudaStream_t st);
void launch_rms_norm_quant(const __half* x, const __half* w, __half* y, int32_t* a, float* xs, int32_t* asum, int M,
                           int K, float eps, bool rot, cudaStream_t st);
void launch_add_rms_norm_quant(__half* x, const __half* r, const __half* w, __half* y, int32_t* a, float* xs,
                               int32_t* asum, int M, int K, float eps, bool rot, cudaStream_t st);
void launch_silu_mul_quant(const __half* g, const __half* u, __half* m, int32_t* a, float* xs, int32_t* asum, int M,
                           int K, bool rot, cudaStream_t st);
void launch_rope_kv_norm(__half* qp, __half* kp, const __half* vp, const __half* qn, const __half* kn, float eps,
                         const __half* cosT, const __half* sinT, const int64_t* slot, const int64_t* pos, __half* qo,
                         __half* kc, __half* vc, int S, int H, int KVH, int D, int L, cudaStream_t st);
void launch_rope_kv(const __half* qp, const __half* kp, const __half* vp, const __half* cosT, const __half* sinT,
                    const int64_t* slot, const int64_t* pos, __half* qo, __half* kc, __half* vc, int S, int H,
                    int KVH, int D, int L, cudaStream_t st);
void launch_silu_mul(const __half* g, const __half* u, __half* out, size_t n, cudaStream_t st);
void launch_add(__half* x, const __half* y, size_t n, cudaStream_t st);
void launch_qlinear(int bits, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* qw,
                    const __half* scales, const __half* offsets, const __half* bias, __half* y, int M, int N, int K,
                    int group, cudaStream_t st);
bool launch_qlinear_pair(int bits1, int bits2, const int32_t* a, const float* xs, const int32_t* asum,
                         const uint32_t* qw1, const __half* sc1, const __half* of1, const __half* b1, __half* y1, int N1,
                         const uint32_t* qw2, const __half* sc2, const __half* of2, const __half* b2, __half* y2, int N2,
                         int M, int K1, int K2, int group1, int group2, cudaStream_t st);
bool launch_qlinear_tri(int bits1, int bits2, int bits3, const int32_t* a, const float* xs, const int32_t* asum,
                        const uint32_t* qw1, const __half* sc1, const __half* of1, const __half* b1, __half* y1, int N1,
                        const uint32_t* qw2, const __half* sc2, const __half* of2, const __half* b2, __half* y2, int N2,
                        const uint32_t* qw3, const __half* sc3, const __half* of3, const __half* b3, __half* y3, int N3,
                        int M, int K1, int K2, int K3, int g1, int g2, int g3, cudaStream_t st);
bool launch_qlinear_head_argmax(int bits, const int32_t* a, const float* xs, const int32_t* asum,
                                const uint32_t* qw, const __half* scales, const __half* offsets,
                                const __half* bias, __half* y, int N, int K, int group, float* pv, int* pi,
                                int32_t* out, int* ticket, cudaStream_t st);
void launch_argmax(const __half* logits, int R, int V, int32_t* out, float* pv, int* pi, cudaStream_t st);

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(2); } } while (0)

// GEMV_KS: the one slice order of every GEMV (KS 4 blocks keep GEMV_KS virtual slices: G191 step 2), the order the
// reference sums in
static const int KS = 8;
static const int QC = 64;
static long g_sensitive = 0, g_outputs = 0;  // outputs whose fp16 value depends on the contraction order (test power)  // GEMV_KS, QCHUNK of kernels/carthage_qlinear.cu

static int dp4a_ref(uint32_t a, uint32_t b) {
    int s = 0;
    for (int i = 0; i < 4; ++i) s += (int)(int8_t)(a >> (8 * i)) * (int)(int8_t)(b >> (8 * i));
    return s;
}

template <class T> static T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    if (h.empty()) return d;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

// one weight matrix of a case (host copies + device buffers)
struct Mat {
    int N = 0;
    std::vector<uint32_t> qw;
    std::vector<__half> sc, of, bi;
    uint32_t* dqw = nullptr;
    __half *dsc = nullptr, *dof = nullptr, *dbi = nullptr, *dy = nullptr;
};

static Mat gen_mat(std::mt19937& rng, int bits, int M, int N, int K, int G, bool offs, bool bias) {
    std::uniform_int_distribution<int> u32(0, 0x7fffffff);
    std::uniform_real_distribution<float> us(0.001f, 0.004f), ub(-0.5f, 0.5f);
    Mat w;
    w.N = N;
    w.qw.resize((size_t)(K / (bits == 4 ? 8 : 4)) * N);
    // GPTQ-shaped: codes with a positive mean (W4 nibbles 0..15, W8 bytes 0..127) and a zero point near that mean,
    // so sc*isum + of*as nearly cancels and a single rounding difference reaches the fp16 output (uniformly random
    // offsets do not cancel, and the pre-fix NC=1 kernel then passed this test)
    for (auto& v : w.qw) { v = (uint32_t)u32(rng) * 2u + (uint32_t)(u32(rng) & 1); if (bits == 8) v &= 0x7f7f7f7fu; }
    const float zmean = bits == 4 ? 7.5f : 63.5f;
    const int ng = K / G;
    w.sc.resize((size_t)ng * N);
    w.of.resize(offs ? (size_t)ng * N : 0);
    w.bi.resize(bias ? N : 0);
    for (size_t i = 0; i < w.sc.size(); ++i) { const float s = us(rng); w.sc[i] = __float2half(s); if (offs) w.of[i] = __float2half(-s * (zmean + ub(rng))); }
    for (auto& v : w.bi) v = __float2half(ub(rng));
    w.dqw = dev(w.qw); w.dsc = dev(w.sc); w.dof = dev(w.of); w.dbi = dev(w.bi);
    CK(cudaMalloc(&w.dy, (size_t)M * N * sizeof(__half)));
    return w;
}

// the matrix's outputs vs the defined-order reference; returns the number of mismatches
static int check_mat(const Mat& w, const std::vector<int32_t>& a, const std::vector<int32_t>& asum,
                     const std::vector<float>& xs, int bits, int M, int K, int G, const char* tag) {
    const int N = w.N, kwords = K / 4, nch = K / QC, wpg = G / (bits == 4 ? 8 : 4), cpg = G / QC, ng = K / G;
    const bool offs = !w.of.empty(), bias = !w.bi.empty();
    std::vector<__half> y((size_t)M * N);
    CK(cudaMemcpy(y.data(), w.dy, y.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            float v = 0.f, v2 = 0.f;
            for (int t = 0; t < KS; ++t) {
                float acc = 0.f, acc2 = 0.f;
                for (int g = t; g < ng; g += KS) {
                    const float s = __half2float(w.sc[(size_t)g * N + n]);
                    const float o = offs ? __half2float(w.of[(size_t)g * N + n]) : (bits == 4 ? -8.f * s : 0.f);
                    for (int c = 0; c < cpg; ++c) {
                        const int ch = g * cpg + c;
                        int isum = 0;
                        for (int j = 0; j < (bits == 4 ? 8 : 16); ++j) {
                            const uint32_t q = w.qw[(size_t)(g * wpg + c * (bits == 4 ? 8 : 16) + j) * N + n];
                            const uint32_t* ap = (const uint32_t*)&a[(size_t)m * kwords + (size_t)ch * 16];
                            if (bits == 4) isum += dp4a_ref(ap[2 * j], q & 0x0F0F0F0Fu) + dp4a_ref(ap[2 * j + 1], (q >> 4) & 0x0F0F0F0Fu);
                            else isum += dp4a_ref(ap[j], q);
                        }
                        const float as = (float)asum[(size_t)m * nch + ch];
                        const float oa = o * as;  // one rounded multiply (-ffp-contract=off)
                        acc = fmaf(xs[(size_t)m * nch + ch], fmaf(s, (float)isum, oa), acc);
                        const float si = s * (float)isum;  // the other contraction (what pre-fix NC=1 compiled to)
                        acc2 = fmaf(xs[(size_t)m * nch + ch], fmaf(o, as, si), acc2);
                    }
                }
                v += acc;
                v2 += acc2;
            }
            if (bias) { v += __half2float(w.bi[n]); v2 += __half2float(w.bi[n]); }
            const __half r = __float2half(v), r2 = __float2half(v2);
            ++g_outputs;
            g_sensitive += memcmp(&r, &r2, sizeof(__half)) != 0;
            if (memcmp(&r, &y[(size_t)m * N + n], sizeof(__half))) {
                if (bad < 3) printf("  mismatch %s bits=%d M=%d N=%d K=%d G=%d offs=%d bias=%d at (%d,%d): ref %.8g got %.8g\n",
                                    tag, bits, M, N, K, G, offs, bias, m, n, __half2float(r), __half2float(y[(size_t)m * N + n]));
                ++bad;
            }
        }
    return bad;
}

static void free_mat(Mat& w) {
    for (void* p : {(void*)w.dqw, (void*)w.dsc, (void*)w.dof, (void*)w.dbi, (void*)w.dy}) cudaFree(p);
}

template <class T> static T* dalloc(size_t n);

// one case; returns the number of mismatching outputs. N2 > 0: a PAIR case (M1) - two matrices on the same activation
// in one launch_qlinear_pair launch, each checked against the reference on its own
static int run_case(std::mt19937& rng, int bits, int M, int N, int K, int G, bool offs, bool bias, int N2 = 0) {
    const int kwords = K / 4, nch = K / QC;
    // activations biased positive (as after SiLU / norm): |isum| reaches 15-18 bits, so sc*isum is NOT exact in fp32
    // and the contraction order matters; with symmetric activations both products were exact and the pre-fix kernel passed
    std::uniform_int_distribution<int> i8(-40, 127);
    std::uniform_real_distribution<float> uf(0.001f, 0.02f);
    std::vector<int32_t> a((size_t)M * kwords), asum((size_t)M * nch);
    std::vector<float> xs((size_t)M * nch);
    for (auto& v : a) { uint32_t w = 0; for (int b = 0; b < 4; ++b) w |= (uint32_t)(uint8_t)(int8_t)i8(rng) << (8 * b); v = (int32_t)w; }
    for (int m = 0; m < M; ++m)
        for (int c = 0; c < nch; ++c) {
            int s = 0;
            for (int j = 0; j < 16; ++j) for (int b = 0; b < 4; ++b) s += (int8_t)((uint32_t)a[(size_t)m * kwords + c * 16 + j] >> (8 * b));
            asum[(size_t)m * nch + c] = s;
            xs[(size_t)m * nch + c] = uf(rng);
        }
    int32_t *da = dev(a), *dasum = dev(asum); float* dxs = dev(xs);
    Mat w1 = gen_mat(rng, bits, M, N, K, G, offs, bias), w2;
    int bad = 0;
    if (N2 > 0) {
        w2 = gen_mat(rng, bits, M, N2, K, G, offs, !bias);  // the second matrix flips bias: both combinations covered
        if (!launch_qlinear_pair(bits, bits, da, dxs, dasum, w1.dqw, w1.dsc, w1.dof, w1.dbi, w1.dy, N, w2.dqw, w2.dsc,
                                 w2.dof, w2.dbi, w2.dy, N2, M, K, K, G, G, 0)) {
            printf("  pair launch refused bits=%d M=%d N=%d+%d G=%d\n", bits, M, N, N2, G);
            ++bad;
        }
    } else {
        launch_qlinear(bits, da, dxs, dasum, w1.dqw, w1.dsc, w1.dof, w1.dbi, w1.dy, M, N, K, G, 0);
    }
    CK(cudaDeviceSynchronize());
    bad += check_mat(w1, a, asum, xs, bits, M, K, G, N2 ? "pair1" : "single");
    if (N2 > 0) { bad += check_mat(w2, a, asum, xs, bits, M, K, G, "pair2"); free_mat(w2); }
    free_mat(w1);
    for (void* p : {(void*)da, (void*)dasum, (void*)dxs}) cudaFree(p);
    return bad;
}

// TRI1 (W8 V) and TRI2 (W4 V) must reproduce the exact fp16 buffers from a separate Q/K pair plus V launch, at the
// q / k / v shapes of Qwen3-0.6B, Qwen2.5-1.5B, Qwen2.5-3B and Qwen2.5-0.5B (N5 C3, G165).
struct TriShape { int K, N1, N2, N3; };
static int tri_vs_separate(std::mt19937& rng, TriShape sh) {
    constexpr int M = 1, G = 64;
    const int K = sh.K, N1 = sh.N1, N2 = sh.N2, N3 = sh.N3;
    const int kwords = K / 4, nch = K / QC;
    std::uniform_int_distribution<int> i8(-127, 127);
    std::uniform_real_distribution<float> uf(0.001f, 0.02f);
    std::vector<int32_t> a(kwords), asum(nch);
    std::vector<float> xs(nch);
    for (auto& v : a) {
        uint32_t w = 0;
        for (int b = 0; b < 4; ++b) w |= (uint32_t)(uint8_t)(int8_t)i8(rng) << (8 * b);
        v = (int32_t)w;
    }
    for (int c = 0; c < nch; ++c) {
        int s = 0;
        for (int j = 0; j < 16; ++j)
            for (int b = 0; b < 4; ++b) s += (int8_t)((uint32_t)a[c * 16 + j] >> (8 * b));
        asum[c] = s;
        xs[c] = uf(rng);
    }
    int32_t *da = dev(a), *das = dev(asum);
    float* dxs = dev(xs);
    int bad = 0;
    for (int b3 : {8, 4}) {
        Mat q = gen_mat(rng, 4, M, N1, K, G, true, false);
        Mat k = gen_mat(rng, 4, M, N2, K, G, true, true);
        Mat v = gen_mat(rng, b3, M, N3, K, G, b3 == 4, false);
        if (!launch_qlinear_pair(4, 4, da, dxs, das, q.dqw, q.dsc, q.dof, q.dbi, q.dy, N1,
                                 k.dqw, k.dsc, k.dof, k.dbi, k.dy, N2, M, K, K, G, G, 0)) {
            printf("  TRI reference pair refused\n");
            ++bad;
        }
        launch_qlinear(b3, da, dxs, das, v.dqw, v.dsc, v.dof, v.dbi, v.dy, M, N3, K, G, 0);
        CK(cudaDeviceSynchronize());
        std::vector<__half> qr(N1), kr(N2), vr(N3), qf(N1), kf(N2), vf(N3);
        CK(cudaMemcpy(qr.data(), q.dy, qr.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(kr.data(), k.dy, kr.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(vr.data(), v.dy, vr.size() * 2, cudaMemcpyDeviceToHost));
        // poison the outputs (fp16 NaN): a column the fused launch never writes cannot pass on the separate run's bytes
        for (Mat* w : {&q, &k, &v}) CK(cudaMemset(w->dy, 0xff, (size_t)w->N * 2));
        if (!launch_qlinear_tri(4, 4, b3, da, dxs, das, q.dqw, q.dsc, q.dof, q.dbi, q.dy, N1,
                                k.dqw, k.dsc, k.dof, k.dbi, k.dy, N2, v.dqw, v.dsc, v.dof, v.dbi, v.dy, N3,
                                M, K, K, K, G, G, G, 0)) {
            printf("  TRI%d launch refused\n", b3 == 4 ? 2 : 1);
            ++bad;
        }
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(qf.data(), q.dy, qf.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(kf.data(), k.dy, kf.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(vf.data(), v.dy, vf.size() * 2, cudaMemcpyDeviceToHost));
        if (qr != qf || kr != kf || vr != vf) {
            printf("  TRI%d differs from separate buffers: q=%d k=%d v=%d\n", b3 == 4 ? 2 : 1,
                   qr != qf, kr != kf, vr != vf);
            ++bad;
        }
        free_mat(q); free_mat(k); free_mat(v);
    }
    for (void* p : {(void*)da, (void*)das, (void*)dxs}) cudaFree(p);
    printf("TRI1/TRI2 fused vs separate at K %d, N %d / %d / %d: %d / 2 cases differ\n", K, N1, N2, N3, bad);
    return bad;
}

// HA1's fused head path must preserve every fp16 GEMV output and return the exact lowest-id argmax. Widths exercise a
// ragged last 64-column block and more than 64 block winners (the old standalone reducer's partition count).
static int head_argmax_vs_plain(std::mt19937& rng) {
    int bad = 0, cases = 0;
    constexpr int NC = 2;  // the production head kernel (the HA2/HA3/NC4 research variants were removed)
      for (int bits : {4, 8})
        for (int N : {1519, 4097})
          for (int G : {64, 128, 256, 512, 1024})
            for (int offs : {0, 1}) {
                constexpr int K = 1024, M = 1;
                const int kwords = K / 4, nch = K / QC, blocks = (N + 32 * NC - 1) / (32 * NC);
                std::uniform_int_distribution<int> i8(-127, 127);
                std::uniform_real_distribution<float> uf(0.001f, 0.02f);
                std::vector<int32_t> a(kwords), asum(nch);
                std::vector<float> xs(nch);
                for (auto& v : a) {
                    uint32_t w = 0;
                    for (int b = 0; b < 4; ++b) w |= (uint32_t)(uint8_t)(int8_t)i8(rng) << (8 * b);
                    v = (int32_t)w;
                }
                for (int c = 0; c < nch; ++c) {
                    int s = 0;
                    for (int j = 0; j < 16; ++j)
                        for (int b = 0; b < 4; ++b)
                            s += (int8_t)((uint32_t)a[c * 16 + j] >> (8 * b));
                    asum[c] = s; xs[c] = uf(rng);
                }
                int32_t *da = dev(a), *das = dev(asum); float* dxs = dev(xs);
                if (bits == 8 && offs) continue;  // W8 is symmetric (no offsets)
                Mat w = gen_mat(rng, bits, M, N, K, G, offs, true);
                launch_qlinear(bits, da, dxs, das, w.dqw, w.dsc, w.dof, w.dbi, w.dy, M, N, K, G, 0);
                CK(cudaDeviceSynchronize());
                std::vector<__half> plain(N), fused(N);
                CK(cudaMemcpy(plain.data(), w.dy, N * sizeof(__half), cudaMemcpyDeviceToHost));
                float* pv = dalloc<float>(blocks); int* pi = dalloc<int>(blocks);
                int32_t* out = dalloc<int32_t>(1); int* ticket = dalloc<int>(1);
                if (!launch_qlinear_head_argmax(bits, da, dxs, das, w.dqw, w.dsc, w.dof, w.dbi, w.dy, N, K, G,
                                                pv, pi, out, ticket, 0)) {
                    printf("  HA1 launch refused NC=%d N=%d G=%d offs=%d\n", NC, N, G, offs);
                    ++bad;
                }
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(fused.data(), w.dy, N * sizeof(__half), cudaMemcpyDeviceToHost));
                int32_t got = -1, tk = -1;
                CK(cudaMemcpy(&got, out, sizeof(got), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&tk, ticket, sizeof(tk), cudaMemcpyDeviceToHost));
                int ref = 0;
                for (int n = 1; n < N; ++n)
                    if (__half2float(plain[n]) > __half2float(plain[ref])) ref = n;
                if (plain != fused || got != ref || tk != 0) {
                    printf("  HA1 mismatch W%d NC=%d N=%d G=%d offs=%d logits=%d argmax=%d/%d ticket=%d\n",
                           bits, NC, N, G, offs, plain != fused, got, ref, tk);
                    ++bad;
                }
                ++cases;
                for (void* p : {(void*)da, (void*)das, (void*)dxs, (void*)pv, (void*)pi, (void*)out,
                                (void*)ticket}) cudaFree(p);
                free_mat(w);
            }
    printf("HA1 head GEMV+argmax (W4, W8) vs plain: %d / %d cases mismatch\n", bad, cases);
    return bad;
}

// A row with no finite logit (-inf / NaN bias) must give launch_argmax's in-range id, never INT_MAX (round-2 C7).
static int head_argmax_nonfinite() {
    std::mt19937 rng(7);  // its own stream: the main sequence (and the quantizer hash) is unchanged
    constexpr int bits = 4, N = 4097, K = 1024, G = 64, blocks = (N + 63) / 64;
    int bad = 0;
    for (const __half fill : {__float2half(-INFINITY), __float2half(NAN)}) {
        std::vector<int32_t> a(K / 4, 0), asum(K / QC, 0);
        std::vector<float> xs(K / QC, 0.01f);
        int32_t *da = dev(a), *das = dev(asum); float* dxs = dev(xs);
        Mat w = gen_mat(rng, bits, 1, N, K, G, true, true);
        std::vector<__half> nb(N, fill);
        CK(cudaMemcpy(w.dbi, nb.data(), N * sizeof(__half), cudaMemcpyHostToDevice));
        float* pv = dalloc<float>(64 * 64); int* pi = dalloc<int>(64 * 64);
        int32_t* out = dalloc<int32_t>(2); int* ticket = dalloc<int>(1);
        if (!launch_qlinear_head_argmax(bits, da, dxs, das, w.dqw, w.dsc, w.dof, w.dbi, w.dy, N, K, G, pv, pi, out,
                                        ticket, 0)) { printf("  HA1 launch refused (non-finite)\n"); ++bad; }
        launch_argmax(w.dy, 1, N, out + 1, pv, pi, 0);
        CK(cudaDeviceSynchronize());
        int32_t got[2] = {-1, -1};
        CK(cudaMemcpy(got, out, sizeof(got), cudaMemcpyDeviceToHost));
        if (got[0] != got[1] || got[0] < 0 || got[0] >= N) {
            printf("  HA1 non-finite row (%s): fused %d, launch_argmax %d (blocks %d)\n",
                   std::isnan(__half2float(fill)) ? "NaN" : "-inf", got[0], got[1], blocks);
            ++bad;
        }
        for (void* p : {(void*)da, (void*)das, (void*)dxs, (void*)pv, (void*)pi, (void*)out, (void*)ticket})
            cudaFree(p);
        free_mat(w);
    }
    printf("HA1 non-finite logits: %d / 2 cases differ from launch_argmax\n", bad);
    return bad;
}

// fused RMSNorm + quantise vs the two-kernel path (Codex 30 #6): all four buffers (y, a, xs, asum) byte-identical
static int fused_vs_unfused(std::mt19937& rng) {
    int bad = 0;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> uw(0.5f, 1.5f), big(0.f, 1.f);
    for (int rot : {0, 1})
        for (int M : {1, 2, 4, 8})
            for (int K : {1024, 1536, 2048}) {
                std::vector<__half> x((size_t)M * K), w(K);
                for (auto& v : x) v = __float2half(nd(rng) * (big(rng) < 0.01f ? 40.f : 1.f));  // outliers set the chunk max
                for (auto& v : w) v = __float2half(uw(rng));
                __half *dx = dev(x), *dw = dev(w), *y1, *y2;
                int32_t *a1, *a2, *s1, *s2; float *x1, *x2;
                const size_t nch = (size_t)M * K / QC;
                CK(cudaMalloc(&y1, x.size() * 2)); CK(cudaMalloc(&y2, x.size() * 2));
                CK(cudaMalloc(&a1, x.size())); CK(cudaMalloc(&a2, x.size()));
                CK(cudaMalloc(&s1, nch * 4)); CK(cudaMalloc(&s2, nch * 4)); CK(cudaMalloc(&x1, nch * 4)); CK(cudaMalloc(&x2, nch * 4));
                launch_rms_norm(dx, dw, y1, M, K, 1e-6f, 0);
                launch_quantize_per_token_rot(y1, a1, x1, s1, M, K, rot, 0);
                launch_rms_norm_quant(dx, dw, y2, a2, x2, s2, M, K, 1e-6f, rot, 0);
                CK(cudaDeviceSynchronize());
                const std::pair<void*, void*> bufs[4] = {{y1, y2}, {a1, a2}, {x1, x2}, {s1, s2}};
                const char* names[4] = {"y", "a", "xs", "asum"};
                const size_t sz[4] = {x.size() * 2, x.size(), nch * 4, nch * 4};
                for (int b = 0; b < 4; ++b) {
                    std::vector<uint8_t> h1(sz[b]), h2(sz[b]);
                    CK(cudaMemcpy(h1.data(), bufs[b].first, sz[b], cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(h2.data(), bufs[b].second, sz[b], cudaMemcpyDeviceToHost));
                    if (h1 != h2) { printf("  fused != unfused: rot=%d M=%d K=%d buffer %s\n", rot, M, K, names[b]); ++bad; }
                }
                for (void* p : {(void*)dx, (void*)dw, (void*)y1, (void*)y2, (void*)a1, (void*)a2, (void*)s1, (void*)s2, (void*)x1, (void*)x2}) cudaFree(p);
            }
    return bad;
}

// device buffer pairs compared byte for byte; returns the number of differing buffers (printed with the case)
static int cmp_bufs(const std::vector<std::pair<void*, void*>>& bufs, const std::vector<size_t>& sz,
                    const std::vector<const char*>& names, const char* what) {
    int bad = 0;
    CK(cudaDeviceSynchronize());
    for (size_t b = 0; b < bufs.size(); ++b) {
        std::vector<uint8_t> h1(sz[b]), h2(sz[b]);
        CK(cudaMemcpy(h1.data(), bufs[b].first, sz[b], cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h2.data(), bufs[b].second, sz[b], cudaMemcpyDeviceToHost));
        if (h1 != h2) { printf("  F2 fused != unfused: %s buffer %s\n", what, names[b]); ++bad; }
    }
    return bad;
}

template <class T> static T* dalloc(size_t n) { T* d; CK(cudaMalloc(&d, n * sizeof(T))); CK(cudaMemset(d, 0, n * sizeof(T))); return d; }

// step 5.2c F2 (2026-10-11): each fused kernel vs the launches it replaces, every buffer either path writes
static int f2_vs_unfused(std::mt19937& rng, int* nbufs) {
    int bad = 0;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> uw(0.5f, 1.5f), big(0.f, 1.f);
    char what[128];
    // F2b: add + RMSNorm + quantise vs add_kernel then rms_norm_quant (x, y, a, xs, asum)
    for (int rot : {0, 1})  // hidden sizes: 0.5B 896, 0.6B / 0.3B 1024, 1.5B 1536, 1B / 2B 2048 / 2304, 3B 2560 / 3072, 7B 3584, 4096
        for (int M : {1, 2, 4, 8})
            for (int K : {896, 1024, 1536, 2048, 2304, 2560, 3072, 3584, 4096}) {
                std::vector<__half> x((size_t)M * K), r(x.size()), w(K);
                for (auto& v : x) v = __float2half(nd(rng) * (big(rng) < 0.01f ? 40.f : 1.f));
                for (auto& v : r) v = __float2half(nd(rng) * 0.5f);
                for (auto& v : w) v = __float2half(uw(rng));
                __half *x1 = dev(x), *x2 = dev(x), *dr = dev(r), *dw = dev(w);
                const size_t n = x.size(), nch = n / QC;
                __half *y1 = dalloc<__half>(n), *y2 = dalloc<__half>(n);
                int32_t *a1 = dalloc<int32_t>(n / 4), *a2 = dalloc<int32_t>(n / 4), *s1 = dalloc<int32_t>(nch), *s2 = dalloc<int32_t>(nch);
                float *q1 = dalloc<float>(nch), *q2 = dalloc<float>(nch);
                launch_add(x1, dr, n, 0);
                launch_rms_norm_quant(x1, dw, y1, a1, q1, s1, M, K, 1e-6f, rot, 0);
                launch_add_rms_norm_quant(x2, dr, dw, y2, a2, q2, s2, M, K, 1e-6f, rot, 0);
                snprintf(what, sizeof what, "add_norm_quant rot=%d M=%d K=%d", rot, M, K);
                bad += cmp_bufs({{x1, x2}, {y1, y2}, {a1, a2}, {q1, q2}, {s1, s2}}, {n * 2, n * 2, n, nch * 4, nch * 4},
                                {"x", "y", "a", "xs", "asum"}, what);
                *nbufs += 5;
                for (void* p : {(void*)x1, (void*)x2, (void*)dr, (void*)dw, (void*)y1, (void*)y2, (void*)a1, (void*)a2,
                                (void*)s1, (void*)s2, (void*)q1, (void*)q2}) cudaFree(p);
            }
    // F2a: silu_mul + quantise vs silu_mul_kernel then the quantiser (m, a, xs, asum); K = 65536 holds EVERY fp16 bit
    // pattern of g once (exhaustive over silu's input), the others are the 0.6B / 1.5B intermediate sizes
    for (int rot : {0, 1})
        for (int M : {1, 2, 4, 8})
            for (int K : {3072, 4864, 8192, 8960, 11008, 18944, 65536}) {  // intermediate sizes + exhaustive
                if (K == 65536 && M > 1) continue;
                std::vector<__half> g((size_t)M * K), u(g.size());
                for (size_t i = 0; i < g.size(); ++i) {
                    if (K == 65536) { __half_raw b; b.x = (uint16_t)i; g[i] = b; }
                    else g[i] = __float2half(nd(rng) * 3.f);
                    u[i] = __float2half(nd(rng));
                }
                __half *dg = dev(g), *du = dev(u);
                const size_t n = g.size(), nch = n / QC;
                __half *m1 = dalloc<__half>(n), *m2 = dalloc<__half>(n);
                int32_t *a1 = dalloc<int32_t>(n / 4), *a2 = dalloc<int32_t>(n / 4), *s1 = dalloc<int32_t>(nch), *s2 = dalloc<int32_t>(nch);
                float *q1 = dalloc<float>(nch), *q2 = dalloc<float>(nch);
                launch_silu_mul(dg, du, m1, n, 0);
                launch_quantize_per_token_rot(m1, a1, q1, s1, M, K, rot, 0);
                launch_silu_mul_quant(dg, du, m2, a2, q2, s2, M, K, rot, 0);
                snprintf(what, sizeof what, "silu_mul_quant rot=%d M=%d K=%d", rot, M, K);
                bad += cmp_bufs({{m1, m2}, {a1, a2}, {q1, q2}, {s1, s2}}, {n * 2, n, nch * 4, nch * 4},
                                {"m", "a", "xs", "asum"}, what);
                *nbufs += 4;
                for (void* p : {(void*)dg, (void*)du, (void*)m1, (void*)m2, (void*)a1, (void*)a2, (void*)s1, (void*)s2,
                                (void*)q1, (void*)q2}) cudaFree(p);
            }
    // F2c: per-head q / k RMSNorm (in place) + RoPE + KV write vs rms_norm x 2 then rope_kv (qp, kp, qo, kc, vc);
    // two slots, rows at distinct positions (as a speculative pass of one sequence, or a batch)
    for (int D : {32, 64, 96, 128, 160, 192, 256})  // every head_dim the attention launcher supports
        for (auto hk : {std::pair<int, int>{16, 8}, {12, 2}})
            for (int S : {1, 3, 8}) {
                const int H = hk.first, KVH = hk.second, L = 64, NS = 2;
                std::vector<__half> qp((size_t)S * H * D), kp((size_t)S * KVH * D), vp(kp.size()), qn(D), kn(D),
                    cs((size_t)L * D), sn(cs.size());
                for (auto* v : {&qp, &kp, &vp}) for (auto& e : *v) e = __float2half(nd(rng) * (big(rng) < 0.01f ? 20.f : 1.f));
                for (auto* v : {&qn, &kn}) for (auto& e : *v) e = __float2half(uw(rng));
                for (size_t i = 0; i < cs.size(); ++i) { const float t = nd(rng); cs[i] = __float2half(cosf(t)); sn[i] = __float2half(sinf(t)); }
                std::vector<int64_t> slot(S), pos(S);
                for (int i = 0; i < S; ++i) { slot[i] = i % NS; pos[i] = 7 + 5 * i; }
                __half *q1 = dev(qp), *q2 = dev(qp), *k1 = dev(kp), *k2 = dev(kp), *dv = dev(vp), *dqn = dev(qn),
                       *dkn = dev(kn), *dc = dev(cs), *ds = dev(sn);
                int64_t *dsl = dev(slot), *dp = dev(pos);
                const size_t nq = qp.size(), nc = (size_t)NS * KVH * L * D;
                __half *o1 = dalloc<__half>(nq), *o2 = dalloc<__half>(nq), *kc1 = dalloc<__half>(nc), *kc2 = dalloc<__half>(nc),
                       *vc1 = dalloc<__half>(nc), *vc2 = dalloc<__half>(nc);
                launch_rms_norm(q1, dqn, q1, S * H, D, 1e-6f, 0);
                launch_rms_norm(k1, dkn, k1, S * KVH, D, 1e-6f, 0);
                launch_rope_kv(q1, k1, dv, dc, ds, dsl, dp, o1, kc1, vc1, S, H, KVH, D, L, 0);
                launch_rope_kv_norm(q2, k2, dv, dqn, dkn, 1e-6f, dc, ds, dsl, dp, o2, kc2, vc2, S, H, KVH, D, L, 0);
                snprintf(what, sizeof what, "rope_kv_norm D=%d H=%d KVH=%d S=%d", D, H, KVH, S);
                bad += cmp_bufs({{q1, q2}, {k1, k2}, {o1, o2}, {kc1, kc2}, {vc1, vc2}},
                                {nq * 2, kp.size() * 2, nq * 2, nc * 2, nc * 2}, {"qp", "kp", "qo", "kc", "vc"}, what);
                *nbufs += 5;
                for (void* p : {(void*)q1, (void*)q2, (void*)k1, (void*)k2, (void*)dv, (void*)dqn, (void*)dkn, (void*)dc,
                                (void*)ds, (void*)dsl, (void*)dp, (void*)o1, (void*)o2, (void*)kc1, (void*)kc2,
                                (void*)vc1, (void*)vc2}) cudaFree(p);
            }
    return bad;
}

static uint64_t fnv(const void* p, size_t n, uint64_t h) {
    for (size_t i = 0; i < n; ++i) h = (h ^ ((const uint8_t*)p)[i]) * 1099511628211ull;
    return h;
}

// bench BITS GROUP M: launch_qlinear's time at M rows on the dense models' projection shapes (N x K), 20 warm-up launches
// then the median of 7 x 50 (N5 step 2(c): the multi-row NC variants - run once with CARTHAGE_GEMV=2, once with =4)
static int bench(int bits, int G, int M) {
    if ((bits != 4 && bits != 8) || G < 64 || M < 1 || M > 16) return 2;
    std::mt19937 rng(5);
    const int shapes[][2] = {{1536, 1536}, {256, 1536}, {8960, 1536}, {1536, 8960}, {2048, 2048}, {256, 2048},
                             {11008, 2048}, {2048, 11008}, {2048, 1024}, {1024, 1024}, {1024, 2048}, {3072, 1024},
                             {1024, 3072}};
    for (const auto& sh : shapes) {
        const int N = sh[0], K = sh[1], kwords = K / 4, nch = K / QC;
        std::uniform_int_distribution<int> i8(-40, 127);
        std::uniform_real_distribution<float> uf(0.001f, 0.02f);
        std::vector<int32_t> a((size_t)M * kwords), asum((size_t)M * nch);
        std::vector<float> xs((size_t)M * nch);
        for (auto& v : a) { uint32_t x = 0; for (int b = 0; b < 4; ++b) x |= (uint32_t)(uint8_t)(int8_t)i8(rng) << (8 * b); v = (int32_t)x; }
        for (int m = 0; m < M; ++m)
            for (int c = 0; c < nch; ++c) {
                int t = 0;
                for (int j = 0; j < 16; ++j) for (int b = 0; b < 4; ++b) t += (int8_t)((uint32_t)a[(size_t)m * kwords + c * 16 + j] >> (8 * b));
                asum[(size_t)m * nch + c] = t;
                xs[(size_t)m * nch + c] = uf(rng);
            }
        int32_t *da = dev(a), *dasum = dev(asum);
        float* dxs = dev(xs);
        Mat w = gen_mat(rng, bits, M, N, K, G, true, false);
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        auto run = [&] { launch_qlinear(bits, da, dxs, dasum, w.dqw, w.dsc, w.dof, w.dbi, w.dy, M, N, K, G, 0); };
        for (int i = 0; i < 20; ++i) run();
        std::vector<float> ms;
        for (int r = 0; r < 7; ++r) {
            CK(cudaEventRecord(e0));
            for (int i = 0; i < 50; ++i) run();
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float m; CK(cudaEventElapsedTime(&m, e0, e1));
            ms.push_back(m * 1000.f / 50);
        }
        std::sort(ms.begin(), ms.end());
        std::vector<__half> yh((size_t)M * N);  // the output bytes: an old / new build compare (G202: byte_identical)
        CK(cudaMemcpy(yh.data(), w.dy, yh.size() * 2, cudaMemcpyDeviceToHost));
        unsigned long long hsh = 14695981039346656037ull;
        for (const __half& v : yh) { uint16_t u; memcpy(&u, &v, 2); hsh = (hsh ^ u) * 1099511628211ull; hsh = (hsh ^ (u >> 8)) * 1099511628211ull; }
        printf("bits %d M %d N %5d K %5d  %8.2f us  hash %016llx\n", bits, M, N, K, ms[3], hsh);
        CK(cudaGetLastError());
        cudaFree(da); cudaFree(dasum); cudaFree(dxs);
        cudaFree(w.dqw); cudaFree(w.dsc); cudaFree(w.dof); cudaFree(w.dbi); cudaFree(w.dy);
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 5 && !strcmp(argv[1], "bench")) return bench(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]));

    std::mt19937 rng(20261004);  // seeded: the case set and the power count are deterministic for a given standard library
    int cases = 0, bad_cases = 0;
    for (int bits : {4, 8})
        for (int M : {1, 2, 3, 4, 5, 8, 9, 16})
            // 96: not a multiple of 64; 896 (the 0.5B's o / down) and 1024: NC=1 (one row: PF where the occupancy allows,
            // G164); 1519: a ragged last block; 2560: NC=1 not eligible
            for (int N : {96, 896, 1024, 1519, 2560})
            for (int G : {64, 128, 256, 512, 1024})
                    for (int offs : {1, 0}) {
                        const int bad = run_case(rng, bits, M, N, 1024, G, offs, (M + N) % 3 == 0);
                        ++cases;
                        bad_cases += bad > 0;
                    }
    // M1 pair launches (qgemv2_pair_kernel): Q + K shapes of 0.6B (2048 + 1024) and 1.5B (1536 + 256), gate + up
    // (3072 + 3072), and a ragged pair (96 + 160: neither a multiple of 64, the second matrix starts mid-grid)
    // CARTHAGE_GEMV=1 has no pair path (launch_qlinear_pair refuses): only the single cases run there
    const char* gv = std::getenv("CARTHAGE_GEMV");
    if (!(gv && std::atoi(gv) < 2))
        for (int bits : {4, 8})
            for (int M : {1, 2, 3, 4, 5, 8, 9, 16})
                for (auto nn : {std::pair<int, int>{2048, 1024}, {1536, 256}, {3072, 3072}, {96, 160}})
                    for (int offs : {1, 0}) {
                        const int bad = run_case(rng, bits, M, nn.first, 1024, 128, offs, (M + nn.first) % 3 == 0, nn.second);
                        ++cases;
                        bad_cases += bad > 0;
                    }
    // TRI1 / TRI2 run only on the default GEMV=2 path (launch_qlinear_tri refuses others; the engine then launches separately)
    if (!(gv && std::atoi(gv) != 2)) {
        int tri_bad = 0;
        // + the 0.5B (K 896, q 896, k / v 128: q / k at NC 1, G165)
        for (TriShape sh : {TriShape{1024, 2048, 1024, 1024}, TriShape{1536, 1536, 256, 256}, TriShape{2048, 2048, 256, 256},
                            TriShape{896, 896, 128, 128}})
            tri_bad += tri_vs_separate(rng, sh);
        if (tri_bad) return 8;
    }
    // the pair must refuse what it cannot run as one launch (Codex M1 #2): different K, bits or group
    if (launch_qlinear_pair(4, 4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 64, nullptr,
                            nullptr, nullptr, nullptr, nullptr, 64, 1, 1024, 2048, 128, 128, 0) ||
        launch_qlinear_pair(4, 8, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 64, nullptr,
                            nullptr, nullptr, nullptr, nullptr, 64, 1, 1024, 1024, 128, 128, 0) ||
        launch_qlinear_pair(4, 4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 64, nullptr,
                            nullptr, nullptr, nullptr, nullptr, 64, 1, 1024, 1024, 64, 128, 0)) {
        printf("pair accepted mismatched K / bits / group\n");
        return 5;
    }
    const int habad = head_argmax_vs_plain(rng);
    if (habad) return 7;
    if (head_argmax_nonfinite()) return 9;
    // activation quantiser: hash of its outputs (compared across CARTHAGE_QUANT settings by the pytest driver)
    const int M = 4, K = 2048;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__half> x((size_t)M * K);
    for (auto& v : x) v = __float2half(nd(rng));
    __half* dx = dev(x); int32_t *da, *das; float* dxs;
    CK(cudaMalloc(&da, (size_t)M * K)); CK(cudaMalloc(&das, (size_t)M * K / QC * 4)); CK(cudaMalloc(&dxs, (size_t)M * K / QC * 4));
    launch_quantize_per_token(dx, da, dxs, das, M, K, 0);
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> qa((size_t)M * K), qs((size_t)M * K / QC * 4), qas(qs.size());
    CK(cudaMemcpy(qa.data(), da, qa.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(qs.data(), dxs, qs.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(qas.data(), das, qas.size(), cudaMemcpyDeviceToHost));
    uint64_t h = fnv(qa.data(), qa.size(), 1469598103934665603ull);
    h = fnv(qs.data(), qs.size(), h);
    h = fnv(qas.data(), qas.size(), h);
    printf("contraction-order-sensitive outputs: %ld / %ld (test power; must be > 0)\n", g_sensitive, g_outputs);
    printf("gemv reference: %d / %d cases mismatch\nquantizer hash %016llx\n", bad_cases, cases, (unsigned long long)h);
    const int fbad = fused_vs_unfused(rng);
    printf("fused norm+quantise vs unfused: %d mismatching buffers / 96\n", fbad);
    if (fbad) return 4;
    int f2n = 0;
    const int f2bad = f2_vs_unfused(rng, &f2n);
    printf("F2 fused vs unfused: %d mismatching buffers / %d\n", f2bad, f2n);
    if (f2bad) return 6;
    if (g_sensitive == 0) { printf("TEST HAS NO POWER: no output depends on the contraction order\n"); return 3; }
    return bad_cases ? 1 : 0;
}
