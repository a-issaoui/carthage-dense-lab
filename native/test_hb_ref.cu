// Reference test for the W5 / W6 kernels (kernels/carthage_qlinear_hb.cu, step 5.2d / EC2). Per case: random codes q in
// 0..2^BITS-1 with GPTQ-shaped zero points, packed into the high-bit-plane format, and the SAME codes as a W8 matrix.
//  1. every HB output == the certified W8 path (launch_qlinear(8, ...)) on the W8 encoding, byte for byte (same integer
//     sums, same float expression) - decode GEMV (1..16 rows, both column widths) and prefill GEMM (17, 64, 300 rows);
//  2. decode outputs == a CPU reference in the DEFINED order (as native/test_gemv_ref.cu);
//  3. the embedding lookup == fp16(q * scale + offset) computed on the CPU.
//   make build/test_hb_ref && build/test_hb_ref
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

void launch_qlinear(int bits, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* qw,
                    const __half* scales, const __half* offsets, const __half* bias, __half* y, int M, int N, int K,
                    int group, cudaStream_t st);
void launch_qlinear_hb(int bits, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* qw,
                       const uint32_t* qh, const __half* scales, const __half* offsets, const __half* bias, __half* y,
                       int M, int N, int K, int group, cudaStream_t st);
void launch_embed_hb(int bits, const uint32_t* qw, const uint32_t* qh, const __half* sc, const __half* of,
                     const int32_t* ids, __half* out, int S, int K, int V, int group, cudaStream_t st);

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(2); } } while (0)

static const int KS = 8, QC = 64;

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

// q [K][N] -> W4 lo plane [K/8][N] (nibble order k0,k4,k1,k5,k2,k6,k3,k7), qhigh [K/64*HW][N], W8 words [K/4][N]
static void pack(const std::vector<uint8_t>& q, int bits, int K, int N, std::vector<uint32_t>& lo,
                 std::vector<uint32_t>& hi, std::vector<uint32_t>& w8) {
    const int HB = bits - 4, HW = HB == 2 ? 4 : 2, PER = 32 / HB / 4;
    lo.assign((size_t)K / 8 * N, 0);
    hi.assign((size_t)K / 64 * HW * N, 0);
    w8.assign((size_t)K / 4 * N, 0);
    for (int k = 0; k < K; ++k)
        for (int n = 0; n < N; ++n) {
            const uint32_t v = q[(size_t)k * N + n], l = v & 15, h = v >> 4;
            const int r = k & 7;
            lo[(size_t)(k >> 3) * N + n] |= l << (8 * (r & 3) + 4 * (r >> 2));
            const int kk = k & 63, i = kk >> 2, b = kk & 3;
            hi[(size_t)((k >> 6) * HW + i / PER) * N + n] |= h << (8 * b + HB * (i % PER));
            w8[(size_t)(k >> 2) * N + n] |= v << (8 * (k & 3));
        }
}

static int cmp(const __half* d1, const __half* d2, size_t n, const char* tag, int bits, int M, int N, int K, int G) {
    std::vector<__half> a(n), b(n);
    CK(cudaMemcpy(a.data(), d1, n * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), d2, n * 2, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (size_t i = 0; i < n; ++i)
        if (memcmp(&a[i], &b[i], 2)) {
            if (bad < 3) printf("  %s mismatch bits=%d M=%d N=%d K=%d G=%d at %zu: %.8g vs %.8g\n", tag, bits, M, N, K, G, i,
                                __half2float(a[i]), __half2float(b[i]));
            ++bad;
        }
    return bad;
}

static int run_case(std::mt19937& rng, int bits, int M, int N, int K, int G, bool offs, bool bias) {
    const int L = (1 << bits) - 1, kwords = K / 4, nch = K / QC, ng = K / G;
    std::uniform_int_distribution<int> code(0, L), i8(-40, 127);
    std::uniform_real_distribution<float> us(0.001f, 0.004f), ub(-0.5f, 0.5f), uf(0.001f, 0.02f);
    std::vector<uint8_t> q((size_t)K * N);
    for (auto& v : q) v = (uint8_t)code(rng);
    std::vector<uint32_t> lo, hi, w8;
    pack(q, bits, K, N, lo, hi, w8);
    std::vector<__half> sc((size_t)ng * N), of(offs ? (size_t)ng * N : 0), bi(bias ? N : 0);
    for (size_t i = 0; i < sc.size(); ++i) { const float s = us(rng); sc[i] = __float2half(s); if (offs) of[i] = __float2half(-s * (L / 2.f + ub(rng))); }
    for (auto& v : bi) v = __float2half(ub(rng));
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
    int32_t *da = dev(a), *dasum = dev(asum);
    float* dxs = dev(xs);
    uint32_t *dlo = dev(lo), *dhi = dev(hi), *dw8 = dev(w8);
    __half *dsc = dev(sc), *dof = dev(of), *dbi = dev(bi), *y1, *y2;
    CK(cudaMalloc(&y1, (size_t)M * N * 2));
    CK(cudaMalloc(&y2, (size_t)M * N * 2));
    launch_qlinear_hb(bits, da, dxs, dasum, dlo, dhi, dsc, dof, dbi, y1, M, N, K, G, 0);
    launch_qlinear(8, da, dxs, dasum, dw8, dsc, dof, dbi, y2, M, N, K, G, 0);
    CK(cudaDeviceSynchronize());
    int bad = cmp(y1, y2, (size_t)M * N, M <= 16 ? "gemv-vs-w8" : "gemm-vs-w8", bits, M, N, K, G);
    if (M <= 16) {  // defined-order CPU reference (decode path)
        std::vector<__half> y((size_t)M * N);
        CK(cudaMemcpy(y.data(), y1, y.size() * 2, cudaMemcpyDeviceToHost));
        const int cpg = G / QC;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                float v = 0.f;
                for (int t = 0; t < KS; ++t) {
                    float acc = 0.f;
                    for (int g = t; g < ng; g += KS) {
                        const float s = __half2float(sc[(size_t)g * N + n]), o = offs ? __half2float(of[(size_t)g * N + n]) : 0.f;
                        for (int c = 0; c < cpg; ++c) {
                            const int ch = g * cpg + c;
                            int isum = 0;
                            for (int j = 0; j < 16; ++j)
                                isum += dp4a_ref((uint32_t)a[(size_t)m * kwords + (size_t)ch * 16 + j], w8[(size_t)(ch * 16 + j) * N + n]);
                            const float as = (float)asum[(size_t)m * nch + ch];
                            const float oa = o * as;
                            acc = fmaf(xs[(size_t)m * nch + ch], fmaf(s, (float)isum, oa), acc);
                        }
                    }
                    v += acc;
                }
                if (bias) v += __half2float(bi[n]);
                const __half r = __float2half(v);
                if (memcmp(&r, &y[(size_t)m * N + n], 2)) {
                    if (bad < 3) printf("  ref mismatch bits=%d M=%d N=%d K=%d G=%d at (%d,%d): %.8g vs %.8g\n", bits, M, N, K, G, m, n,
                                        __half2float(r), __half2float(y[(size_t)m * N + n]));
                    ++bad;
                }
            }
    }
    if (offs && M == 3) {  // embedding lookup of 7 random ids from this table (V = N)
        std::vector<int32_t> ids(7);
        for (auto& v : ids) v = (int32_t)(rng() % N);
        int32_t* dids = dev(ids);
        __half* de;
        CK(cudaMalloc(&de, (size_t)ids.size() * K * 2));
        launch_embed_hb(bits, dlo, dhi, dsc, dof, dids, de, (int)ids.size(), K, N, G, 0);
        std::vector<__half> e(ids.size() * K);
        CK(cudaMemcpy(e.data(), de, e.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t s = 0; s < ids.size(); ++s)
            for (int k = 0; k < K; ++k) {
                const int g = k / G, id = ids[s];
                const float pv = (float)q[(size_t)k * N + id] * __half2float(sc[(size_t)g * N + id]);  // -ffp-contract=off
                const __half r = __float2half(pv + __half2float(of[(size_t)g * N + id]));
                if (memcmp(&r, &e[s * K + k], 2)) {
                    if (bad < 3) printf("  embed mismatch bits=%d id=%d k=%d\n", bits, id, k);
                    ++bad;
                }
            }
        cudaFree(dids);
        cudaFree(de);
    }
    for (void* p : {(void*)da, (void*)dasum, (void*)dxs, (void*)dlo, (void*)dhi, (void*)dw8, (void*)dsc, (void*)dof,
                    (void*)dbi, (void*)y1, (void*)y2})
        cudaFree(p);
    return bad;
}

int main() {
    std::mt19937 rng(20261011);
    int bad = 0, cases = 0;
    const int Ms[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 64, 300};
    const int Ns[][2] = {{1024, 1024}, {3072, 1024}, {1024, 3072}, {68, 192}, {4, 64}, {2048, 1024}, {8192, 1024}, {1024, 192}};
    for (int bits : {5, 6})
        for (int M : Ms)
            for (auto& nk : Ns)
                for (int G : {64, 128})
                    for (int f = 0; f < 4; ++f) {
                        if (nk[1] % G) continue;
                        bad += run_case(rng, bits, M, nk[0], nk[1], G, f & 1, f & 2);
                        ++cases;
                    }
    printf("hb reference: %d cases, %d mismatching outputs\n", cases, bad);
    return bad ? 1 : 0;
}
