// BPTS build step 1: 3-bit plane GEMV — correctness vs the W4 kernel and timing on Qwen2.5-7B shapes.
//   nvcc -O3 -arch=sm_75 -o build/test_bpts native/test_bpts.cu native/bpts.cu kernels/carthage_qlinear.cu
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

void launch_quantize_per_token(const __half* x, int32_t* a, float* xs, int32_t* asum, int M, int K, cudaStream_t st);
void launch_qlinear(int bits, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* qw,
                    const __half* scales, const __half* offsets, const __half* bias, __half* y, int M, int N, int K,
                    int group, cudaStream_t st);
void launch_gemv3(bool draft, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* plane,
                  const __half* scales, const __half* offsets, const __half* bias, __half* y16, float* y32, int M,
                  int N, int K, int group, cudaStream_t st);

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

struct Mat {
    int N, K, G = 128;
    std::vector<uint8_t> q;          // [K][N] codes 0..15
    std::vector<__half> s, o;        // [K/G][N]
    std::vector<uint32_t> w4;        // [K/8][N] W4 kernel layout
    std::vector<uint32_t> plane;     // [K/32 * 3][N] 3-bit layout
};

static void build(Mat& m, std::mt19937& rng) {
    const int N = m.N, K = m.K;
    std::normal_distribution<float> nd(7.5f, 2.5f);  // bell-shaped like GPTQ codes
    m.q.resize((size_t)K * N);
    for (auto& v : m.q) v = (uint8_t)std::min(15.f, std::max(0.f, std::round(nd(rng))));
    m.s.resize((size_t)(K / m.G) * N); m.o.resize(m.s.size());
    std::uniform_real_distribution<float> us(0.001f, 0.004f);
    for (size_t i = 0; i < m.s.size(); ++i) { const float s = us(rng); m.s[i] = __float2half(s); m.o[i] = __float2half(-8.f * s); }
    const int slot[8] = {0, 2, 4, 6, 1, 3, 5, 7};
    m.w4.assign((size_t)(K / 8) * N, 0);
    for (int w = 0; w < K / 8; ++w)
        for (int n = 0; n < N; ++n) {
            uint32_t v = 0;
            for (int k = 0; k < 8; ++k) v |= (uint32_t)m.q[(size_t)(w * 8 + k) * N + n] << (4 * slot[k]);
            m.w4[(size_t)w * N + n] = v;
        }
    m.plane.assign((size_t)(K / 32) * 3 * N, 0);
    for (int blk = 0; blk < K / 32; ++blk)
        for (int n = 0; n < N; ++n) {
            uint32_t U0 = 0, U1 = 0, V = 0;
            for (int kk = 0; kk < 32; ++kk) {
                const int qh = m.q[(size_t)(blk * 32 + kk) * N + n] >> 1, u = qh >> 1, v = qh & 1;
                const int j = kk / 4, b = kk % 4;             // DP4A operand j, byte b
                if (j < 4) U0 |= (uint32_t)u << (8 * b + 2 * j); else U1 |= (uint32_t)u << (8 * b + 2 * (j - 4));
                V |= (uint32_t)v << (8 * b + j);
            }
            m.plane[((size_t)blk * 3 + 0) * N + n] = U0;
            m.plane[((size_t)blk * 3 + 1) * N + n] = U1;
            m.plane[((size_t)blk * 3 + 2) * N + n] = V;
        }
}

int main() {
    std::mt19937 rng(0);
    const int shapes[7][2] = {{3584, 3584}, {512, 3584}, {512, 3584}, {3584, 3584}, {18944, 3584}, {18944, 3584}, {3584, 18944}};
    const int MAXM = 8, KMAX = 18944, NMAX = 18944;
    __half *x, *y4, *yd;
    float *yh, *xs;
    int32_t *a, *asum;
    CK(cudaMalloc(&x, (size_t)MAXM * KMAX * 2)); CK(cudaMalloc(&y4, (size_t)MAXM * NMAX * 2));
    CK(cudaMalloc(&yd, (size_t)MAXM * NMAX * 2)); CK(cudaMalloc(&yh, (size_t)MAXM * NMAX * 4));
    CK(cudaMalloc(&a, (size_t)MAXM * KMAX)); CK(cudaMalloc(&xs, (size_t)MAXM * KMAX / 64 * 4));
    CK(cudaMalloc(&asum, (size_t)MAXM * KMAX / 64 * 4));
    std::vector<Mat> mats;
    size_t plane_bytes = 0, w4_bytes = 0;
    std::vector<uint32_t*> dplane, dw4;
    std::vector<__half*> ds, dof;
    for (auto& sh : shapes) {
        Mat m; m.N = sh[0]; m.K = sh[1];
        build(m, rng);
        uint32_t *p, *w; __half *s, *o;
        CK(cudaMalloc(&p, m.plane.size() * 4)); CK(cudaMemcpy(p, m.plane.data(), m.plane.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&w, m.w4.size() * 4)); CK(cudaMemcpy(w, m.w4.data(), m.w4.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&s, m.s.size() * 2)); CK(cudaMemcpy(s, m.s.data(), m.s.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&o, m.o.size() * 2)); CK(cudaMemcpy(o, m.o.data(), m.o.size() * 2, cudaMemcpyHostToDevice));
        dplane.push_back(p); dw4.push_back(w); ds.push_back(s); dof.push_back(o);
        plane_bytes += m.plane.size() * 4; w4_bytes += m.w4.size() * 4;
        mats.push_back(std::move(m));
    }
    // ---- correctness (M = 3 rows, all 7 matrices)
    const int M = 3;
    int bad_verify = 0, bad_draft = 0;
    double worst_draft = 0;
    for (size_t mi = 0; mi < mats.size(); ++mi) {
        const Mat& m = mats[mi];
        std::vector<__half> hx((size_t)M * m.K);
        std::normal_distribution<float> xn(0.f, 1.f);
        for (auto& v : hx) v = __float2half(xn(rng));
        CK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        launch_quantize_per_token(x, a, xs, asum, M, m.K, 0);
        launch_qlinear(4, a, xs, asum, dw4[mi], ds[mi], dof[mi], nullptr, y4, M, m.N, m.K, m.G, 0);
        launch_gemv3(false, a, xs, asum, dplane[mi], ds[mi], dof[mi], nullptr, nullptr, yh, M, m.N, m.K, m.G, 0);
        launch_gemv3(true, a, xs, asum, dplane[mi], ds[mi], dof[mi], nullptr, yd, nullptr, M, m.N, m.K, m.G, 0);
        CK(cudaDeviceSynchronize());
        std::vector<int32_t> ha((size_t)M * m.K / 4);
        std::vector<float> hxs((size_t)M * m.K / 64);
        CK(cudaMemcpy(ha.data(), a, ha.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hxs.data(), xs, hxs.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<__half> h4((size_t)M * m.N), hd((size_t)M * m.N);
        std::vector<float> hh((size_t)M * m.N);
        CK(cudaMemcpy(h4.data(), y4, h4.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hd.data(), yd, hd.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hh.data(), yh, hh.size() * 4, cudaMemcpyDeviceToHost));
        const int8_t* a8 = (const int8_t*)ha.data();
        for (int r = 0; r < M; ++r)
            for (int n = 0; n < m.N; n += 7) {
                double lo = 0, draft = 0;  // host: the CPU's residual s*q_lo·x, and the draft reference
                for (int c = 0; c < m.K / 64; ++c) {
                    const double s = __half2float(m.s[(size_t)(c * 64 / m.G) * m.N + n]);
                    const double o = __half2float(m.o[(size_t)(c * 64 / m.G) * m.N + n]);
                    long il = 0; double dd = 0;
                    for (int k = c * 64; k < c * 64 + 64; ++k) {
                        const int q = m.q[(size_t)k * m.N + n];
                        il += (long)a8[(size_t)r * m.K + k] * (q & 1);
                        dd += a8[(size_t)r * m.K + k] * ((2 * s) * (q >> 1) + o + 0.5 * s);
                    }
                    lo += hxs[(size_t)r * (m.K / 64) + c] * s * il;
                    draft += hxs[(size_t)r * (m.K / 64) + c] * dd;
                }
                const float full = __half2float(__float2half(hh[(size_t)r * m.N + n] + (float)lo));
                const float ref4 = __half2float(h4[(size_t)r * m.N + n]);
                // BPTS verification = W4 model up to fp32 summation order: allow a few fp16 ulps
                if (std::fabs(full - ref4) > 4e-3f * (std::fabs(ref4) + 1e-2f)) ++bad_verify;
                const double dr = __half2float(hd[(size_t)r * m.N + n]);
                const double derr = std::fabs(dr - draft) / (std::fabs(draft) + 1e-2);
                worst_draft = std::fmax(worst_draft, derr);
                if (derr > 4e-3) ++bad_draft;
            }
    }
    printf("correctness (M=%d, all 7 7B matrices, every 7th column): verify-hi + CPU residual vs W4 kernel: %d "
           "mismatches; draft vs reference: %d mismatches (worst rel %.1e)\n", M, bad_verify, bad_draft, worst_draft);
    // ---- timing: one full 7B step = 28 x (7 matrices)
    printf("3-bit planes of a 7B: %.2f GB (W4 layout of the same: %.2f GB)\n", plane_bytes * 28 / 1e9, w4_bytes * 28 / 1e9);
    for (int Mt : {1, 2, 3, 4, 5, 8}) {
        for (int mode = 0; mode < 3; ++mode) {  // 0 = W4 kernel, 1 = 3-bit draft, 2 = 3-bit hi (verify)
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            float best = 1e9;
            for (int rep = 0; rep < 5; ++rep) {
                cudaEventRecord(e0);
                for (int l = 0; l < 28; ++l)
                    for (size_t mi = 0; mi < mats.size(); ++mi) {
                        const Mat& m = mats[mi];
                        if (mode == 0) launch_qlinear(4, a, xs, asum, dw4[mi], ds[mi], dof[mi], nullptr, y4, Mt, m.N, m.K, m.G, 0);
                        else launch_gemv3(mode == 1, a, xs, asum, dplane[mi], ds[mi], dof[mi], nullptr, yd, yh, Mt, m.N, m.K, m.G, 0);
                    }
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float ms;
                cudaEventElapsedTime(&ms, e0, e1);
                best = std::fmin(best, ms);
            }
            printf("M=%d %-9s 7B step (196 GEMVs): %6.1f ms  (%.0f GB/s of weights)\n", Mt,
                   mode == 0 ? "W4" : mode == 1 ? "3b-draft" : "3b-hi", best,
                   (mode == 0 ? w4_bytes : plane_bytes) * 28 / (best / 1e3) / 1e9);
        }
    }
    return 0;
}
