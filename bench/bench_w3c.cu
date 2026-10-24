// Paired decode-GEMV microbenchmark: shipped Carthage W4 kernel vs W3 / W3+C (kernels/w3c_gemv.cu), M = 1.
//
//  * Correctness first: each W3 variant is checked against a double-precision CPU reference of the same integer math.
//  * L2 defeat: the GTX 1650 has 1 MB of L2 and the 0.6B matrices are 0.6-1.8 MB, so back-to-back launches on one
//    buffer would partly hit L2 (decode never does: 28 layers of other weights run in between). Each variant cycles
//    through enough weight copies to stream >= 48 MB per cycle.
//  * Pairing: every round times every variant back to back (interleaved), several rounds; the speedup is the median
//    of per-round ratios, so clock / thermal drift hits both sides.
//  * Two launch modes: plain stream launches, and the same launches captured in a CUDA graph (the engine's decode path).
//
// build: see Makefile (links the standalone kernels/carthage_qlinear.cu W4 reference)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "../kernels/w3c_gemv.h"

void launch_qlinear(int bits, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* qw,
                    const __half* scales, const __half* offsets, const __half* bias, __half* y, int M, int N, int K,
                    int group, cudaStream_t st);

#define CK(x)                                                                                     \
    do {                                                                                          \
        cudaError_t e_ = (x);                                                                     \
        if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } \
    } while (0)

struct Shape { const char* name; int K, N; };

template <class T>
T* dev_copy(const std::vector<T>& h) {
    T* d; CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

// ---- host-side W3 packing (inverse of the kernel's operand extraction) ----
static std::vector<uint32_t> pack_w3(const std::vector<uint8_t>& u, int K, int N) {  // u [K][N] in 0..6
    std::vector<uint32_t> w((size_t)K / 64 * 6 * N, 0u);
    for (int c = 0; c < K / 64; ++c)
        for (int n = 0; n < N; ++n)
            for (int kk = 0; kk < 64; ++kk) {
                const uint32_t q = u[(size_t)(c * 64 + kk) * N + n];
                const int j = kk / 4, b = kk % 4;
                w[(size_t)(c * 6 + j / 4) * N + n] |= (q & 3u) << (8 * b + 2 * (j % 4));
                w[(size_t)(c * 6 + 4 + j / 8) * N + n] |= ((q >> 2) & 1u) << (8 * b + j % 8);
            }
    return w;
}

struct Variant { std::string name; double bytes; };

int main(int argc, char** argv) {
    const int rounds = argc > 1 ? atoi(argv[1]) : 9, iters = argc > 2 ? atoi(argv[2]) : 100;
    const Shape shapes[] = {{"down 3072->1024", 3072, 1024}, {"gate/up 1024->3072", 1024, 3072},
                            {"q 1024->2048", 1024, 2048},    {"o 2048->1024", 2048, 1024},
                            {"k 1024->1024", 1024, 1024}};
    const double fracs[] = {0.01, 0.02, 0.04};
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    printf("# device %s, SMs %d, L2 %d KB; rounds %d x %d launches per variant\n", prop.name,
           prop.multiProcessorCount, prop.l2CacheSize / 1024, rounds, iters);
    std::mt19937 rng(1234);
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    int fail = 0;

    for (const Shape& s : shapes) {
        const int K = s.K, N = s.N, nch = K / 64;
        // activations (engine format)
        std::vector<int8_t> a8(K); std::vector<float> xs(nch); std::vector<int32_t> asum(nch, 0);
        std::uniform_int_distribution<int> di(-127, 127);
        std::uniform_real_distribution<float> dr(0.002f, 0.02f);
        for (int k = 0; k < K; ++k) { a8[k] = (int8_t)di(rng); asum[k / 64] += a8[k]; }
        for (auto& v : xs) v = dr(rng);
        std::vector<int32_t> a32(K / 4); memcpy(a32.data(), a8.data(), K);
        // W3 codes and scales
        std::vector<uint8_t> u((size_t)K * N); std::uniform_int_distribution<int> du(0, 6);
        for (auto& v : u) v = (uint8_t)du(rng);
        std::vector<__half> s3((size_t)nch * N); std::vector<float> s3f(s3.size());
        for (size_t i = 0; i < s3.size(); ++i) { s3[i] = __float2half(dr(rng)); s3f[i] = __half2float(s3[i]); }
        const auto qw3 = pack_w3(u, K, N);
        // W4 (production kernel; random words, scale+offset)
        std::vector<uint32_t> qw4((size_t)K / 8 * N); for (auto& v : qw4) v = rng();
        std::vector<__half> s4((size_t)nch * N), o4((size_t)nch * N);
        for (size_t i = 0; i < s4.size(); ++i) { s4[i] = __float2half(dr(rng)); o4[i] = __float2half(-dr(rng)); }

        const double b4 = (double)qw4.size() * 4 + 2.0 * s4.size() * 2, b3 = (double)qw3.size() * 4 + s3.size() * 2;
        const int copies = std::max(2, (int)std::ceil(48e6 / b3));
        std::vector<uint32_t*> d_qw3(copies), d_qw4(copies);
        std::vector<__half*> d_s3(copies), d_s4(copies), d_o4(copies);
        for (int c = 0; c < copies; ++c) {
            d_qw3[c] = dev_copy(qw3); d_s3[c] = dev_copy(s3);
            d_qw4[c] = dev_copy(qw4); d_s4[c] = dev_copy(s4); d_o4[c] = dev_copy(o4);
        }
        int32_t* d_a = dev_copy(a32); float* d_xs = dev_copy(xs); int32_t* d_asum = dev_copy(asum);
        __half* d_y; CK(cudaMalloc(&d_y, N * sizeof(__half)));

        // corrections at each budget (sorted random channels, random int8 residuals, per-channel scales)
        struct Corr { int n; int32_t* idx; float* rs; std::vector<uint32_t*> rq; std::vector<int32_t> hidx;
                      std::vector<float> hrs; std::vector<int8_t> hr; };
        std::vector<Corr> corrs;
        for (double f : fracs) {
            Corr c; c.n = (int)std::lround(f * K);
            std::vector<int> perm(K); for (int i = 0; i < K; ++i) perm[i] = i;
            std::shuffle(perm.begin(), perm.end(), rng);
            c.hidx.assign(perm.begin(), perm.begin() + c.n); std::sort(c.hidx.begin(), c.hidx.end());
            c.hrs.resize(c.n); for (auto& v : c.hrs) v = dr(rng) * 0.1f;
            const int npad = (c.n + 3) & ~3;
            c.hr.assign((size_t)npad * N, 0);
            for (int j = 0; j < c.n; ++j) for (int n = 0; n < N; ++n) c.hr[(size_t)j * N + n] = (int8_t)di(rng);
            std::vector<uint32_t> packed((size_t)npad / 4 * N);
            for (int t = 0; t < npad / 4; ++t) for (int n = 0; n < N; ++n) {
                uint32_t w = 0; for (int i = 0; i < 4; ++i) w |= (uint32_t)(uint8_t)c.hr[(size_t)(4 * t + i) * N + n] << (8 * i);
                packed[(size_t)t * N + n] = w;
            }
            c.idx = dev_copy(c.hidx); c.rs = dev_copy(c.hrs);
            c.rq.resize(copies); for (int k = 0; k < copies; ++k) c.rq[k] = dev_copy(packed);
            corrs.push_back(std::move(c));
        }

        auto w3args = [&](int copy, const Corr* c) {
            W3Args p{d_a, d_xs, d_asum, d_qw3[copy], d_s3[copy], d_y, N, K, nullptr, nullptr, nullptr, 0};
            if (c) { p.idx = c->idx; p.rscale = c->rs; p.rq = c->rq[copy]; p.n_sel = c->n; }
            return p;
        };

        // ---- correctness vs double-precision CPU reference ----
        auto check = [&](const char* tag, const Corr* c, W3Mode mode) {
            CK(cudaMemsetAsync(d_y, 0, N * 2, st));
            launch_w3_gemv(w3args(0, c), mode, st);
            std::vector<__half> y(N);
            CK(cudaMemcpyAsync(y.data(), d_y, N * 2, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st)); CK(cudaGetLastError());
            double maxerr = 0, maxref = 0;
            for (int n = 0; n < N; ++n) {
                double r = 0;
                for (int ch = 0; ch < nch; ++ch) {
                    long long is = 0;
                    for (int kk = 0; kk < 64; ++kk) is += (long long)a8[ch * 64 + kk] * u[(size_t)(ch * 64 + kk) * N + n];
                    const double sc = s3f[(size_t)ch * N + n];
                    r += xs[ch] * (sc * is - 3.0 * sc * asum[ch]);
                }
                if (c) for (int j = 0; j < c->n; ++j) {
                    const int k = c->hidx[j];
                    r += (double)xs[k >> 6] * a8[k] * c->hrs[j] * c->hr[(size_t)j * N + n];
                }
                maxerr = std::max(maxerr, std::fabs(__half2float(y[n]) - r));
                maxref = std::max(maxref, std::fabs(r));
            }
            const bool ok = maxerr <= 2e-3 * maxref + 1e-6;  // fp32 accumulation + fp16 output rounding
            printf("#   check %-26s max|err| %.3e  max|ref| %.3e  rel %.2e  %s\n", tag, maxerr, maxref,
                   maxerr / maxref, ok ? "OK" : "FAIL");
            fail += !ok;
        };
        printf("\n## %s  (W4 %.0f KB, W3 %.0f KB, %d copies)\n", s.name, b4 / 1024, b3 / 1024, copies);
        check("w3 base", nullptr, W3Mode::kBaseOnly);
        for (auto& c : corrs) {
            char t[64];
            snprintf(t, sizeof t, "w3+c fused n=%d", c.n); check(t, &c, W3Mode::kFused);
            snprintf(t, sizeof t, "w3+c 2nd-kernel n=%d", c.n); check(t, &c, W3Mode::kSecondKernel);
        }

        // ---- variants ----
        std::vector<Variant> vars;
        std::vector<std::function<void(int)>> fns;
        vars.push_back({"W4 shipped kernel", b4});
        fns.push_back([&](int k) {
            launch_qlinear(4, d_a, d_xs, d_asum, d_qw4[k], d_s4[k], d_o4[k], nullptr, d_y, 1, N, K, 64, st); });
        vars.push_back({"W3 base", b3});
        fns.push_back([&](int k) { launch_w3_gemv(w3args(k, nullptr), W3Mode::kBaseOnly, st); });
        for (auto& c : corrs) {
            const int npad = (c.n + 3) & ~3;
            const double bc = b3 + (double)npad * N + c.n * 8.0;
            char t[64];
            snprintf(t, sizeof t, "W3+C fused %.0f%% (n=%d)", 100.0 * c.n / K, c.n);
            vars.push_back({t, bc});
            const Corr* cp = &c;
            fns.push_back([&, cp](int k) { launch_w3_gemv(w3args(k, cp), W3Mode::kFused, st); });
            snprintf(t, sizeof t, "W3+C 2-kernel %.0f%% (n=%d)", 100.0 * c.n / K, c.n);
            vars.push_back({t, bc});
            fns.push_back([&, cp](int k) { launch_w3_gemv(w3args(k, cp), W3Mode::kSecondKernel, st); });
        }
        const int V = (int)vars.size();

        for (int graph = 0; graph < 2; ++graph) {
            std::vector<cudaGraphExec_t> execs(V, nullptr);
            if (graph) for (int v = 0; v < V; ++v) {
                cudaGraph_t g;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                for (int i = 0; i < iters; ++i) fns[v](i % copies);
                CK(cudaStreamEndCapture(st, &g));
                CK(cudaGraphInstantiate(&execs[v], g, 0));
                CK(cudaGraphDestroy(g));
            }
            auto run = [&](int v) {
                if (graph) CK(cudaGraphLaunch(execs[v], st));
                else for (int i = 0; i < iters; ++i) fns[v](i % copies);
            };
            for (int v = 0; v < V; ++v) run(v);  // warm-up
            CK(cudaStreamSynchronize(st));
            std::vector<std::vector<double>> us(V);
            cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            for (int r = 0; r < rounds; ++r)
                for (int v0 = 0; v0 < V; ++v0) {
                    const int v = (v0 + r) % V;  // rotate the order every round
                    CK(cudaEventRecord(e0, st)); run(v); CK(cudaEventRecord(e1, st));
                    CK(cudaEventSynchronize(e1));
                    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
                    us[v].push_back(ms * 1e3 / iters);
                }
            printf("# mode: %s\n", graph ? "CUDA graph" : "stream launches");
            printf("  %-28s %9s %9s %9s %10s\n", "variant", "med us", "p95 us", "GB/s", "vs W4");
            for (int v = 0; v < V; ++v) {
                std::vector<double> t = us[v], ratio;
                for (int r = 0; r < rounds; ++r) ratio.push_back(us[0][r] / us[v][r]);
                std::sort(t.begin(), t.end()); std::sort(ratio.begin(), ratio.end());
                const double med = t[rounds / 2], p95 = t[std::min(rounds - 1, (int)std::ceil(0.95 * rounds) - 1)];
                printf("  %-28s %9.2f %9.2f %9.1f %9.3fx\n", vars[v].name.c_str(), med, p95,
                       vars[v].bytes / med / 1e3, ratio[rounds / 2]);
                printf("@json {\"shape\":\"%s\",\"mode\":\"%s\",\"variant\":\"%s\",\"med_us\":%.3f,\"p95_us\":%.3f,"
                       "\"bytes\":%.0f,\"speedup_vs_w4\":%.4f}\n", s.name, graph ? "graph" : "stream",
                       vars[v].name.c_str(), med, p95, vars[v].bytes, ratio[rounds / 2]);
            }
            for (auto e : execs) if (e) cudaGraphExecDestroy(e);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        for (int c = 0; c < copies; ++c) {
            cudaFree(d_qw3[c]); cudaFree(d_s3[c]); cudaFree(d_qw4[c]); cudaFree(d_s4[c]); cudaFree(d_o4[c]);
        }
        for (auto& c : corrs) { cudaFree(c.idx); cudaFree(c.rs); for (auto p : c.rq) cudaFree(p); }
        cudaFree(d_a); cudaFree(d_xs); cudaFree(d_asum); cudaFree(d_y);
    }
    printf("\n# correctness failures: %d\n", fail);
    return fail ? 2 : 0;
}
