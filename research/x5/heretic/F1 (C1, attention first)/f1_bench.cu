// F1 GPU kill test (heretic/REPORT.md section 4, gate fixed before this harness was written):
//   pass  R16 L2048 <= 168 us per layer; R1 <= 13.5 us (ctx 512) and <= 42.4 us (ctx 2048); bitwise equality across R
//   kill  R16 L2048 > 269 us, either R1 time above its line, or any bit mismatch
// One attention layer of the probe kernel (cfa_probe.cu, unchanged) on random fp16 Q / K / V, Qwen2.5 1.5B (H 12,
// KVH 2) and 3B (H 16, KVH 2), head dim 128. Rows r = 0..R-1 sit at positions L-1+r (verify rows after an L-token
// context). Time: median of 200 timed launches (part + merge kernels) after 20 warm-ups, cudaEvent per launch.
// Bitwise checks: row 0 of an R16 launch vs the R1 launch at the same position, and R16 with RB 8 vs RB 32 (the row
// block, i.e. the prefill-style tiling); plus a max-abs-error check against a CPU fp64 reference (sanity only).
//   nvcc -O3 -std=c++17 -arch=sm_75 -o f1_bench f1_bench.cu && ./f1_bench
#include "cfa_probe.cu"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

constexpr int D = 128, TPS = 4, SPLIT = TPS * 64;

struct Bufs {
    __half *q, *k, *v, *out;
    int* vpos;
    float *pacc, *pml;
};

template <int RB>
static void launch(const Bufs& b, int R, int L, int H, int KVH, int Tmax) {
    const int G = H / KVH, NV = R * G, nsplit = (L - 1 + R + SPLIT) / SPLIT;
    const size_t sm = (size_t)(D * RB + 64 * D + 64 * RB) * sizeof(float);
    cfa_part_kernel<RB, TPS><<<dim3(KVH, nsplit, (NV + RB - 1) / RB), RB / 4 * 16, sm>>>(
        b.q, b.k, b.v, b.vpos, b.pacc, b.pml, NV, H, KVH, G, Tmax, 1.f / std::sqrt((float)D));
    cfa_merge_kernel<<<dim3(NV, KVH), D>>>(b.pacc, b.pml, b.out, NV, H, KVH, G, nsplit);
}

template <int RB>
static float time_us(const Bufs& b, int R, int L, int H, int KVH, int Tmax) {
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int i = 0; i < 20; ++i) launch<RB>(b, R, L, H, KVH, Tmax);
    std::vector<float> t;
    for (int i = 0; i < 200; ++i) {
        CK(cudaEventRecord(e0));
        launch<RB>(b, R, L, H, KVH, Tmax);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        t.push_back(ms * 1e3f);
    }
    CK(cudaGetLastError());
    std::sort(t.begin(), t.end());
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    return t[t.size() / 2];
}

// output rows of one launch: [R][H][D] fp16 bits
template <int RB>
static std::vector<uint16_t> run(const Bufs& b, int R, int L, int H, int KVH, int Tmax) {
    const int G = H / KVH;
    std::vector<int> vp(R * G);
    for (int i = 0; i < R * G; ++i) vp[i] = L - 1 + i / G;
    CK(cudaMemcpy(b.vpos, vp.data(), vp.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemset(b.out, 0xff, (size_t)R * H * D * sizeof(__half)));
    launch<RB>(b, R, L, H, KVH, Tmax);
    CK(cudaDeviceSynchronize());
    std::vector<uint16_t> o((size_t)R * H * D);
    CK(cudaMemcpy(o.data(), b.out, o.size() * 2, cudaMemcpyDeviceToHost));
    return o;
}

static float h2f(uint16_t h) { __half x; std::memcpy(&x, &h, 2); return __half2float(x); }

int main() {
    CK(cudaFuncSetAttribute(cfa_part_kernel<32, TPS>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
    CK(cudaFuncSetAttribute(cfa_part_kernel<8, TPS>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
    const int RMAX = 16, LMAX = 2048, Tmax = ((LMAX + RMAX + SPLIT - 1) / SPLIT + 1) * SPLIT;
    bool all_pass = true;
    for (auto [name, H] : {std::pair<const char*, int>{"1.5B", 12}, {"3B", 16}}) {
        const int KVH = 2;
        std::mt19937 rng(1);
        std::normal_distribution<float> nd(0.f, 1.f);
        auto fill = [&](size_t n, float sd) {
            std::vector<__half> h(n);
            for (auto& x : h) x = __float2half(nd(rng) * sd);
            return h;
        };
        const auto hq = fill((size_t)RMAX * H * D, 1.f), hk = fill((size_t)KVH * Tmax * D, 1.f),
                   hv = fill((size_t)KVH * Tmax * D, 1.f);
        Bufs b{};
        CK(cudaMalloc(&b.q, hq.size() * 2)); CK(cudaMalloc(&b.k, hk.size() * 2)); CK(cudaMalloc(&b.v, hv.size() * 2));
        CK(cudaMalloc(&b.out, (size_t)RMAX * H * D * 2)); CK(cudaMalloc(&b.vpos, RMAX * H * sizeof(int)));
        const size_t np = (size_t)KVH * RMAX * H * (Tmax / SPLIT);
        CK(cudaMalloc(&b.pacc, np * D * sizeof(float))); CK(cudaMalloc(&b.pml, np * 2 * sizeof(float)));
        CK(cudaMemcpy(b.q, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(b.k, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(b.v, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));

        for (int L : {512, 2048}) {
            // the R1 row, row 0 of R16 (RB 32 and RB 8): same position L-1, same query vector (q rows of r = 0)
            const auto o1 = run<8>(b, 1, L, H, KVH, Tmax), o16 = run<32>(b, 16, L, H, KVH, Tmax),
                       o16s = run<8>(b, 16, L, H, KVH, Tmax);
            size_t mis_r = 0, mis_rb = 0;
            for (size_t i = 0; i < (size_t)H * D; ++i) mis_r += o1[i] != o16[i];
            for (size_t i = 0; i < o16.size(); ++i) mis_rb += o16[i] != o16s[i];
            // CPU fp64 reference for every row of the R16 launch (sanity: catches a wrong kernel, not exactness)
            double maxerr = 0;
            const int G = H / KVH;
            for (int r = 0; r < 16; ++r)
                for (int h = 0; h < H; ++h) {
                    const int kvh = h / G, pos = L - 1 + r;
                    std::vector<double> s(pos + 1);
                    double mx = -1e300;
                    for (int t = 0; t <= pos; ++t) {
                        double a = 0;
                        for (int j = 0; j < D; ++j)
                            a += (double)__half2float(hq[((size_t)r * H + h) * D + j]) *
                                 __half2float(hk[((size_t)kvh * Tmax + t) * D + j]);
                        s[t] = a / std::sqrt((double)D);
                        mx = std::max(mx, s[t]);
                    }
                    double z = 0;
                    for (auto& x : s) z += (x = std::exp(x - mx));
                    for (int j = 0; j < D; ++j) {
                        double a = 0;
                        for (int t = 0; t <= pos; ++t) a += s[t] * __half2float(hv[((size_t)kvh * Tmax + t) * D + j]);
                        maxerr = std::max(maxerr, std::fabs(a / z - h2f(o16[((size_t)r * H + h) * D + j])));
                    }
                }
            const float t1 = time_us<8>(b, 1, L, H, KVH, Tmax), t16 = time_us<32>(b, 16, L, H, KVH, Tmax),
                        t16s = time_us<8>(b, 16, L, H, KVH, Tmax);
            const float r1_line = L == 512 ? 13.5f : 42.4f;
            const bool ok = mis_r == 0 && mis_rb == 0 && maxerr < 2e-2 && t1 <= r1_line && (L != 2048 || t16 <= 168.f);
            const bool kill = mis_r || mis_rb || t1 > r1_line || (L == 2048 && t16 > 269.f);
            all_pass &= ok;
            std::printf("%s L%d: R1 %.1f us (line %.1f) | R16 RB32 %.1f us, RB8 %.1f us%s | mismatches R1-vs-R16 %zu, "
                        "RB32-vs-RB8 %zu | max |err| vs fp64 %.2e | %s\n",
                        name, L, t1, r1_line, t16, t16s, L == 2048 ? " (pass <= 168, kill > 269)" : "", mis_r, mis_rb,
                        maxerr, kill ? "KILL" : ok ? "pass" : "between");
        }
        CK(cudaFree(b.q)); CK(cudaFree(b.k)); CK(cudaFree(b.v)); CK(cudaFree(b.out)); CK(cudaFree(b.vpos));
        CK(cudaFree(b.pacc)); CK(cudaFree(b.pml));
    }
    std::printf("F1 verdict: %s\n", all_pass ? "PASS (kernel gate; engine integration and quality gates remain)"
                                             : "NOT PASS (see per-row KILL / between)");
    return 0;
}
