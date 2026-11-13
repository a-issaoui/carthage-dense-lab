// N5 G326 / G328: the 7B's CPU low-plane residual (native/cpu_residual.cpp, the engine's own kernel, linked as is) on
// synthetic planes of the 7B's shapes.
//   residual_bench check                    exactness vs a scalar reference (M 1..16, two shapes); exit 1 on a miss
//   residual_bench pass M REPS              one verify pass: 20 uncached layers x qkv / o / gate-up / down, every plane
//                                           distinct (656 MB of planes + scales: DRAM-bound, as in decode)
//   residual_bench cache M REPS             the qkv plane (2.3 MB) again and again: each thread's share sits in its L2
// One JSON line per mode: ms per pass (or per call), plane + scale bytes, GB/s plane-equivalent, threads.
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace carthage {
void residual_tables(const int8_t* x, int M, int K, uint8_t* tl, uint8_t* th);
void residual_gemv(const uint8_t* lo, const uint16_t* s16, int N, int K, int M, const uint8_t* tl, const uint8_t* th,
                   const float* xs, float* y);
}  // namespace carthage

namespace {

struct Shape { int N, K; };
// Qwen2.5-7B: hidden 3,584, 4 KV heads x 128, intermediate 18,944 (gate + up fused)
const Shape kLayer[4] = {{4608, 3584}, {3584, 3584}, {37888, 3584}, {3584, 18944}};
constexpr int kLayers = 20;  // the uncached layers of a verify pass (FIXES G213)

struct Plane {
    std::vector<uint8_t> lo;
    std::vector<uint16_t> s16;
    int N, K;
};

uint16_t half_of(float f) {  // fp32 -> fp16 bits, normal range only (the scales here are in [0.25, 1])
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t e = ((u >> 23) & 0xFF) - 127 + 15, m = (u >> 13) & 0x3FF;
    return (uint16_t)(((u >> 16) & 0x8000) | (e << 10) | m);
}

float float_of(uint16_t h) {
    const uint32_t e = (h >> 10) & 0x1F, m = h & 0x3FF;
    const uint32_t u = ((uint32_t)(h & 0x8000) << 16) | ((e - 15 + 127) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

Plane make(int N, int K, std::mt19937& g) {
    Plane p{std::vector<uint8_t>((size_t)N * K / 8), std::vector<uint16_t>((size_t)(K / 128) * N), N, K};
    for (auto& b : p.lo) b = (uint8_t)g();
    std::uniform_real_distribution<float> u(0.25f, 1.f);
    for (auto& s : p.s16) s = half_of(u(g));
    return p;
}

// bit k of row n in the layout [K/64][N/32][16 groups][16 bytes] (tools/convert_bpts.py lo_plane): within a 64 x 32
// block, group q holds 4 k-values (k = 4q .. 4q+3) of the 32 rows as nibbles: byte j holds row j's nibble in the low 4
// bits and row j+16's in the high 4 bits; nibble bit i = k 4q+i
int bit(const Plane& p, int n, int k) {
    const int c = k / 64, nb = n / 32, r = n % 32, q = (k % 64) / 4, i = k % 4;
    const uint8_t b = p.lo[(((size_t)c * (p.N / 32) + nb) * 16 + q) * 16 + (r % 16)];
    return ((r < 16 ? b : b >> 4) >> i) & 1;
}

int check() {
    std::mt19937 g(7);
    int bad = 0;
    for (const Shape sh : {Shape{64, 256}, Shape{96, 512}}) {
        const Plane p = make(sh.N, sh.K, g);
        for (int M = 1; M <= 16; ++M) {
            std::vector<int8_t> x((size_t)M * sh.K);
            for (auto& v : x) v = (int8_t)(g() % 255 - 127);
            std::vector<float> xs((size_t)M * (sh.K / 64));
            for (auto& v : xs) v = 0.01f + (float)(g() % 1000) / 1e4f;
            std::vector<uint8_t> tl((size_t)M * sh.K / 4 * 16), th(tl.size());
            std::vector<float> y((size_t)M * sh.N);
            carthage::residual_tables(x.data(), M, sh.K, tl.data(), th.data());
            carthage::residual_gemv(p.lo.data(), p.s16.data(), sh.N, sh.K, M, tl.data(), th.data(), xs.data(), y.data());
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < sh.N; ++n) {
                    double want = 0;
                    for (int c = 0; c < sh.K / 64; ++c) {
                        long dot = 0;
                        for (int k = c * 64; k < c * 64 + 64; ++k) dot += (long)x[(size_t)m * sh.K + k] * bit(p, n, k);
                        want += (double)xs[(size_t)m * (sh.K / 64) + c] * float_of(p.s16[(size_t)(c / 2) * sh.N + n]) * dot;
                    }
                    const double got = y[(size_t)m * sh.N + n];
                    if (std::fabs(got - want) > 1e-4 * (1 + std::fabs(want))) {
                        if (bad++ < 5) std::fprintf(stderr, "N %d K %d M %d n %d: %g vs %g\n", sh.N, sh.K, M, n, got, want);
                    }
                }
        }
    }
    // the timed 7B shapes, sampled (review r1 #2): M 4, columns at block edges and the last one, every k (so the last
    // 128-k scale group too)
    for (const Shape sh : kLayer) {
        const Plane p = make(sh.N, sh.K, g);
        const int M = 4;
        std::vector<int8_t> x((size_t)M * sh.K);
        for (auto& v : x) v = (int8_t)(g() % 255 - 127);
        std::vector<float> xs((size_t)M * (sh.K / 64));
        for (auto& v : xs) v = 0.01f + (float)(g() % 1000) / 1e4f;
        std::vector<uint8_t> tl((size_t)M * sh.K / 4 * 16), th(tl.size());
        std::vector<float> y((size_t)M * sh.N);
        carthage::residual_tables(x.data(), M, sh.K, tl.data(), th.data());
        carthage::residual_gemv(p.lo.data(), p.s16.data(), sh.N, sh.K, M, tl.data(), th.data(), xs.data(), y.data());
        for (const int n : {0, 15, 16, 31, 32, sh.N / 2 + 17, sh.N - 33, sh.N - 17, sh.N - 1})
            for (int m = 0; m < M; ++m) {
                double want = 0;
                for (int c = 0; c < sh.K / 64; ++c) {
                    long dot = 0;
                    for (int k = c * 64; k < c * 64 + 64; ++k) dot += (long)x[(size_t)m * sh.K + k] * bit(p, n, k);
                    want += (double)xs[(size_t)m * (sh.K / 64) + c] * float_of(p.s16[(size_t)(c / 2) * sh.N + n]) * dot;
                }
                const double got = y[(size_t)m * sh.N + n];
                if (std::fabs(got - want) > 1e-4 * (1 + std::fabs(want))) {
                    if (bad++ < 5) std::fprintf(stderr, "N %d K %d M %d n %d: %g vs %g\n", sh.N, sh.K, M, n, got, want);
                }
            }
    }
    std::printf("{\"mode\": \"check\", \"mismatches\": %d}\n", bad);
    return bad ? 1 : 0;
}

int run(const std::string& mode, int M, int reps) {
    std::mt19937 g(1);
    std::vector<Plane> planes;
    if (mode == "pass") {
        for (int l = 0; l < kLayers; ++l)
            for (const Shape& s : kLayer) planes.push_back(make(s.N, s.K, g));
    } else {
        planes.push_back(make(kLayer[0].N, kLayer[0].K, g));
    }
    double bytes = 0;
    int kmax = 0, nmax = 0;
    for (const Plane& p : planes) {
        bytes += (double)p.lo.size() + 2.0 * p.s16.size();
        kmax = std::max(kmax, p.K);
        nmax = std::max(nmax, p.N);
    }
    std::vector<int8_t> x((size_t)M * kmax);
    for (auto& v : x) v = (int8_t)(g() % 255 - 127);
    std::vector<float> xs((size_t)M * (kmax / 64), 0.01f), y((size_t)M * nmax);
    std::vector<uint8_t> tl((size_t)M * kmax / 4 * 16), th(tl.size());
    auto once = [&] {
        for (const Plane& p : planes) {
            carthage::residual_tables(x.data(), M, p.K, tl.data(), th.data());
            carthage::residual_gemv(p.lo.data(), p.s16.data(), p.N, p.K, M, tl.data(), th.data(), xs.data(), y.data());
        }
    };
    const int inner = mode == "pass" ? 1 : 100;  // a cache-resident call is ~0.1 ms: time 100 per sample
    for (int w = 0; w < 2; ++w) once();         // warm-up: page faults, the L2 fill
    std::vector<double> ms;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < inner; ++i) once();
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / inner);
    }
    std::sort(ms.begin(), ms.end());
    const double med = ms[ms.size() / 2];
    std::printf("{\"mode\": \"%s\", \"M\": %d, \"threads\": %d, \"reps\": %d, \"bytes\": %.0f, \"ms_median\": %.4f, "
                "\"ms_min\": %.4f, \"ms_max\": %.4f, \"gbps\": %.2f, \"y0\": %g}\n",
                mode.c_str(), M, omp_get_max_threads(), reps, bytes, med, ms.front(), ms.back(), bytes / med / 1e6, y[0]);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "check") return check();
    if ((mode == "pass" || mode == "cache") && argc == 4) {
        const int M = std::atoi(argv[2]), reps = std::atoi(argv[3]);
        if (M >= 1 && M <= 16 && reps >= 1) return run(mode, M, reps);
    }
    std::fprintf(stderr, "usage: residual_bench check | pass M REPS | cache M REPS   (M 1..16)\n");
    return 2;
}
