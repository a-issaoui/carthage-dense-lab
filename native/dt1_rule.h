// N5 G196: the DT1F (FP16 cache) attention schedule from a cost model; tools/dt1_rule.py is the reference and the two
// must agree bit for bit (tests/test_dt1_rule.py): the same operations in the same order, strict comparisons, the first
// candidate kept on a tie. The schedule is the two-class form the engine launches: the short class (gb query heads per
// block, at most parts_short parts, one per tpp_short KV tiles of the row's position) below sw, the long class (the
// whole group, parts_long parts) from it (sw 0: no long class). Inputs are only the SM count, the DRAM peak, the blocks
// per SM of each GB (occupancy API), H and KVH, so the same GPU and model always get the same schedule (P sets the sum
// order). Model, coefficients and their provenance: tools/dt1_rule.py.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

struct Dt1fSchedule {
    bool ok = false;  // false: DT1F not eligible (G < 2, a G not compiled, no occupancy)
    int gb_short = 0, parts_short = 1, tpp_short = 1, sw = 0, parts_long = 1;
    double objective = 0;
};

// GCC here defaults to x86-64-v3 and would fuse a * b + c into FMAs (1-ulp differences from the Python reference, which
// can flip a near-tie and so change P): the rule is compiled without contraction wherever it is included.
#if defined(__clang__)
#define DT1_RULE_EXACT
#define DT1_RULE_BODY _Pragma("clang fp contract(off)")
#elif defined(__GNUC__)
#define DT1_RULE_EXACT __attribute__((optimize("fp-contract=off")))
#define DT1_RULE_BODY
#else
#define DT1_RULE_EXACT
#define DT1_RULE_BODY
#endif

namespace dt1_rule {
constexpr int kGbs[] = {1, 2, 4, 6, 7, 8};  // compiled DT1 group sizes (kernels/carthage_decode_tiled.cu)
constexpr int kNGbs = 6, kMaxP = 32, kMaxTpp = 64;
constexpr double kTileBytes = 64.0 * 128 * 2 * 2;
// v1 (2026-11-09): GTX 1650, research/n5/results/g196_sweep, fitted by choice regret (tools/dt1_rule.py COEF)
constexpr double a = 0.997572, b = 0.679322, s = 9.88144, eff = 0.847785, m0 = 0.848277, m1 = 0.0718599,
                 c0 = 3.12497, dup = 0.987734, bb = 0.875235, m2 = 0.182981, L = 2.06766, w2 = 0.373369,
                 mp = 1.88578;

// 128 .. 32,768 on a quarter-octave log grid, round(64 x 2^(k / 4)) for k = 4 .. 36: part of the rule's definition, a
// literal so that no rounding mode can move it (Codex G196 r2)
inline std::vector<int> grid() { return {128, 152, 181, 215, 256, 304, 362, 431, 512, 609, 724, 861, 1024, 1218, 1448, 1722, 2048, 2435, 2896, 3444, 4096, 4871, 5793, 6889, 8192, 9742, 11585, 13777, 16384, 19484, 23170, 27554, 32768}; }

DT1_RULE_EXACT inline double launch_us(int sms, double peak_bpus, int bps, int kvh, int g, int t, int gb, int p) {
    DT1_RULE_BODY
    const long long w = (long long)bps * sms;  // 64-bit: blocks of huge SM / head counts (Codex G196 #2)
    const int nt = (t + 63) / 64;
    p = std::min(p, nt);
    const int tpp = (nt + p - 1) / p;
    long long left = (long long)kvh * (g / gb) * p;
    const double tl = std::max(L, a + b * gb) * (1.0 + bb * (bps - 1));
    double tot = 0.0;
    bool first = true;
    while (left > 0) {
        const long long n = std::min(left, w);
        left -= n;
        if (!first) tot += w2;
        first = false;
        const double dram = (double)n * kTileBytes / (peak_bpus * eff) * (gb == g ? 1.0 : dup);
        tot += s + tpp * std::max(tl, dram);
    }
    const double merge = p > 1 ? (m0 + mp * p + (gb >= 4 ? m1 : m2) * p * gb) : 0.0;
    return c0 + tot + merge;
}

inline int short_parts(int pmax, int tpp, int t) { return std::min(pmax, std::max(1, ((t + 63) / 64 + tpp - 1) / tpp)); }
}  // namespace dt1_rule

// bps[i]: blocks per SM of GB = dt1_rule::kGbs[i] (0 = not launchable)
// mem_khz / bus_bits: cudaDevAttrMemoryClockRate / cudaDevAttrGlobalMemoryBusWidth (integers, so the engine and the
// reference compute the same peak)
DT1_RULE_EXACT inline Dt1fSchedule dt1f_schedule(int sms, int mem_khz, int bus_bits, const int (&bps)[dt1_rule::kNGbs], int h,
                                                int kvh) {
    DT1_RULE_BODY
    using namespace dt1_rule;
    Dt1fSchedule r;
    if (kvh < 1 || h % kvh || sms < 1 || mem_khz < 1 || bus_bits < 8) return r;
    const int g = h / kvh;
    int gi = -1;
    for (int i = 0; i < kNGbs; ++i)
        if (kGbs[i] == g) gi = i;
    if (g < 2 || gi < 0 || bps[gi] < 1) return r;
    const double peak = 2.0 * mem_khz * bus_bits / 8.0 / 1000.0;  // bytes per us (DDR: two transfers a clock)
    std::vector<int> gbs, gbps;
    for (int i = 0; i < kNGbs; ++i)
        if (kGbs[i] <= g && g % kGbs[i] == 0 && bps[i] >= 1) gbs.push_back(kGbs[i]), gbps.push_back(bps[i]);
    const std::vector<int> T = grid();
    const int n = (int)T.size(), ng = (int)gbs.size();
    std::vector<double> wt(n);
    wt[0] = T[0];
    for (int i = 1; i < n; ++i) wt[i] = T[i] - T[i - 1];
    std::vector<double> cost((size_t)ng * kMaxP * n);  // [gb][p - 1][j]
    auto C = [&](int k, int p, int j) -> double& { return cost[((size_t)k * kMaxP + (p - 1)) * n + j]; };
    for (int k = 0; k < ng; ++k)
        for (int p = 1; p <= kMaxP; ++p)
            for (int j = 0; j < n; ++j) C(k, p, j) = launch_us(sms, peak, gbps[k], kvh, g, T[j], gbs[k], p);
    std::vector<double> cb(n);
    double acc = 0.0;
    for (int j = 0; j < n; ++j) {
        double m = INFINITY;
        for (int k = 0; k < ng; ++k)
            for (int p = 1; p <= kMaxP; ++p) m = std::min(m, C(k, p, j));
        acc += wt[j] * m;
        cb[j] = acc;
    }
    std::vector<double> inv_tail(n + 1, 0.0);
    for (int i = n - 1; i >= 0; --i) inv_tail[i] = inv_tail[i + 1] + 1.0 / cb[i];
    const int kg = ng - 1;  // the whole group is the largest GB
    std::vector<double> long_tail((size_t)kMaxP * (n + 1), 0.0), cl(n);
    for (int p = 1; p <= kMaxP; ++p) {
        acc = 0.0;
        for (int j = 0; j < n; ++j) acc += wt[j] * C(kg, p, j), cl[j] = acc;
        for (int i = 0; i < n; ++i) {
            const double base = i > 0 ? cl[i - 1] : 0.0;
            double sum = 0.0;
            for (int j = i; j < n; ++j) sum += (cl[j] - base) / cb[j];
            long_tail[(size_t)(p - 1) * (n + 1) + i] = sum;
        }
    }
    struct Short { int gb, pmax, tpp; std::vector<double> ps, head; };
    std::vector<Short> shorts;
    for (int k = 0; k < ng; ++k)
        for (int pmax = 1; pmax <= kMaxP; ++pmax)
            for (int tpp = 1; tpp <= kMaxTpp; ++tpp) {
                Short x{gbs[k], pmax, tpp, std::vector<double>(n), std::vector<double>(n + 1, 0.0)};
                acc = 0.0;
                for (int j = 0; j < n; ++j) acc += wt[j] * C(k, short_parts(pmax, tpp, T[j]), j), x.ps[j] = acc;
                for (int i = 1; i <= n; ++i) x.head[i] = x.head[i - 1] + x.ps[i - 1] / cb[i - 1];
                shorts.push_back(std::move(x));
            }
    bool have = false;
    double best = 0;
    int bsi = -1, bl = 1, bi = 0;
    for (int i = 0; i <= n; ++i) {  // the switch before grid point i (i = n: no long class)
        int si = -1;
        double sv = 0.0;
        if (i > 0)
            for (int q = 0; q < (int)shorts.size(); ++q) {
                const double v = shorts[q].head[i] + shorts[q].ps[i - 1] * inv_tail[i];
                if (si < 0 || v < sv) si = q, sv = v;
            }
        int lp = 1;
        double lv = 0.0;
        if (i < n)
            for (int p = 1; p <= kMaxP; ++p) {
                const double v = long_tail[(size_t)(p - 1) * (n + 1) + i];
                if (p == 1 || v < lv) lp = p, lv = v;
            }
        const double tot = (sv + lv) / n;
        if (!have || tot < best) have = true, best = tot, bsi = si, bl = lp, bi = i;
    }
    r.ok = true;
    if (bsi >= 0) r.gb_short = shorts[bsi].gb, r.parts_short = shorts[bsi].pmax, r.tpp_short = shorts[bsi].tpp;
    else r.gb_short = g, r.parts_short = 1, r.tpp_short = 1;
    r.sw = bi < n ? T[bi] : 0;
    r.parts_long = bl;
    r.objective = best;
    return r;
}
