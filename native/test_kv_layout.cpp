// N5 G208 stage 1, tests first (research/n5/plans/2026-11-11_g208_stage1_design.md; research/n5/results/g208/tests_first.md).
// Host only, no GPU. Three sections, each on a header stage 1 adds; until that header exists its section prints
// "NOT IMPLEMENTED: <header>" and exits 3 (tests/test_bpts_kv8v_host.py turns that into an expected failure).
//   build/test_kv_layout layout   KvLayout (native/kv_layout.h, design D.1, amendment 7): explicit size_t offsets of
//                                 (layer, slot, head, pos, element / group), first / last element, a hand formula,
//                                 disjoint in-bounds rows, the overflow / D / N refusals, slot_s == slot_kv / 32
//   build/test_kv_layout parts    dt1_parts (native/dt1_parts.h, design C.5, FIXES G231): the one DT1 part rule both
//                                 engines call: PS = max(1, sms / (2 KVH)), PL = min(32, max(1, bps) * sms / KVH),
//                                 MINPOS = override ? override : 1024
//   build/test_kv_layout score    score_row (native/bpts_score.h, FIXES G236): the one row-NLL helper of ppl / ppllong
//                                 (/ specplain's finite check): ppllong's arithmetic, and a non-finite logit throws
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

[[maybe_unused]] static int bad = 0;
[[maybe_unused]] static void check(bool ok, const std::string& what) {
    if (!ok) {
        printf("FAIL %s\n", what.c_str());
        ++bad;
    }
}

#if __has_include("kv_layout.h")
#include "kv_layout.h"
static int layout() {
    using carthage::KvLayout;
    struct Shape { int L, slots, KVH, N, D; };
    for (const Shape& s : {Shape{28, 3, 4, 13696, 128}, Shape{3, 2, 1, 130, 64}, Shape{28, 1, 4, 10240, 128}}) {
        const KvLayout k = KvLayout::make(s.L, s.slots, s.KVH, s.N, s.D);
        const std::string at = "L " + std::to_string(s.L) + " slots " + std::to_string(s.slots) + " KVH " +
                               std::to_string(s.KVH) + " N " + std::to_string(s.N) + " D " + std::to_string(s.D);
        const size_t rows = (size_t)s.slots * s.KVH * s.N, NG = (size_t)s.D / 32;
        check(k.NG == (int)NG, at + ": NG");
        check(k.rows_layer() == rows, at + ": rows_layer");
        check(k.layer_kv() == rows * s.D && k.layer_s() == rows * NG, at + ": layer strides");
        check(k.k_off(0, 0, 0, 0, 0) == 0 && k.s_off(0, 0, 0, 0, 0) == 0, at + ": first element");
        check(k.k_off(s.L - 1, s.slots - 1, s.KVH - 1, s.N - 1, s.D - 1) == (size_t)s.L * rows * s.D - 1, at + ": last K");
        check(k.v_off(s.L - 1, s.slots - 1, s.KVH - 1, s.N - 1, s.D - 1) == (size_t)s.L * rows * s.D - 1, at + ": last V");
        check(k.s_off(s.L - 1, s.slots - 1, s.KVH - 1, s.N - 1, (int)NG - 1) == (size_t)s.L * rows * NG - 1, at + ": last S");
        for (int sl = 0; sl < s.slots; ++sl) {
            check(k.slot_kv(sl) == (size_t)sl * s.KVH * s.N * s.D, at + ": slot_kv = the fp16 kv_off_");
            check(k.slot_s(sl) == k.slot_kv(sl) / 32, at + ": slot_s = slot_kv / 32 (v1's implicit rule, now asserted)");
        }
        // the hand formula at a spread of points: ((li * rows + (s * KVH + h) * N + p) * D + j
        const int lis[] = {0, s.L / 2, s.L - 1}, ps[] = {0, 1, s.N / 2, s.N - 2, s.N - 1};
        for (int li : lis)
            for (int sl = 0; sl < s.slots; ++sl)
                for (int h : {0, s.KVH - 1})
                    for (int p : ps) {
                        const size_t r = (size_t)li * rows + ((size_t)sl * s.KVH + h) * s.N + p;
                        check(k.row(sl, h, p) == ((size_t)sl * s.KVH + h) * s.N + p, at + ": row");
                        check(k.k_off(li, sl, h, p, 5) == r * s.D + 5, at + ": k_off formula");
                        check(k.s_off(li, sl, h, p, (int)NG - 1) == r * NG + NG - 1, at + ": s_off formula");
                        // a per-layer view (kc_[li] = slab + layer_kv() * li) indexes like today's per-layer allocation
                        check(k.k_off(li, sl, h, p, 0) == li * k.layer_kv() + k.row(sl, h, p) * s.D, at + ": per-layer view");
                        check(k.s_off(li, sl, h, p, 0) == li * k.layer_s() + k.row(sl, h, p) * NG, at + ": per-layer scale view");
                    }
    }
    {  // every (layer, slot, head, pos) row is in bounds and no two overlap (the small odd shape, exhaustively)
        const KvLayout k = KvLayout::make(3, 2, 1, 130, 64);
        std::vector<unsigned char> kseen(k.layer_kv() * 3, 0), sseen(k.layer_s() * 3, 0);
        bool ok = true;
        for (int li = 0; li < 3; ++li)
            for (int sl = 0; sl < 2; ++sl)
                for (int p = 0; p < 130; ++p) {
                    for (int j = 0; j < 64; ++j) ok &= k.k_off(li, sl, 0, p, j) < kseen.size() && !kseen[k.k_off(li, sl, 0, p, j)]++;
                    for (int g = 0; g < 2; ++g) ok &= k.s_off(li, sl, 0, p, g) < sseen.size() && !sseen[k.s_off(li, sl, 0, p, g)]++;
                }
        check(ok, "rows disjoint and in bounds");
    }
    auto refused = [](int L, int slots, int KVH, int N, int D) {
        try {
            (void)KvLayout::make(L, slots, KVH, N, D);
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    // L * slots * KVH * N * D * 2 > SIZE_MAX: refused before any allocation (__builtin_mul_overflow, fail closed)
    check(refused(1 << 20, 1 << 12, 1 << 12, 1 << 20, 128), "SIZE_MAX overflow refused");
    check(refused(1, 1, 1, std::numeric_limits<int>::max() / 128 + 1, 128), "N > INT_MAX / D refused (int positions)");
    check(refused(28, 1, 4, 1024, 80), "D % 32 != 0 refused");
    check(refused(28, 1, 4, 1024, 0) && refused(0, 1, 4, 1024, 128) && refused(28, 0, 4, 1024, 128) &&
              refused(28, 1, 0, 1024, 128) && refused(28, 1, 4, 0, 128),
          "non-positive dimensions refused");
    check(!refused(28, 1, 4, 13696, 128), "the 7B at the expected cap accepted");
    printf("%s layout: %d checks failed\n", bad ? "FAIL" : "PASS", bad);
    return bad ? 1 : 0;
}
#else
static int layout() {
    printf("NOT IMPLEMENTED: native/kv_layout.h (KvLayout, G208 stage 1 design D.1)\n");
    return 3;
}
#endif

#if __has_include("dt1_parts.h")
#include "dt1_parts.h"
static int parts() {
    struct Case { int sms, bps, KVH, ovr, PS, PL, MINPOS; };
    // the GTX 1650 (14 SMs) at the 7B's KVH 4: P 3 at 1 block per SM, 7 at 2 (design correction c); synthetic GPUs
    for (const Case& c : {Case{14, 1, 4, 0, 1, 3, 1024}, Case{14, 2, 4, 0, 1, 7, 1024}, Case{14, 0, 4, 0, 1, 3, 1024},
                          Case{14, 1, 4, 2048, 1, 3, 2048}, Case{14, 1, 8, 0, 1, 1, 1024}, Case{80, 2, 4, 0, 10, 32, 1024},
                          Case{40, 1, 8, 0, 2, 5, 1024}, Case{1, 1, 4, 0, 1, 1, 1024}, Case{28, 3, 2, 512, 7, 32, 512}}) {
        const Dt1Parts p = dt1_parts(c.sms, c.bps, c.KVH, c.ovr);
        check(p.PS == c.PS && p.PL == c.PL && p.MINPOS == c.MINPOS,
              "dt1_parts(" + std::to_string(c.sms) + ", " + std::to_string(c.bps) + ", " + std::to_string(c.KVH) + ", " +
                  std::to_string(c.ovr) + ") = " + std::to_string(p.PS) + " / " + std::to_string(p.PL) + " / " +
                  std::to_string(p.MINPOS));
    }
    printf("%s parts: %d checks failed\n", bad ? "FAIL" : "PASS", bad);
    return bad ? 1 : 0;
}
#else
static int parts() {
    printf("NOT IMPLEMENTED: native/dt1_parts.h (dt1_parts, G208 stage 1 design C.5 / FIXES G231)\n");
    return 3;
}
#endif

#if __has_include("bpts_score.h")
#include "bpts_score.h"
static int score() {
    const int V = 1000;
    std::vector<float> l(V);
    for (int v = 0; v < V; ++v) l[v] = std::sin(0.37f * (float)v) * 7.f;
    l[613] = 9.5f;
    l[777] = 9.5f;  // a tie: the lowest index wins (ppllong's strict >)
    // ppllong's arithmetic (native/bpts_main.cpp before G236): float max, double sum from index 0
    float mx = l[0];
    int am = 0;
    for (int v = 0; v < V; ++v)
        if (l[v] > mx) { mx = l[v]; am = v; }
    double z = std::exp((double)l[0] - mx);
    for (int v = 1; v < V; ++v) z += std::exp((double)l[v] - mx);
    const double want = -((double)l[42] - mx - std::log(z));
    const carthage::RowScore r = carthage::score_row(l.data(), V, 42);
    check(r.nll == want, "score_row NLL == ppllong's, bit for bit");
    check(r.argmax == am && am == 613, "score_row argmax: the first maximum");
    auto throws = [&](int at, float x, int32_t tgt) {
        std::vector<float> m = l;
        if (at >= 0) m[at] = x;
        try {
            (void)carthage::score_row(m.data(), V, tgt);
        } catch (const std::runtime_error& e) {
            return std::string(e.what()).find(at >= 0 ? "non-finite logit" : "target") != std::string::npos;
        }
        return false;
    };
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    for (int at : {0, 500, V - 1}) {
        check(throws(at, nan, 1), "NaN at " + std::to_string(at) + " throws 'non-finite logit'");
        check(throws(at, inf, 1), "+inf at " + std::to_string(at) + " throws");
        check(throws(at, -inf, 1), "-inf at " + std::to_string(at) + " throws");
    }
    check(throws(-1, 0.f, -1) && throws(-1, 0.f, V), "a target outside [0, V) throws");
    printf("%s score: %d checks failed\n", bad ? "FAIL" : "PASS", bad);
    return bad ? 1 : 0;
}
#else
static int score() {
    printf("NOT IMPLEMENTED: native/bpts_score.h (score_row, FIXES G236)\n");
    return 3;
}
#endif

int main(int argc, char** argv) {
    const std::string s = argc > 1 ? argv[1] : "";
    if (s == "layout") return layout();
    if (s == "parts") return parts();
    if (s == "score") return score();
    fprintf(stderr, "usage: test_kv_layout layout|parts|score\n");
    return 2;
}
