// CPU tests of native/sampling.h (results/step5/PREREG_EC1.md acceptance 4). Exit 0 iff every check passes.
#include "sampling.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace carthage;
static int fails = 0;
#define CHECK(c, msg) do { if (!(c)) { printf("FAIL %s\n", msg); ++fails; } else printf("ok   %s\n", msg); } while (0)

// The definition the workspace sampler must reproduce draw for draw: nucleus() + the original walk.
static int sample_reference(const float* l, int V, float temperature, float top_p, Rng& rng) {
    if (temperature <= 0.f) return argmax_greedy(l, V);
    const Nucleus d = nucleus(l, V, temperature, top_p);
    double r = rng.uniform();
    for (size_t i = 0; i < d.id.size(); ++i) { r -= d.p[i]; if (r <= 0 && d.p[i] > 0) return d.id[i]; }
    for (size_t i = d.id.size(); i-- > 0;) if (d.p[i] > 0) return d.id[i];
    return d.id.back();
}

int main() {
    {  // workspace sampler == definition, draw for draw, over random vocabularies / temperatures / top_p
        std::vector<float> lg;
        uint64_t s = 99;
        auto next = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
        SampleWorkspace w;
        bool same = true;
        int draws = 0;
        for (int trial = 0; trial < 60; ++trial) {
            const int V = 1 + (int)(next() % 5000);
            lg.resize(V);
            for (auto& x : lg) x = (float)((int64_t)(next() % 20001) - 10000) / 997.f;
            if (trial % 7 == 0) for (int i = 0; i < V; i += 3) lg[i] = lg[0];  // many exact ties
            const float T = trial % 5 == 0 ? 0.f : 0.05f + (float)(next() % 300) / 100.f;
            const float tp = trial % 3 == 0 ? 1.f : 0.01f + (float)(next() % 99) / 100.f;
            Rng a(trial), b(trial);
            for (int k = 0; k < 40; ++k, ++draws)
                same &= sample_token(lg.data(), V, T, tp, a, w) == sample_reference(lg.data(), V, T, tp, b);
        }
        CHECK(same && draws == 2400, "workspace sampler reproduces nucleus() draws exactly (2400 draws)");
        const float nanrow[3] = {NAN, 1.f, 2.f};
        CHECK(argmax_logits(nanrow, 3) == 2, "greedy argmax never selects NaN (device rule)");
    }
    {  // at the real vocabulary size: the sorted-head path (peaked rows) and the general search (flat rows) both match
        const int V = 151936;
        std::vector<float> lg(V);
        uint64_t s = 7;
        auto next = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
        SampleWorkspace w;
        bool same = true;
        int draws = 0, head_rows = 0, general_rows = 0;
        const float temps[] = {0.3f, 0.7f, 1.f, 1.5f, 4.f};
        const float tops[] = {0.5f, 0.9f, 0.95f, 0.999f};
        for (int trial = 0; trial < 20; ++trial) {
            const float spread = trial % 4 == 3 ? 0.2f : 3.f;  // every 4th row nearly flat: the head is not enough
            for (auto& x : lg) x = spread * ((float)(next() % 20001) - 10000.f) / 10000.f;
            for (int k = 0; k < 30; ++k) lg[next() % V] = 12.f + (float)(next() % 100) / 10.f;  // a few strong tokens
            if (trial % 5 == 0) for (int k = 0; k < 50; ++k) lg[next() % V] = lg[next() % V];  // exact ties
            const float T = temps[trial % 5], tp = tops[trial % 4];
            float mx = lg[0];
            for (float x : lg) mx = std::max(mx, x);
            double z = 0, head = 0;
            for (float x : lg) { const float e = std::exp((x - mx) / T); z += e; if (e >= 1e-3f) head += e; }
            (head >= tp * z ? head_rows : general_rows) += 1;
            Rng a(trial), b(trial);
            for (int k = 0; k < 10; ++k, ++draws)
                same &= sample_token(lg.data(), V, T, tp, a, w) == sample_reference(lg.data(), V, T, tp, b);
        }
        CHECK(same && draws == 200 && head_rows > 0 && general_rows > 0,
              "V 151936: sorted-head and general paths both reproduce nucleus() draws exactly");
    }
    // 5-way known distribution: logits = log(p)
    const std::vector<double> P = {0.4, 0.3, 0.15, 0.1, 0.05};
    std::vector<float> l;
    for (double p : P) l.push_back((float)std::log(p));
    const int V = (int)l.size();

    {  // same seed -> same sequence; different seed -> different sequence
        Rng a(7), b(7), c(8);
        std::vector<int> x, y, z;
        for (int i = 0; i < 200; ++i) {
            x.push_back(sample_token(l.data(), V, 1.f, 1.f, a));
            y.push_back(sample_token(l.data(), V, 1.f, 1.f, b));
            z.push_back(sample_token(l.data(), V, 1.f, 1.f, c));
        }
        CHECK(x == y, "fixed seed reproduces the sequence");
        CHECK(x != z, "a different seed changes the sequence");
    }
    {  // greedy, tiny temperature, tiny top_p -> argmax
        Rng r(1);
        bool ok = true;
        for (int i = 0; i < 100; ++i) ok &= sample_token(l.data(), V, 0.f, 1.f, r) == 0;
        CHECK(ok, "temperature 0 = argmax");
        ok = true;
        for (int i = 0; i < 100; ++i) ok &= sample_token(l.data(), V, 1e-3f, 1.f, r) == 0;
        CHECK(ok, "temperature -> 0 = argmax");
        ok = true;
        for (int i = 0; i < 100; ++i) ok &= sample_token(l.data(), V, 1.f, 1e-6f, r) == 0;
        CHECK(ok, "top_p -> 0 = argmax");
    }
    {  // frequencies within 3 sigma over 20k draws (T 1, top_p 1)
        Rng r(42);
        const int N = 20000;
        std::vector<int> cnt(V, 0);
        for (int i = 0; i < N; ++i) ++cnt[sample_token(l.data(), V, 1.f, 1.f, r)];
        bool ok = true;
        for (int i = 0; i < V; ++i) {
            const double sd = std::sqrt(N * P[i] * (1 - P[i]));
            ok &= std::fabs(cnt[i] - N * P[i]) <= 3 * sd;
        }
        CHECK(ok, "empirical frequencies within 3 sigma (20k draws)");
    }
    {  // top-p cut: 0.4 + 0.3 = 0.7 >= 0.65 -> {0, 1}, renormalised 4/7, 3/7
        const Nucleus d = nucleus(l.data(), V, 1.f, 0.65f);
        CHECK(d.id.size() == 2 && d.id[0] == 0 && d.id[1] == 1, "top_p 0.65 keeps tokens {0, 1}");
        CHECK(d.id.size() == 2 && std::fabs(d.p[0] - 4.0 / 7) < 1e-6 && std::fabs(d.p[1] - 3.0 / 7) < 1e-6,
              "top_p nucleus renormalised");
        const Nucleus e = nucleus(l.data(), V, 1.f, 0.39f);  // below the top mass 0.4 (exactly 0.4 is float-rounding dependent)
        CHECK(e.id.size() == 1 && e.id[0] == 0, "top_p below the top mass keeps one token");
        const Nucleus f = nucleus(l.data(), V, 1.f, 0.99f);
        CHECK(f.id.size() == 5, "top_p 0.99 keeps all five");
        Rng r(3);
        const int N = 20000;
        int c1 = 0, other = 0;
        for (int i = 0; i < N; ++i) {
            const int t = sample_token(l.data(), V, 1.f, 0.65f, r);
            c1 += t == 1;
            other += t > 1;
        }
        const double sd = std::sqrt(N * (3.0 / 7) * (4.0 / 7));
        CHECK(other == 0 && std::fabs(c1 - N * 3.0 / 7) <= 3 * sd, "top_p 0.65 draws only {0, 1}, at 4:3");
    }
    {  // ties: lower id first; argmax = first maximum
        const std::vector<float> t = {1.f, 3.f, 3.f, 0.f};
        CHECK(argmax_logits(t.data(), 4) == 1, "argmax = first maximum");
        const Nucleus d = nucleus(t.data(), 4, 1.f, 0.3f);
        CHECK(d.id.size() == 1 && d.id[0] == 1, "nucleus tie broken by the lower id");
    }
    {  // temperature scaling: T 2 flattens 0.4 / 0.05 towards sqrt ratio
        const Nucleus d = nucleus(l.data(), V, 2.f, 1.f);
        CHECK(std::fabs(d.p[0] / d.p[4] - std::sqrt(0.4 / 0.05)) < 1e-4, "temperature 2 = sqrt of the odds");
    }
    {  // bad inputs rejected
        std::vector<float> bad = l;
        bad[2] = NAN;
        bool threw = false;
        try { nucleus(bad.data(), V, 1.f, 1.f); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, "NaN logit rejected");
        bad[2] = INFINITY;
        threw = false;
        try { nucleus(bad.data(), V, 1.f, 1.f); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, "inf logit rejected");
        threw = false;
        try { nucleus(l.data(), V, 1.f, 0.f); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, "top_p 0 rejected");
    }
    {  // large vocabulary: partial selection widens past 1024 when the mass is flat
        std::vector<float> flat(150000, 0.f);
        const Nucleus d = nucleus(flat.data(), (int)flat.size(), 1.f, 0.5f);
        CHECK(d.id.size() == 75000, "flat 150k vocab, top_p 0.5 keeps 75000 (selection widened)");
    }
    printf("%s (%d failed)\n", fails ? "SAMPLING TEST FAIL" : "SAMPLING TEST PASS", fails);
    return fails ? 1 : 0;
}
