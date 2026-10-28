// CPU token sampler for the native dense serving path (results/step5/PREREG_EC1.md). The same definitions as the BPTS
// sampler (native/engine_bpts.cu nucleus() + the splitmix64-seeded xorshift stream) - copied, not shared, so EC1 v0
// changes no certified engine source; de-duplicate when engine_bpts.cu is next touched.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace carthage {

// Host greedy argmax with the device kernels' exact rule (native/ops.cu argmax, fused head argmax): the first index of
// the largest value; NaN and -inf are never selected; a row with no finite-or-+inf value returns 0.
inline int32_t argmax_greedy(const float* l, int V) {
    float best = -3.402823466e38f;
    int32_t bi = 0;
    for (int i = 0; i < V; ++i)
        if (l[i] > best) { best = l[i]; bi = i; }
    return bi;
}

// The smallest set of most likely tokens whose mass reaches top_p (at least one), renormalised. Ties broken by the
// lower token id. Candidates by partial selection (top 1024, widened only if they do not reach top_p).
struct Nucleus {
    std::vector<int> id;
    std::vector<double> p;
};

inline Nucleus nucleus(const float* l, int V, float T, float top_p) {
    if (V <= 0 || !(T > 0.f) || !(top_p > 0.f)) throw std::invalid_argument("nucleus: V > 0, T > 0, top_p > 0");
    for (int i = 0; i < V; ++i)
        if (!std::isfinite(l[i])) throw std::invalid_argument("nucleus: non-finite logit");
    const float mx = *std::max_element(l, l + V);
    std::vector<float> e(V);
    double z = 0;
    for (int i = 0; i < V; ++i) { e[i] = std::exp((l[i] - mx) / T); z += e[i]; }
    std::vector<int> idx(V);
    for (int i = 0; i < V; ++i) idx[i] = i;
    // cppcheck-suppress arrayIndexThenCheck ; a < b is the tie-break, not a bounds check
    auto better = [&](int a, int b) { return e[a] > e[b] || (e[a] == e[b] && a < b); };
    Nucleus d;
    if (top_p >= 1.f) {
        d.id = idx;
        d.p.resize(V);
        for (int i = 0; i < V; ++i) d.p[i] = e[i] / z;
        return d;
    }
    for (size_t m = std::min<size_t>(V, 1024);; m = std::min<size_t>(V, m * 8)) {
        std::partial_sort(idx.begin(), idx.begin() + m, idx.end(), better);
        double keep = 0;
        size_t n = 0;
        while (n < m && (keep < top_p * z || n == 0)) keep += e[idx[n++]];
        if (keep >= top_p * z || m == (size_t)V) {
            for (size_t i = 0; i < n; ++i) {
                d.id.push_back(idx[i]);
                d.p.push_back(e[idx[i]] / keep);
            }
            return d;
        }
    }
}

// Seeded uniform stream: splitmix64 of the seed (consecutive small seeds would otherwise give correlated first draws),
// then xorshift64.
class Rng {
public:
    explicit Rng(uint64_t seed) {
        uint64_t r = seed + 0x9E3779B97F4A7C15ull;
        r = (r ^ (r >> 30)) * 0xBF58476D1CE4E5B9ull;
        r = (r ^ (r >> 27)) * 0x94D049BB133111EBull;
        r ^= r >> 31;
        s_ = r ? r : 0x9E3779B97F4A7C15ull;
    }
    double uniform() {
        s_ ^= s_ << 13; s_ ^= s_ >> 7; s_ ^= s_ << 17;
        return (s_ >> 11) * (1.0 / 9007199254740992.0);
    }

private:
    uint64_t s_;
};

inline int argmax_logits(const float* l, int V) {  // = argmax_host (carthage_native.cpp) = the device argmax rule
    return argmax_greedy(l, V);
}

// Reusable buffers for sample_token: a served sampled stream calls it once per token, and the allocating form
// allocated (and, for top_p >= 1, filled) several vocabulary-sized arrays every time.
struct SampleWorkspace {
    std::vector<float> e;
    std::vector<int> idx;
    std::vector<double> p;
};

// temperature <= 0: greedy (argmax); else one draw from the nucleus. Bit-for-bit the same draws as the definition
// nucleus() + walk (native/test_sampling.cpp compares both): the same float exp terms, the same double z / keep sums
// and divisions, the same candidate order.
inline int sample_token(const float* l, int V, float temperature, float top_p, Rng& rng, SampleWorkspace& w) {
    if (temperature <= 0.f) return argmax_logits(l, V);
    const float T = temperature;
    if (V <= 0 || !(T > 0.f) || !(top_p > 0.f)) throw std::invalid_argument("nucleus: V > 0, T > 0, top_p > 0");
    float mx = -INFINITY;  // one pass: the finiteness check and the maximum (the same value as std::max_element)
    for (int i = 0; i < V; ++i) {
        if (!std::isfinite(l[i])) throw std::invalid_argument("nucleus: non-finite logit");
        if (l[i] > mx) mx = l[i];
    }
    w.e.resize(V);
    w.idx.clear();
    double z = 0, head = 0;
    // HEAD: every token with e >= 1e-3 (the top token has e = 1), collected while z is summed. It is a prefix of the
    // `better` order (all ties at a value are in or out together), so when it holds the nucleus mass, sorting just it
    // gives the same first n candidates in the same order as sorting all V: the same keep sums, the same draw.
    constexpr float HEAD = 1e-3f;
    float* ep = w.e.data();
    // each term on its own (the same float values on any thread); z is then summed in index order as before
#pragma omp parallel for schedule(static) if (V >= 32768)
    for (int i = 0; i < V; ++i) ep[i] = std::exp((l[i] - mx) / T);
    for (int i = 0; i < V; ++i) {
        z += ep[i];
        if (ep[i] >= HEAD) { w.idx.push_back(i); head += ep[i]; }
    }
    const std::vector<float>& e = w.e;
    double r = rng.uniform();
    if (top_p >= 1.f) {  // every token in id order, p = e / z (no index / probability arrays needed)
        for (int i = 0; i < V; ++i) { const double pi = e[i] / z; r -= pi; if (r <= 0 && pi > 0) return i; }
        for (int i = V; i-- > 0;) if (e[i] / z > 0) return i;
        return V - 1;
    }
    // cppcheck-suppress arrayIndexThenCheck ; a < b is the tie-break, not a bounds check
    auto better = [&](int a, int b) { return e[a] > e[b] || (e[a] == e[b] && a < b); };
    size_t n = 0;
    double keep = 0;
    // the head's mass, summed in sorted order as the walk below sums it, decides whether the head is enough (an
    // id-order sum could round differently at the boundary)
    if (head >= top_p * z && w.idx.size() <= 4096) {
        std::sort(w.idx.begin(), w.idx.end(), better);
        while (n < w.idx.size() && (keep < top_p * z || n == 0)) keep += e[w.idx[n++]];
    }
    if (n == 0 || keep < top_p * z) {  // the head does not reach top_p (flat distributions): the general search
        w.idx.resize(V);
        for (int i = 0; i < V; ++i) w.idx[i] = i;
    }
    for (size_t m = std::min<size_t>(V, 1024); keep < top_p * z || n == 0; m = std::min<size_t>(V, m * 8)) {
        std::partial_sort(w.idx.begin(), w.idx.begin() + m, w.idx.end(), better);
        keep = 0;
        n = 0;
        while (n < m && (keep < top_p * z || n == 0)) keep += e[w.idx[n++]];
        if (keep >= top_p * z || m == (size_t)V) break;
    }
    w.p.resize(n);
    for (size_t i = 0; i < n; ++i) w.p[i] = e[w.idx[i]] / keep;
    for (size_t i = 0; i < n; ++i) { r -= w.p[i]; if (r <= 0 && w.p[i] > 0) return w.idx[i]; }  // F8: never zero mass
    for (size_t i = n; i-- > 0;) if (w.p[i] > 0) return w.idx[i];  // rounding left r > 0
    return w.idx[n - 1];
}

inline int sample_token(const float* l, int V, float temperature, float top_p, Rng& rng) {
    SampleWorkspace w;
    return sample_token(l, V, temperature, top_p, rng, w);
}

}  // namespace carthage
