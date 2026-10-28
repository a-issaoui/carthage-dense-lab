// CPU token sampler for the native dense serving path (results/step5/PREREG_EC1.md). The same definitions as the BPTS
// sampler (native/engine_bpts.cu nucleus() + the splitmix64-seeded xorshift stream) - copied, not shared, so EC1 v0
// changes no certified engine source; de-duplicate when engine_bpts.cu is next touched.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <utility>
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

// Probability order: the larger value first, ties to the lower id (a total order on (value, id)).
inline bool before(float x, float y, int a, int b) { return x > y || (x == y && a < b); }
inline bool before(double x, double y, int a, int b) { return x > y || (x == y && a < b); }

// ---- ROADMAP P2: the extended sampler (cdense_stream_ex). Requests that use only temperature / top_p keep
// sample_token above (the certified path, draw for draw). The order of the steps, fixed and documented:
//   1. logit bias added to the raw logits                          (OpenAI logit_bias)
//   2. repetition penalty over the prompt + generated tokens       (HF RepetitionPenaltyLogitsProcessor: a positive
//                                                                   logit is divided by it, a negative multiplied)
//   3. frequency / presence penalties over the generated tokens    (OpenAI: l -= count * frequency + (count > 0) * presence)
//   4. temperature <= 0: argmax of the result (lowest id on ties); else logits / temperature
//   5. top_k, then top_p, then min_p on the result's softmax       (HF warper order: TopK, TopP, MinP)
//   6. one draw from the renormalised survivors
// top_p keeps the smallest prefix (by probability, ties to the lower id) whose mass reaches top_p; min_p keeps the
// tokens whose probability is at least min_p times the largest. At least one token always survives.
struct SampleOptions {
    float temperature = 0.f, top_p = 1.f, min_p = 0.f;
    int top_k = 0;
    float repetition_penalty = 1.f, presence_penalty = 0.f, frequency_penalty = 0.f;
    std::vector<std::pair<int32_t, float>> logit_bias;

    void validate(int V) const {
        auto finite = [](float x) { return std::isfinite(x); };
        if (!finite(temperature) || temperature < 0.f || !finite(top_p) || !(top_p > 0.f && top_p <= 1.f) ||
            !finite(min_p) || min_p < 0.f || min_p > 1.f || top_k < 0 || !finite(repetition_penalty) ||
            !(repetition_penalty > 0.f) || !finite(presence_penalty) || !finite(frequency_penalty) ||
            std::fabs(presence_penalty) > 2.f || std::fabs(frequency_penalty) > 2.f)
            throw std::invalid_argument("sampling options out of range");
        for (const auto& [id, v] : logit_bias)
            if (id < 0 || id >= V || !finite(v) || std::fabs(v) > 100.f) throw std::invalid_argument("logit_bias out of range");
    }
};

// The tokens the penalties look at: every id in the prompt and output (repetition), and the output's counts.
class PenaltyState {
  public:
    void reset(int V, const int32_t* prompt, int n) {
        seen_.assign(V, 0);
        count_.clear();
        order_.clear();
        for (int i = 0; i < n; ++i) mark(prompt[i]);
    }
    void add_generated(int32_t t) {
        mark(t);
        auto it = count_.find(t);
        if (it == count_.end()) count_.emplace(t, 1); else ++it->second;
    }
    const std::vector<int32_t>& seen_ids() const { return order_; }
    const std::unordered_map<int32_t, int>& counts() const { return count_; }

  private:
    void mark(int32_t t) {
        if (t >= 0 && t < (int32_t)seen_.size() && !seen_[t]) { seen_[t] = 1; order_.push_back(t); }
    }
    std::vector<uint8_t> seen_;
    std::vector<int32_t> order_;
    std::unordered_map<int32_t, int> count_;
};

// Applies steps 1-3 to l in place (a copy of the raw logits).
inline void apply_penalties(std::vector<float>& l, const SampleOptions& o, const PenaltyState& st) {
    for (const auto& [id, v] : o.logit_bias) l[id] += v;
    if (o.repetition_penalty != 1.f)
        for (int32_t t : st.seen_ids()) l[t] = l[t] > 0.f ? l[t] / o.repetition_penalty : l[t] * o.repetition_penalty;
    if (o.presence_penalty != 0.f || o.frequency_penalty != 0.f)
        for (const auto& [t, c] : st.counts()) l[t] -= (float)c * o.frequency_penalty + o.presence_penalty;
}

// The k largest of l (ties to the lower id), in that order. 16 fixed chunks select their own k in parallel and are
// merged serially: the result is the unique top-k of the total order, whatever the thread count.
inline void top_k_logits(const float* l, int V, int k, std::vector<int32_t>& out) {
    constexpr int C = 16;
    auto by_logit = [&](int a, int b) { return before(l[a], l[b], a, b); };
    k = std::min(k, V);
    std::vector<std::vector<int32_t>> part(C);
#pragma omp parallel for schedule(static) if (V >= 32768)
    for (int c = 0; c < C; ++c) {
        const int b = (int)((long long)V * c / C), e = (int)((long long)V * (c + 1) / C);
        std::vector<int32_t>& p = part[c];
        p.resize(e - b);
        for (int i = b; i < e; ++i) p[i - b] = i;
        if ((int)p.size() > k) {
            std::nth_element(p.begin(), p.begin() + (k - 1), p.end(), by_logit);
            p.resize(k);
        }
    }
    out.clear();
    for (const auto& p : part) out.insert(out.end(), p.begin(), p.end());
    if ((int)out.size() > k) {
        std::nth_element(out.begin(), out.begin() + (k - 1), out.end(), by_logit);
        out.resize(k);
    }
    std::sort(out.begin(), out.end(), by_logit);
}

// Steps 4-6 on processed logits l. Non-finite logits are refused (as sample_token), except -inf from a bias.
inline int sample_processed(const std::vector<float>& l, const SampleOptions& o, Rng& rng, SampleWorkspace& w) {
    const int V = (int)l.size();
    float mx = -INFINITY;
    int arg = 0;
    for (int i = 0; i < V; ++i) {
        if (std::isnan(l[i]) || l[i] == INFINITY) throw std::invalid_argument("sampler: non-finite logit");
        if (l[i] > mx) { mx = l[i]; arg = i; }
    }
    if (!(mx > -INFINITY)) throw std::invalid_argument("sampler: every token is excluded");
    if (o.temperature <= 0.f) return arg;
    const float T = o.temperature;
    w.e.resize(V);
    float* ep = w.e.data();
    const std::vector<float>& e = w.e;
    auto better = [&](int a, int b) { return before(e[a], e[b], a, b); };
    // the survivors as a prefix of the probability order; only as much of the order is built as the options need
    double zt = 0;  // the mass top_p is measured against: top_k's survivors, else the whole vocabulary
    w.idx.clear();
    if (o.top_k > 0 && o.top_k < V) {  // the k largest logits (ties to the lower id), then their terms only
        top_k_logits(l.data(), V, o.top_k, w.idx);
        for (int32_t i : w.idx) { ep[i] = std::exp((l[i] - mx) / T); zt += ep[i]; }
    } else {
        // each term on its own (the same float values on any thread); z summed in index order
#pragma omp parallel for schedule(static) if (V >= 32768)
        for (int i = 0; i < V; ++i) ep[i] = std::exp((l[i] - mx) / T);  // e = p / p_max (1 at the top)
        for (int i = 0; i < V; ++i) zt += e[i];
        if (o.min_p > 0.f) {  // min_p's survivors (a prefix of the order) bound everything that follows
            for (int i = 0; i < V; ++i) if (e[i] >= o.min_p) w.idx.push_back(i);
            std::sort(w.idx.begin(), w.idx.end(), better);
        } else if (o.top_p < 1.f) {  // the head usually holds the nucleus; the whole order only when it does not
            double head = 0;
            for (int i = 0; i < V; ++i) if (e[i] >= 1e-4f) { w.idx.push_back(i); head += e[i]; }
            if (head < (double)o.top_p * zt) {
                w.idx.resize(V);
                for (int i = 0; i < V; ++i) w.idx[i] = i;
            }
            std::sort(w.idx.begin(), w.idx.end(), better);
        } else {  // no truncation: every token, in id order
            double r = rng.uniform() * zt;
            for (int i = 0; i < V; ++i) { r -= e[i]; if (r <= 0 && e[i] > 0) return i; }
            for (int i = V; i-- > 0;) if (e[i] > 0) return i;
            return arg;
        }
    }
    size_t n = w.idx.size();
    if (o.top_p < 1.f) {
        double keep = 0;
        size_t k = 0;
        while (k < n && (keep < (double)o.top_p * zt || k == 0)) keep += e[w.idx[k++]];
        n = k;
    }
    if (o.min_p > 0.f) {
        size_t k = 1;
        while (k < n && e[w.idx[k]] >= o.min_p) ++k;
        n = std::min(n, k);
    }
    double keep = 0;
    for (size_t i = 0; i < n; ++i) keep += e[w.idx[i]];
    double r = rng.uniform() * keep;
    for (size_t i = 0; i < n; ++i) { r -= e[w.idx[i]]; if (r <= 0 && e[w.idx[i]] > 0) return w.idx[i]; }
    for (size_t i = n; i-- > 0;) if (e[w.idx[i]] > 0) return w.idx[i];
    return w.idx[0];
}

// log-softmax of the raw logits: the chosen token's logprob and the top_n most likely (id, logprob), lower id first
// on ties; what OpenAI's logprobs report (the model's distribution, before any sampling option)
inline float raw_logprobs(const float* l, int V, int32_t chosen, int top_n, std::vector<int32_t>& ids, std::vector<float>& lps) {
    float mx = -INFINITY;
    for (int i = 0; i < V; ++i) {
        if (std::isnan(l[i]) || l[i] == INFINITY) throw std::invalid_argument("logprobs: non-finite logit");
        if (l[i] > mx) mx = l[i];
    }
    if (!(mx > -INFINITY)) throw std::invalid_argument("logprobs: no finite logit");
    static thread_local std::vector<double> t;  // reused: no vocabulary-sized allocation per token
    t.resize(V);
    double* tp = t.data();
#pragma omp parallel for schedule(static) if (V >= 32768)
    for (int i = 0; i < V; ++i) tp[i] = std::exp((double)l[i] - mx);
    double z = 0;
    for (int i = 0; i < V; ++i) z += tp[i];  // index order: the same sum on any thread count
    const double lz = mx + std::log(std::max(z, 1.0));  // z >= 1: the maximum's own term is exp(0)
    ids.clear();
    lps.clear();
    if (top_n > 0) {
        top_k_logits(l, V, top_n, ids);
        for (int32_t i : ids) lps.push_back((float)((double)l[i] - lz));
    }
    return (float)((double)l[chosen] - lz);
}

}  // namespace carthage
