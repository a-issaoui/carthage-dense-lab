// N5 G208 stage 1 (FIXES G236): the one row-NLL helper of the 7B's quality modes (carthage-bpts ppl, ppllong, and the
// finite check of specplain's logits). Host only. The arithmetic is ppllong's (tfscore's, carthage_native.cpp): float
// max (first maximum on ties), double sum of exp(l - max) from index 0, nll = -(l[target] - max - log z). A non-finite
// logit anywhere in the row throws "non-finite logit" (design I.6), so no mode scores past one.
#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace carthage {

struct RowScore {
    double nll;
    int argmax;
};

// throws "non-finite logit at index i" for the first NaN / +-inf of the row
inline void check_finite(const float* l, int V) {
    for (int v = 0; v < V; ++v)
        if (!std::isfinite(l[v])) throw std::runtime_error("non-finite logit at index " + std::to_string(v));
}

inline RowScore score_row(const float* l, int V, int32_t target) {
    if (target < 0 || target >= V) throw std::runtime_error("score_row: target " + std::to_string(target) + " outside the vocab");
    check_finite(l, V);
    float mx = l[0];
    int b = 0;
    for (int v = 0; v < V; ++v)
        if (l[v] > mx) { mx = l[v]; b = v; }
    double z = std::exp((double)l[0] - mx);  // >= 1 or the max term; the same sum order as from 0
    for (int v = 1; v < V; ++v) z += std::exp((double)l[v] - mx);
    return {-((double)l[target] - mx - std::log(z)), b};
}

}  // namespace carthage
