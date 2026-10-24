// Cloud review G1 (gate v3): a bit-exact digest of raw logits, so the gate compares logits - not only tokens or a
// 6-decimal log-prob sum - on llscore / detgen / BPTS items. FNV-1a 64 over the bytes (a change detector, not a MAC).
// Emitted only with CARTHAGE_GATE_DIGEST=1: without it every output byte is unchanged (the frozen baselines ignore it).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace carthage {

inline bool gate_digest_on() {
    static const bool on = [] { const char* e = std::getenv("CARTHAGE_GATE_DIGEST"); return e && e[0] == '1'; }();
    return on;
}

inline uint64_t fnv1a64(const void* p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}

}  // namespace carthage
