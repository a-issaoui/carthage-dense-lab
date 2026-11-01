// C ABI of the BPTS engine for the server (ctypes): no PyTorch in the serving hot path.
#include "engine_bpts.h"

#include <cstring>
#include <exception>
#include <stdexcept>

extern "C" {

void* cbpts_create(const char* path, int max_len, double lo_cache_mb, char* err, int errlen) {
    try {
        if (!path) throw std::invalid_argument("null path");
        return new carthage::BptsEngine(path, max_len, 0, lo_cache_mb);
    } catch (const std::exception& e) {
        if (err && errlen > 0) { strncpy(err, e.what(), errlen - 1); err[errlen - 1] = 0; }
        return nullptr;
    }
}

// PCIe tier: stream the low planes of n non-cached layers during verification; returns the n actually used
int cbpts_set_stream_layers(void* e, int n) {
    try {
        if (!e) return -1;
        return ((carthage::BptsEngine*)e)->set_stream_layers(n);
    } catch (const std::exception&) {
        return -1;
    }
}

void cbpts_destroy(void* e) { delete (carthage::BptsEngine*)e; }

// returns the number of tokens emitted (>= 0) or -1 on error (message in err). stats must hold >= 7 doubles: [0..6] = drafted, accepted,
// passes, prefill_ms, draft_ms, verify_ms, chain_hits (passes whose drafts were made during the previous pass)
int cbpts_stream(void* e, const int32_t* prompt, int n, int max_new, int K, float temperature, float top_p,
                 unsigned long long seed, int (*cb)(int32_t, void*), void* user, double* stats, char* err, int errlen) {
    try {
        if (!e || (n > 0 && !prompt) || n < 0 || (max_new > 0 && !cb)) throw std::invalid_argument("bad arguments");
        if (K < 0 || K > 15) throw std::invalid_argument("K must be 0..15 (verify rows <= 16)");  // round-2 C9
        carthage::BptsStats st;
        struct Ctx { int (*cb)(int32_t, void*); void* user; } ctx{cb, user};
        auto fn = [](int32_t t, void* u) -> bool { Ctx* c = (Ctx*)u; return c->cb(t, c->user) != 0; };
        const int r = ((carthage::BptsEngine*)e)->stream(std::vector<int32_t>(prompt, prompt + n), max_new, K,
                                                         temperature, top_p, seed, fn, &ctx, &st);
        if (stats) {
            stats[0] = st.drafted; stats[1] = st.accepted; stats[2] = st.passes;
            stats[3] = st.prefill_ms; stats[4] = st.draft_ms; stats[5] = st.verify_ms; stats[6] = st.chain_hits;
        }
        return r;
    } catch (const std::exception& ex) {
        if (err && errlen > 0) { strncpy(err, ex.what(), errlen - 1); err[errlen - 1] = 0; }
        return -1;
    }
}

int cbpts_eos(void* e, int32_t* out, int cap) {
    if (!e || (cap > 0 && !out)) return -1;
    auto& v = ((carthage::BptsEngine*)e)->eos;
    int n = 0;
    for (int x : v) if (n < cap) out[n++] = x;
    return n;
}
}
