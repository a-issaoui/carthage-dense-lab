// C ABI of the BPTS engine for the server (ctypes): no PyTorch in the serving hot path.
#include "engine_bpts.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <vector>

namespace {

// The handle: the engine plus the X5 prompt-reuse state (AG1-PC "prompt" rule, PREREG_AG1PC: 36 / 36 bit-exact).
struct Bpts {
    carthage::BptsEngine eng;
    int reuse = 0;                  // reuse the previous prompt's prefilled rows: 0 off, 1 whole PREFILL_CHUNKs (AG1-PC),
                                    // 2 class-preserving (X5 CR1, research until its gate passes)
    int gemm_rows = 0;              // prev's leading rows all computed by a GEMM-class prefill chunk (CR1)
    bool valid = false;             // prev's rows [0, prev.size()) hold a prefill's KV (no decode-written row)
    std::vector<int32_t> prev;      // the last prefilled ids (a request's prompt, or a warmed prompt + answer)
    std::vector<float> last_prefill;  // TEST ONLY: the last stream's prefill logits (cbpts_last_prefill_logits)
    Bpts(const char* path, int max_len, double lo) : eng(path, max_len, 0, lo) {}
};

constexpr int PC = carthage::BptsEngine::PREFILL_CHUNK, GR = carthage::BptsEngine::PREFILL_GEMV_ROWS;

// Reused rows for ids (n): the longest common prefix with prev, below the KV length and n, then
// mode 1: rounded down to a whole PREFILL_CHUNK: every reused row was computed in a full chunk and the new prefill starts
//   on a chunk boundary of a fresh prefill, so every row meets the same kernel class as in a fresh prefill (an
//   unaligned boundary changed tokens: a short tail ran on GEMV where the fresh prefill ran GEMM);
// mode 2 (CR1): the largest keep at or below it whose first re-prefilled chunk (up to the next absolute chunk boundary,
//   prefill() chunks on them) has > GR rows or starts on a boundary; later chunks are a fresh prefill's own. Every row
//   then meets a fresh prefill's kernel class (GEMM rows do not depend on the chunk's other rows: one qgemm2 kernel
//   for every M > 16, no split-K; norms, quantize, RoPE and attention are per row), and only rows computed by a
//   GEMM-class chunk are reused (gemm_rows).
int keep_for(const Bpts& b, const int32_t* ids, int n) {
    if (!b.reuse || !b.valid) return 0;
    int lcp = 0;
    int lim = std::min({(int)b.prev.size(), b.eng.seq_len(), n - 1});
    if (b.reuse == 2) lim = std::min(lim, b.gemm_rows);
    while (lcp < lim && b.prev[lcp] == ids[lcp]) ++lcp;
    if (b.reuse == 1) return lcp / PC * PC;
    const int j = lcp / PC * PC, e = std::min(j + PC, n);
    return lcp != j && e - lcp <= GR ? std::max(j, e - (GR + 1)) : lcp;
}

// After prefilling rows [k, n) (prefill()'s absolute chunks) on reused rows that are all GEMM-class: the first row of a
// chunk of <= GR rows (a GEMV chunk), or n.
int gemm_prefix(int k, int n) {
    for (int pos = k; pos < n;) {
        const int S = std::min(PC - pos % PC, n - pos);
        if (S <= GR) return pos;
        pos += S;
    }
    return n;
}

void set_err(char* err, int errlen, const char* m) {
    if (err && errlen > 0) { strncpy(err, m, errlen - 1); err[errlen - 1] = 0; }
}

}  // namespace

extern "C" {

void* cbpts_create(const char* path, int max_len, double lo_cache_mb, char* err, int errlen) {
    try {
        if (!path) throw std::invalid_argument("null path");
        return new Bpts(path, max_len, lo_cache_mb);
    } catch (const std::exception& e) {
        set_err(err, errlen, e.what());
        return nullptr;
    }
}

// PCIe tier: stream the low planes of n non-cached layers during verification; returns the n actually used
int cbpts_set_stream_layers(void* e, int n) {
    try {
        if (!e) return -1;
        Bpts& b = *(Bpts*)e;
        b.valid = false;  // the verify path changes: nothing cached before is reusable
        return b.eng.set_stream_layers(n);
    } catch (const std::exception&) {
        return -1;
    }
}

void cbpts_destroy(void* e) { delete (Bpts*)e; }

// X5: prompt reuse 0 off (default: every request resets, the certified path) / 1 whole chunks / 2 class-preserving (CR1). Any change invalidates.
int cbpts_set_reuse(void* e, int on) {
    if (!e || on < 0 || on > 2) return -1;
    Bpts& b = *(Bpts*)e;
    b.reuse = on;
    b.valid = false;
    return 0;
}

// returns the number of tokens emitted (>= 0) or -1 on error (message in err). stats must hold >= 10 doubles: [0..6] =
// drafted, accepted, passes, prefill_ms, draft_ms, verify_ms, chain_hits (passes whose drafts were made during the
// previous pass), [7] prompt rows reused (X5), [8] copy passes, [9] copy-drafted tokens accepted (X5 Track L 3).
int cbpts_stream(void* e, const int32_t* prompt, int n, int max_new, int K, float temperature, float top_p,
                 unsigned long long seed, int (*cb)(int32_t, void*), void* user, double* stats, char* err, int errlen) {
    Bpts* bp = (Bpts*)e;
    try {
        if (!e || (n > 0 && !prompt) || n < 0 || (max_new > 0 && !cb)) throw std::invalid_argument("bad arguments");
        if (K < 0 || K > 15) throw std::invalid_argument("K must be 0..15 (verify rows <= 16)");  // round-2 C9
        Bpts& b = *bp;
        carthage::BptsStats st;
        struct Ctx { int (*cb)(int32_t, void*); void* user; } ctx{cb, user};
        auto fn = [](int32_t t, void* u) -> bool { Ctx* c = (Ctx*)u; return c->cb(t, c->user) != 0; };
        const int keep = n > 0 ? keep_for(b, prompt, n) : 0;
        b.valid = false;  // until this request's prefill is done
        b.eng.prefill_logits_out = &b.last_prefill;
        const int r = b.eng.stream(std::vector<int32_t>(prompt, prompt + n), max_new, K, temperature, top_p, seed, fn,
                                   &ctx, &st, keep);
        b.eng.prefill_logits_out = nullptr;
        if (n > 0) {  // rows [0, n) now hold this prompt's prefill (decode rows sit above n, never reused)
            b.prev.assign(prompt, prompt + n);
            b.gemm_rows = gemm_prefix(keep, n);
            b.valid = b.reuse != 0;
        }
        if (stats) {
            stats[0] = st.drafted; stats[1] = st.accepted; stats[2] = st.passes;
            stats[3] = st.prefill_ms; stats[4] = st.draft_ms; stats[5] = st.verify_ms; stats[6] = st.chain_hits;
            stats[7] = keep;
            stats[8] = st.copy_passes; stats[9] = st.copy_accepted;  // X5 Track L 3
        }
        return r;
    } catch (const std::exception& ex) {
        if (bp) { bp->eng.prefill_logits_out = nullptr; bp->valid = false; }
        set_err(err, errlen, ex.what());
        return -1;
    }
}

// X5 H03 on 7B: idle-time re-prefill. Makes ids (typically the last prompt + its answer) the cached prefix with its
// KV exactly a fresh prefill's: rows from the aligned reuse boundary on are prefilled again (the answer's decode-written
// rows included: their verify-path KV is not a prefill's, the AG1-PC "full" mode that failed). Needs reuse on.
// Returns rows reused (>= 0) or -1 (message in err; the cached prefix is then invalid).
int cbpts_warm(void* e, const int32_t* ids, int n, char* err, int errlen) {
    Bpts* bp = (Bpts*)e;
    try {
        if (!e || !ids || n < 1) throw std::invalid_argument("bad arguments");
        Bpts& b = *bp;
        if (!b.reuse) throw std::invalid_argument("warm needs prompt reuse on (cbpts_set_reuse)");
        const int keep = keep_for(b, ids, n);
        b.valid = false;
        if (keep == 0) b.eng.reset(); else b.eng.rollback(keep);
        b.eng.prefill(std::vector<int32_t>(ids + keep, ids + n));  // returns its logits: the GPU work is complete
        b.prev.assign(ids, ids + n);
        b.gemm_rows = gemm_prefix(keep, n);
        b.valid = true;
        return keep;
    } catch (const std::exception& ex) {
        if (bp) bp->valid = false;
        cudaDeviceSynchronize();  // a failed warm leaves no queued work behind it
        set_err(err, errlen, ex.what());
        return -1;
    }
}

// TEST ONLY: copies the last stream's prefill logits (vocab floats) to out; returns vocab or -1.
int cbpts_last_prefill_logits(void* e, float* out, int cap) {
    if (!e || !out) return -1;
    const std::vector<float>& v = ((Bpts*)e)->last_prefill;
    if (v.empty() || (int)v.size() > cap) return -1;
    std::copy(v.begin(), v.end(), out);
    return (int)v.size();
}

int cbpts_vocab(void* e) { return e ? ((Bpts*)e)->eng.vocab() : -1; }

int cbpts_eos(void* e, int32_t* out, int cap) {
    if (!e || (cap > 0 && !out)) return -1;
    auto& v = ((Bpts*)e)->eng.eos;
    int n = 0;
    for (int x : v) if (n < cap) out[n++] = x;
    return n;
}
}
