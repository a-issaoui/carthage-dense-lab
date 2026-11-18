// C ABI of the fast dense engine for the server (ctypes; results/step5/PREREG_EC1.md): no PyTorch in the serving hot
// path. Greedy decoding issues exactly the certified `carthage-native session` G sequence (argmax_host(prefill), then
// decode_greedy) so its tokens are those of the certified engine; sampling runs on the CPU (native/sampling.h).
// EC1 v1 (results/step5/PREREG_EC1V1.md): opt-in cross-request PROMPT reuse (cdense_set_reuse); off = exactly v0.
#include "engine.h"
#include <cuda_runtime.h>
#include "sampling.h"
#include "trace.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

int gemv_max_rows();  // kernels/carthage_qlinear.cu GEMV_MAXM (global, like the kernel)

namespace {
constexpr int FRESH_CHUNK = 512;  // the certified session's prefill chunk
const int GEMV_ROWS = gemv_max_rows();  // a pass of <= GEMV_MAXM rows takes the row-wise kernels (different reduction order)

// prefill chunk: 512 = the certified session (GEMM prefill); CARTHAGE_DENSE_PREFILL_CHUNK=16 = row-wise kernels only,
// bit-exact with the Python oracle (diagnostic: PREREG_EC1 Amendment 2)
// Read once per process (like the engine's other launch policy): a per-request getenv could race with a Python
// thread writing os.environ while a ctypes call has released the GIL.
int prefill_chunk() {
    static const int chunk = [] {
        const char* e = std::getenv("CARTHAGE_DENSE_PREFILL_CHUNK");
        if (!e) return FRESH_CHUNK;
        char* end = nullptr;  // strtol, not atoi: an out-of-range atoi is undefined; trailing garbage is not a value
        const long c = std::strtol(e, &end, 10);
        return end != e && !*end && c >= 1 && c <= FRESH_CHUNK ? (int)c : FRESH_CHUNK;
    }();
    return chunk;
}
// HWT2c: VRAM for whole GPU expert layers (MoE models; the same variable and default as carthage-native's CLI). Was a
// hard-coded 0, so a served MoE model kept every expert on the CPU whatever its measured config said.
double expert_gpu_mb() {
    const char* e = std::getenv("CARTHAGE_EXPERT_GPU_MB");
    if (!e || !std::strcmp(e, "auto")) return -1.0;  // N5 G360: auto = the NE1 cache, sized by cdense_expert_fit
    const double v = std::atof(e);
    return v > 0.0 ? v : 0.0;
}
double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
void set_err(char* err, int errlen, const char* m) {
    if (err && errlen > 0) { strncpy(err, m, errlen - 1); err[errlen - 1] = 0; }
}

// N35 P10: a slot with recurrent state (Gated DeltaNet) goes back to 0 only (Engine::rollback), and stage 4 keeps no
// snapshot of it: prefix reuse, warm and speculation are refused for such a family by name, so every request prefills
// from a reset slot (prepare: k = 0) and no path reaches a partial rollback
void refuse_recurrent(const carthage::Engine& eng, const char* what) {
    if (eng.recurrent())
        throw std::invalid_argument(std::string(what) + " is off for a family with recurrent state (Gated DeltaNet): "
                                    "no partial rollback without a snapshot, every request prefills from 0");
}

struct Dense {
    carthage::Engine eng;
    int align = 0;                 // EC1 v1 reuse alignment: 0 off, else 64 / 512
    std::vector<int32_t> prev;     // the previous successful request's prompt ids (bounded by max_len)
    bool valid = false;            // prev's KV is in slot 0 (positions [0, prev.size()))
    int prefill_reused = -1;       // rows the current request's prefill reused, once it is done (-1: running / none)
    bool unsafe_tail = false;      // TEST ONLY (mutant): skip the kernel-class rule
    std::unique_ptr<carthage::Engine> draft;  // DD1P (results/step5/PREREG_DD1P.md): draft model for greedy speculation
    int draft_k = 0;               // drafted tokens per verification pass (0 = plain decoding)
    long long d_passes = 0, d_drafted = 0, d_accepted = 0;  // T3: proof the draft actually ran (cdense_draft_counts)
    bool dpr = false;              // DPR (results/step5/PREREG_DPR.md): keep the draft's KV across requests
    std::vector<int32_t> dprev;    // DPR: the tokens in the draft's cache, in order (empty = nothing reusable)
    bool dc1 = true;               // DC1 (results/step5/PREREG_DC1.md): catch-up merged into the first draft step
    int lookup_k = 0;              // S6: prompt-lookup drafts per pass (0 off; -K adaptive up to K, as `lookup`)
    int lookup_ngram = 3;          // S6: n-gram matched against the context
    long long l_passes = 0, l_proposed = 0, l_accepted = 0;  // S6: lookup verify passes / drafted / accepted tokens
    long long l_hist[15][16] = {};  // N5 G374: the same passes by [drafted - 1][accepted]
    // N5 G387: CARTHAGE_LOOKUP_TRACE=path appends one JSON line per lookup request: its prompt and emitted ids and every
    // step as [rows, accepted, match length, ms] (a plain step is [1, 0, 0, ms]); read once, when the engine is created
    std::string l_trace = [] { const char* e = std::getenv("CARTHAGE_LOOKUP_TRACE"); return std::string(e ? e : ""); }();
    // N5 E68: the pass structure the two counters above do not see (cdense_spec_detail): plain decode steps (no lookup
    // match and K = 0), the draft's one-row decode_greedy steps (the M == 1 launches G164's PF serves), its catch-up rows
    // (<= 16 per verify_greedy call) and its DC1 2-row merges
    long long s_plain = 0, s_draft_decode = 0, s_draft_catchup = 0, s_draft_merges = 0;
    std::vector<int32_t> pred;     // X5 predicted output: token ids for the NEXT stream only (cdense_set_prediction)
    carthage::SampleWorkspace sample_ws;  // sampled streams: per-token sampler buffers, reused
    Dense(const char* path, int max_len) : eng(path, 1, max_len, FRESH_CHUNK, 0, expert_gpu_mb()) {}
};

// Kernel class of row r in a FRESH prefill of n rows chunked at absolute multiples of FRESH_CHUNK: true = GEMM (its
// chunk has > GEMV_ROWS rows).
bool fresh_gemm(int r, int n) {
    const int c0 = r / FRESH_CHUNK * FRESH_CHUNK;
    return std::min(n, c0 + FRESH_CHUNK) - c0 > GEMV_ROWS;
}

// Reuse boundary k for prompt p (n ids), or 0: the largest multiple of align with k <= LCP(prev, p), k < n, such that
// prefilling [k, n) in pieces cut at absolute multiples of FRESH_CHUNK gives EVERY row the same kernel class as a fresh
// prefill (PREREG_EC1V1: the re-prefilled rows never change GEMM <-> GEMV).
int reuse_k(const Dense& d, const int32_t* p, int n) {
    // F6: the reuse rule assumes fresh prefills cut at FRESH_CHUNK; another diagnostic chunk = no reuse (bitwise identity)
    if (!d.align || !d.valid || prefill_chunk() != FRESH_CHUNK) return 0;
    int lcp = 0;
    const int lim = std::min<int>((int)d.prev.size(), n - 1);  // at least one new row
    while (lcp < lim && d.prev[lcp] == p[lcp]) ++lcp;
    for (int k = lcp / d.align * d.align; k > 0; k -= d.align) {
        if (d.unsafe_tail) return k;
        bool ok = true;
        for (int s = k; s < n && ok;) {  // pieces [s, e) cut at absolute FRESH_CHUNK boundaries
            const int e = std::min(n, (s / FRESH_CHUNK + 1) * FRESH_CHUNK);
            const bool gemm = e - s > GEMV_ROWS;
            for (int r = s; r < e && ok; ++r) ok = fresh_gemm(r, n) == gemm;
            s = e;
        }
        if (ok) return k;
    }
    return 0;
}

// Prefill of prompt p into slot 0; reuses [0, k) when allowed. *k_out = rows reused. Greedy requests get the next
// token from the device argmax (*tok; 4-byte copy) and an empty vector; sampled requests get the last row's logits.
// Only the final piece projects the vocabulary: earlier pieces' logits were always discarded.
std::vector<float> prepare(Dense& d, const int32_t* p, int n, int* k_out, bool greedy, int32_t* tok) {
    carthage::trace::Range r("capi.prepare");
    const int k = reuse_k(d, p, n);
    *k_out = k;
    d.prefill_reused = -1;
    if (carthage::trace::log_on())  // semantics only (durations: the NVTX ranges on the profiler timeline)
        carthage::trace::log_line("{\"engine\":\"dense\",\"event\":\"prepare\",\"prompt\":" + std::to_string(n) +
                                  ",\"reused\":" + std::to_string(k) + ",\"align\":" + std::to_string(d.align) + "}");
    d.valid = false;  // until this request finishes successfully
    auto last = [&](const std::vector<int32_t>& ids, int chunk, bool align = false) {
        std::vector<float> lg;
        if (!greedy) lg = d.eng.prefill(0, ids, chunk, align);
        else *tok = d.eng.prefill_greedy(0, ids, chunk, align);
        d.prefill_reused = k;  // the prefill is done (every path ends in this piece)
        return lg;
    };
    if (!k) {
        d.eng.reset(0);
        return last(std::vector<int32_t>(p, p + n), prefill_chunk());  // = v0
    }
    d.eng.rollback(0, k);  // engine.h: keep the first k positions
    if (d.eng.seq_len(0) != k) throw std::runtime_error("reuse: rollback did not leave k positions");
    // pieces cut at absolute FRESH_CHUNK boundaries (reuse_k returns k < n); the engine groups them (G366 d)
    return last(std::vector<int32_t>(p + k, p + n), FRESH_CHUNK, true);
}

// X5 H03: KV of ids into slot 0 as a fresh prefill of ids would leave it (no logits), reusing [0, k) under the same
// rule as prepare(). The rows a decode wrote (the previous answer: row-wise kernels, not a prefill's) are replaced.
int warm(Dense& d, const int32_t* p, int n) {
    carthage::trace::Range r("capi.warm");
    const int k = reuse_k(d, p, n);
    if (carthage::trace::log_on())
        carthage::trace::log_line("{\"engine\":\"dense\",\"event\":\"warm\",\"ids\":" + std::to_string(n) +
                                  ",\"reused\":" + std::to_string(k) + "}");
    d.valid = false;
    if (k) {
        d.eng.rollback(0, k);
        if (d.eng.seq_len(0) != k) throw std::runtime_error("warm: rollback did not leave k positions");
    } else {
        d.eng.reset(0);
    }
    // pieces cut at absolute FRESH_CHUNK boundaries, as a fresh prefill of n rows
    if (k < n) d.eng.prefill_kv(0, std::vector<int32_t>(p + k, p + n), FRESH_CHUNK, true);
    // prefill_kv only queues: finish here, so the warm is done when the call returns (idle time, not the next TTFT)
    const cudaError_t st = cudaDeviceSynchronize();
    if (st != cudaSuccess) throw std::runtime_error(std::string("warm: ") + cudaGetErrorString(st));
    return k;
}

void commit(Dense& d, const int32_t* p, int n) {
    d.prev.assign(p, p + n);
    d.valid = d.align != 0;
}

// N5 G410: a prefill stopped by the cancel flag ends the run with no token (finish 2, the callback-stop code); the rows
// it did (whole groups of 512-row pieces cut at absolute multiples, after the reused [0, k)) are kept as the record
bool stopped_prefill(Dense& d, const int32_t* p, int n, int k, double ms, double* stats) {
    if (!d.eng.prefill_stopped()) return false;
    commit(d, p, std::min(n, d.eng.seq_len(0)));
    if (stats) {
        stats[0] = ms; stats[1] = 0; stats[2] = 2; stats[3] = 0; stats[4] = k; stats[5] = n; stats[6] = 0;
    }
    return true;
}

void check_args(Dense& d, const int32_t* prompt, int n, int max_new) {
    if (n <= 0 || !prompt || max_new < 0) throw std::invalid_argument("bad arguments");
    if ((long long)n + max_new > d.eng.max_len()) throw std::invalid_argument("prompt + max_new exceeds max_len");
    const int V = d.eng.config().vocab;
    for (int i = 0; i < n; ++i)
        if (prompt[i] < 0 || prompt[i] >= V) throw std::invalid_argument("prompt token out of range");
}
}  // namespace

extern "C" {

// ABI version: runtime/native_dense.py refuses a library whose version differs (Codex EC1 plan #12). 2: EC1 v1 reuse.
int cdense_abi_version() { return 15; }  // 3: DD1P draft speculation (cdense_set_draft); 4: DC1 (cdense_set_draft_merge); 5: DPR (cdense_set_draft_reuse, stats[6]); 6: S6 lookup (cdense_set_lookup, cdense_lookup_counts); 7: R1 tokenizer + chat templates (ctok_*, native/capi_tokenizer.cpp); 8: P2 cdense_stream_ex (sampling options, logprobs); 9: X5 cdense_set_prediction; 10: X5 H03 cdense_warm; 11: G162 cdense_verify_stats; 12: N5 E68 cdense_spec_detail; 13: N5 E52 cdense_xdet_begin / cdense_xdet_read; 14: cdense_prefill_reused + ctok_chat_source (/v1/messages); 15: N5 G374 cdense_lookup_hist

// v0: one slot, dense models only (no expert placement knob; Codex EC1 plan #15). err: NUL-terminated, may be null.
void* cdense_create(const char* path, int max_len, char* err, int errlen) {
    try {
        if (!path) throw std::invalid_argument("null path");
        if (max_len < 2) throw std::invalid_argument("max_len >= 2");
        auto d = std::make_unique<Dense>(path, max_len);
        d->eng.warm_decode_graph();  // first-request TTFT: no lazy capture on the request path
        return d.release();
    } catch (const std::exception& e) {
        set_err(err, errlen, e.what());
        return nullptr;
    }
}

void cdense_destroy(void* e) { delete (Dense*)e; }

// N5 G360: with CARTHAGE_EXPERT_GPU_MB unset or "auto", a MoE model's expert cache (NE1) is empty after create; this
// sizes it to what cap_mib (the device's budget, the caller's reserve already taken off) leaves beyond the device
// memory in use now. Once, before the first request; a no-op on a dense model, an explicit budget or a second call.
// *blocks = the cache's expert blocks. 0, or -1 with err (the cache then stays empty: every expert on the CPU).
// The device memory in use now (every process), MiB: what cdense_expert_fit measures the cap against. -1 on error.
double cdense_device_used_mib(void* e) {
    try {
        return e ? (double)((Dense*)e)->eng.vram_bytes() / 1048576.0 : -1.0;
    } catch (const std::exception&) {
        return -1.0;
    }
}
int cdense_expert_fit(void* e, double cap_mib, long long* blocks, char* err, int errlen) {
    if (!e || !blocks) { set_err(err, errlen, "null argument"); return -1; }
    try {
        *blocks = ((Dense*)e)->eng.expert_fit(cap_mib);
        return 0;
    } catch (const std::exception& ex) {
        set_err(err, errlen, ex.what());
        return -1;
    }
}

// N5 G380 b: the KV / expert-cache boundary: out[0] elastic layout (0 / 1), out[1] the KV stride in positions, out[2]
// the cache's usable blocks, out[3] growths, out[4] shrinks, out[5] the resident blocks the growths evicted
int cdense_kv_state(void* e, long long* out) {
    if (!e || !out) return -1;
    ((Dense*)e)->eng.kv_state(out);
    return 0;
}

// T3: cumulative draft-model speculation counters since creation: out[0] passes, out[1] drafted, out[2] accepted
int cdense_draft_counts(void* e, long long* out) {
    if (!e || !out) return -1;
    const Dense& d = *(Dense*)e;
    out[0] = d.d_passes; out[1] = d.d_drafted; out[2] = d.d_accepted;
    return 0;
}

int cdense_vocab(void* e) { return e ? ((Dense*)e)->eng.config().vocab : -1; }
// ABI 14: the prompt rows the current (or last) stream's prefill reused (EC1 v1), from the moment its prefill is done
// (so from its first callback on; stats[4] reports the same at the end); -1 while a prefill runs or before any. Read it
// from the streaming thread (the server's callback), as every call on a handle.
int cdense_prefill_reused(void* e) { return e ? ((Dense*)e)->prefill_reused : -1; }

// DD1P: attach a draft model (path, loaded once; null = keep the loaded one) and set K (0..8; 0 = plain decoding).
// Greedy requests then run exact draft-model speculation: the target verifies [cur, d_1..d_K] in one pass and keeps the
// longest agreeing prefix, so the tokens are plain greedy's (verified by tests/test_dense_draft.py). Sampled requests
// always decode plainly. With prompt lookup on as well (N5 G157c), lookup drafts first and the draft model only when
// lookup finds no match (queue 34: x1.39 on the held-out 3B, +23% over lookup alone). Returns 0, or -1 with err.
int cdense_set_draft(void* e, const char* draft_path, int k, char* err, int errlen) {
    try {
        if (!e || k < 0 || k > 8) throw std::invalid_argument("bad arguments (k in 0..8)");
        Dense& d = *(Dense*)e;
        if (draft_path || k > 0) refuse_recurrent(d.eng, "draft-model speculation");
        if (draft_path) {
            auto dr = std::make_unique<carthage::Engine>(draft_path, 1, d.eng.max_len(), FRESH_CHUNK, 0, 0.0);
            if (dr->config().vocab != d.eng.config().vocab) throw std::invalid_argument("draft vocab != target vocab");
            refuse_recurrent(*dr, "draft-model speculation with this draft");  // the draft rolls back too (DC1, DPR)
            d.draft = std::move(dr);
            d.dprev.clear();
        }
        if (k > 0 && !d.draft) throw std::invalid_argument("no draft model loaded");
        if (k > 0) {  // N5 G6: the verify graphs (k + 1 rows) and the draft's own decode graphs, before a request
            d.eng.warm_rows_graphs(k + 1);
            d.draft->warm_decode_graph();
            d.draft->warm_rows_graphs(2);  // DC1's 2-row catch-up step
        }
        d.draft_k = k;  // only once the warm-up succeeded (Codex c3 #4)
        return 0;
    } catch (const std::exception& ex) {
        set_err(err, errlen, ex.what());
        return -1;
    }
}

// DPR: on != 0 keeps the draft model's KV cache across requests - the next greedy speculative request rolls the draft
// back to the longest common prefix of its prompt and the draft's cached tokens and prefills only the rest. Exact by
// construction: draft numerics never reach the output (the target verifies every token). The kept cache always equals
// the draft's real contents: an exception once the draft is touched clears it; a callback stop, an argument error
// (before the draft is touched) or a sampled request leave draft and record consistent, so they keep it. Returns 0, or -1.
int cdense_set_draft_reuse(void* e, int on) {
    if (!e) return -1;
    Dense& d = *(Dense*)e;
    d.dpr = on != 0;
    d.dprev.clear();
    return 0;
}

// DC1: on != 0 (default) merges the draft's one-token catch-up after a fully accepted pass into its first draft step
// (one 2-row draft call instead of two 1-row calls); 0 = DD1P's classic loop. Draft-only: tokens unchanged. Returns 0 / -1.
int cdense_set_draft_merge(void* e, int on) {
    if (!e) return -1;
    ((Dense*)e)->dc1 = on != 0;
    return 0;
}

// S6 (reports/speculation/S6_PREREG.md): exact prompt-lookup speculation for greedy requests. k: 0 off, 1..16 drafts (at
// most 15 per pass: the verify pass holds 16 rows)
// per pass, -1..-16 adaptive up to |k| (start 4 or |k|, double after a fully accepted draft, accepted + 1 after a
// rejection: the `carthage-native lookup` rule). The draft is the k tokens that followed the most recent earlier
// occurrence of the context's last `ngram` tokens (ngram 0: the longest earlier repeat of the suffix, 2..16 tokens); the target verifies [cur, drafts] in one pass and keeps the longest
// agreeing prefix, so the tokens are plain greedy's. No match: a plain decode step. Sampled requests decode plainly.
// With a draft model too (N5 G157c): lookup first; the draft drafts when lookup finds no match. Returns 0, or -1 with err.
int cdense_set_lookup(void* e, int k, int ngram, char* err, int errlen) {
    try {
        if (!e || k < -16 || k > 16 || ngram < 0 || ngram > 8) throw std::invalid_argument("bad arguments (k in -16..16, ngram in 0..8)");
        Dense& d = *(Dense*)e;
        if (k != 0) refuse_recurrent(d.eng, "prompt-lookup speculation");
        if (k != 0) d.eng.warm_rows_graphs((k < 0 ? -k : k) + 1);  // N5 G6: verify graphs before a request
        d.lookup_k = k;  // only once the warm-up succeeded (Codex c3 #5)
        d.lookup_ngram = ngram;
        return 0;
    } catch (const std::exception& ex) {
        set_err(err, errlen, ex.what());
        return -1;
    }
}

// X5 predicted output (OpenAI `prediction`): token ids the caller expects the next cdense_stream to produce, used only
// as exact drafts. That stream (greedy only; a sampled one ignores it) searches the prompt followed by these ids for the
// longest repeat (2..16 tokens) of its context's suffix, alongside the context itself, and verifies the continuation as
// a lookup draft: the tokens stay plain greedy's. Speculation runs even when lookup is off (adaptive drafts up to 15).
// The ids are consumed by the next cdense_stream or cdense_stream_ex call whatever its outcome; n = 0 clears them.
// Returns 0, or -1 with err (an id outside the vocabulary, n > max_len).
int cdense_set_prediction(void* e, const int32_t* ids, int n, char* err, int errlen) {
    try {
        if (!e || n < 0 || (n > 0 && !ids)) throw std::invalid_argument("bad arguments");
        Dense& d = *(Dense*)e;
        d.pred.clear();  // a rejected replacement must not leave an earlier prediction in place (Codex r1 #1)
        if (n == 0) return 0;
        refuse_recurrent(d.eng, "predicted-output speculation");
        if (n > d.eng.max_len()) throw std::invalid_argument("prediction longer than max_len");
        const int V = d.eng.config().vocab;
        for (int i = 0; i < n; ++i)
            if (ids[i] < 0 || ids[i] >= V) throw std::invalid_argument("prediction token out of range");
        d.pred.assign(ids, ids + n);
        return 0;
    } catch (const std::exception& ex) {
        set_err(err, errlen, ex.what());
        return -1;
    }
}

// S6: cumulative lookup counters since creation: out[0] verify passes, out[1] drafted, out[2] accepted tokens
int cdense_lookup_counts(void* e, long long* out) {
    if (!e || !out) return -1;
    const Dense& d = *(Dense*)e;
    out[0] = d.l_passes; out[1] = d.l_proposed; out[2] = d.l_accepted;
    return 0;
}

// N5 G374: the lookup verify passes since creation by drafted (1..15) and accepted (0..drafted) tokens:
// out[(drafted - 1) * 16 + accepted], 240 entries
int cdense_lookup_hist(void* e, long long* out) {
    if (!e || !out) return -1;
    const Dense& d = *(Dense*)e;
    for (int m = 0; m < 15; ++m)
        for (int a = 0; a < 16; ++a) out[m * 16 + a] = d.l_hist[m][a];
    return 0;
}

// N5 E68: the pass structure since creation: out[0] plain decode steps, out[1] the draft's one-row decode steps, out[2]
// its catch-up rows, out[3] its DC1 merges; writes min(n, 4) values and returns 4 (a later ABI may append), -1 on a bad
// argument. With cdense_draft_counts / cdense_lookup_counts a stream's tokens are 1 + sum over passes (accepted + 1) +
// plain steps, less what a stop or max_new cut from its last pass.
int cdense_spec_detail(void* e, long long* out, int n) {
    if (!e || (n > 0 && !out) || n < 0) return -1;
    const Dense& d = *(Dense*)e;
    const long long s[4] = {d.s_plain, d.s_draft_decode, d.s_draft_catchup, d.s_draft_merges};
    for (int i = 0; i < n && i < 4; ++i) out[i] = s[i];
    return 4;
}

// N5 G162: the target engine's verifier statistics in Engine::verify_stats' order (max_verify_rows,
// graph_verify_passes, eager_verify_passes; the draft model's own passes are not included): writes min(n, 3) values and
// returns 3, the number available (a later ABI may append fields), or -1 on a bad argument
int cdense_verify_stats(void* e, unsigned long long* out, int n) {
    if (!e || (n > 0 && !out) || n < 0) return -1;
    uint64_t s[3];
    ((Dense*)e)->eng.verify_stats(s);
    for (int i = 0; i < n && i < 3; ++i) out[i] = s[i];
    return 3;
}

// compute capability of the current device as major * 10 + minor (EC1 v1 build / GPU lock, PREREG Amendment 1 #9), or -1
int cdense_device_cc() {
    int dev = 0, ma = 0, mi = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
        return -1;
    return ma * 10 + mi;
}

// EC1 v1: prompt reuse alignment 0 (off, default) / 64 / 512; unsafe_tail != 0 is the TEST-ONLY mutant. Any change
// invalidates the cached prompt. Returns 0, or -1 for an unsupported value, or -2 (N35 P10) for align != 0 on a family
// with recurrent state: no reuse without a snapshot (refuse_recurrent; the setting is then left as it was).
// N5 G410: the run's cancel flag (a std::atomic<bool> the caller owns and keeps alive while it is set; null: none),
// read by the prefill between groups; groups >= 0 also stops after that many groups (a test knob; -1: off)
int cdense_set_stop(void* e, const void* flag, int groups) {
    if (!e) return -1;
    auto& d = *static_cast<Dense*>(e);
    d.eng.set_stop(static_cast<const std::atomic<bool>*>(flag));
    d.eng.set_stop_after(groups);
    // the draft's prompt prefill too (Codex): stopped, it leaves a prefix of the prompt, which the run's end records as
    // dprev (clamped to the draft's length); the first token's callback then ends the run
    if (d.draft) d.draft->set_stop(static_cast<const std::atomic<bool>*>(flag));
    return 0;
}

int cdense_set_reuse(void* e, int align, int unsafe_tail) {
    if (!e || (align != 0 && align != 64 && align != 512)) return -1;
    Dense& d = *(Dense*)e;
    if (align != 0 && d.eng.recurrent()) return -2;
    d.align = align;
    d.unsafe_tail = unsafe_tail != 0;
    d.valid = false;
    return 0;
}

// X5 H03 idle-time re-prefill: make ids (typically the last prompt + its answer) the cached prompt, its KV exactly a
// fresh prefill's, so the next request reuses it through the EC1 v1 rule. Needs reuse on (cdense_set_reuse) and a
// fresh-chunk prefill. Returns rows reused (>= 0) or -1 (message in err; the cached prompt is then invalid).
int cdense_warm(void* e, const int32_t* ids, int n, char* err, int errlen) {
    Dense* dp = (Dense*)e;
    try {
        if (!dp) throw std::invalid_argument("bad arguments");
        Dense& d = *dp;
        check_args(d, ids, n, 0);
        refuse_recurrent(d.eng, "warm");
        if (!d.align) throw std::invalid_argument("warm needs prompt reuse on (cdense_set_reuse)");
        if (prefill_chunk() != FRESH_CHUNK) throw std::invalid_argument("warm needs the fresh prefill chunk");
        const int k = warm(d, ids, n);
        commit(d, ids, n);
        return k;
    } catch (const std::exception& ex) {
        if (dp) dp->valid = false;
        cudaDeviceSynchronize();  // a failed warm leaves no queued prefill behind it (Codex H03 r1 #1)
        set_err(err, errlen, ex.what());
        return -1;
    }
}

// fp32 logits of the token after ids (slot 0, reset first, no reuse, prompt cache invalidated): logprobs / divergence
// analysis. out holds >= vocab floats. Returns vocab or -1 (message in err).
int cdense_prefill_logits(void* e, const int32_t* ids, int n, float* out, int cap, char* err, int errlen) {
    try {
        if (!e || !ids || n <= 0 || !out) throw std::invalid_argument("bad arguments");
        Dense& d = *(Dense*)e;
        d.valid = false;
        const int V = d.eng.config().vocab;
        if (cap < V) throw std::invalid_argument("out smaller than the vocabulary");
        if (n > d.eng.max_len()) throw std::invalid_argument("prompt exceeds max_len");
        for (int i = 0; i < n; ++i)
            if (ids[i] < 0 || ids[i] >= V) throw std::invalid_argument("token out of range");
        d.eng.reset(0);
        const std::vector<float> lg = d.eng.prefill(0, std::vector<int32_t>(ids, ids + n), prefill_chunk());
        std::copy(lg.begin(), lg.end(), out);
        return V;
    } catch (const std::exception& ex) {
        set_err(err, errlen, ex.what());
        return -1;
    }
}

// Generates up to max_new tokens after the prompt in slot 0. Each token goes to cb(token, user) as soon as it exists;
// cb returns nonzero to continue, 0 to stop. A token in stop_ids ends generation and is not passed to cb.
// Returns the tokens passed to cb (>= 0) or -1 on error (message in err). stats (>= 7 doubles since ABI 5, may be null):
// [0] prefill_ms (prompt -> first token), [1] decode_ms (the rest), [2] finish: 0 length, 1 stop token, 2 cb stop,
// 3 context full, [3] tokens emitted, [4] prompt rows reused (EC1 v1), [5] prompt rows, [6] draft prompt rows reused
// (DPR; >= 7 doubles since ABI 5).
// EC1 v1: only a request that ends with finish 0 / 1 / 3 leaves its prompt reusable; a cb stop, an error or an
// exception invalidates it (PREREG_EC1V1 Amendment 1 #10).
int cdense_stream(void* e, const int32_t* prompt, int n, int max_new, const int32_t* stop_ids, int n_stop,
                  float temperature, float top_p, unsigned long long seed, int (*cb)(int32_t, void*), void* user,
                  double* stats, char* err, int errlen) {
    Dense* dp = (Dense*)e;
    std::vector<int32_t> pred;  // X5: this request's prediction (consumed whatever the outcome)
    if (dp) pred.swap(dp->pred);
    try {
        if (!dp || n_stop < 0 || (n_stop > 0 && !stop_ids) || (max_new > 0 && !cb)) throw std::invalid_argument("bad arguments");
        Dense& d = *dp;
        check_args(d, prompt, n, max_new);
        if (!std::isfinite(temperature) || !std::isfinite(top_p)) throw std::invalid_argument("non-finite temperature / top_p");
        if (temperature > 0.f && !(top_p > 0.f && top_p <= 1.f)) throw std::invalid_argument("top_p in (0, 1]");
        const int V = d.eng.config().vocab;
        auto is_stop = [&](int32_t t) { for (int i = 0; i < n_stop; ++i) if (stop_ids[i] == t) return true; return false; };
        const bool greedy = temperature <= 0.f;
        carthage::Rng rng(seed);
        double finish = 0;
        int emitted = 0, k = 0;
        const double t0 = now_ms();
        int32_t cur = 0;
        std::vector<float> lg = prepare(d, prompt, n, &k, greedy, &cur);  // greedy: device argmax into cur
        if (stopped_prefill(d, prompt, n, k, now_ms() - t0, stats)) return 0;
        if (!greedy) cur = carthage::sample_token(lg.data(), V, temperature, top_p, rng, d.sample_ws);
        const double t1 = now_ms();
        // DD1P: greedy + a draft -> verified tokens queue up in `pending` (all but the last already in the target's cache);
        // each still passes the stop / callback / max_new checks below exactly as a plainly decoded token would
        const bool spec = greedy && d.draft && d.draft_k > 0;
        std::vector<int32_t> fed;  // tokens in the target's cache, in order (the draft catches up on them; spec only)
        if (spec) fed.assign(prompt, prompt + n);
        std::deque<int32_t> pending;
        // S6: greedy + lookup -> drafts from the context; ctx = the tokens in the target's cache, then cur
        // X5: a prediction turns lookup on for this request (P1 suffix rule, adaptive up to 15) when it is off
        const int lk_set = d.lookup_k != 0 ? d.lookup_k : (pred.empty() ? 0 : -16);
        // N5 G157c: an explicitly set lookup combines with the draft (lookup first); a prediction alone keeps lookup off
        // under draft speculation, as before
        const bool look = greedy && lk_set != 0 && (!spec || d.lookup_k != 0);
        const int lk_max = lk_set < 0 ? -lk_set : lk_set;
        int lk_cur = lk_set < 0 ? std::min(4, lk_max) : lk_max;
        std::vector<int32_t> pctx;  // X5: the prompt followed by the prediction (the prediction's first token can follow it)
        if (look && !pred.empty()) { pctx.assign(prompt, prompt + n); pctx.insert(pctx.end(), pred.begin(), pred.end()); }
        std::vector<int32_t> ctx;
        if (look) ctx.assign(prompt, prompt + n);
        const bool trace = look && !d.l_trace.empty();  // N5 G387
        std::vector<int32_t> tout;
        std::vector<std::array<double, 4>> tev;
        int dk = 0;  // DPR: draft rows reused
        if (spec) {
            carthage::Engine& dr = *d.draft;
            const int lim = d.dpr ? std::min<int>((int)d.dprev.size(), n) : 0;
            while (dk < lim && d.dprev[dk] == prompt[dk]) ++dk;
            d.dprev.clear();  // until this request leaves the draft in a known state
            if (dk) {
                dr.rollback(0, dk);
                if (dr.seq_len(0) != dk) throw std::runtime_error("DPR: draft rollback did not leave the prefix");
            } else {
                dr.reset(0);
            }
            if (dk < n) dr.prefill(0, std::vector<int32_t>(prompt + dk, prompt + n));
        }
        while (emitted < max_new) {
            if (is_stop(cur)) { finish = 1; break; }
            ++emitted;
            if (trace) tout.push_back(cur);
            if (!cb(cur, user)) { finish = 2; break; }
            if (emitted >= max_new) break;
            if ((spec || look) && !pending.empty()) { cur = pending.front(); pending.pop_front(); continue; }  // already verified
            if (d.eng.seq_len(0) + 1 > d.eng.max_len()) { finish = 3; break; }
            const int L = d.eng.seq_len(0);
            if (look) {
                ctx.push_back(cur);  // cur enters the cache with this pass
                const int room = std::min(max_new - emitted - 1, d.eng.max_len() - L - 1);
                const int want = std::min({lk_cur, room, 15}), ng = d.lookup_k != 0 ? d.lookup_ngram : 0;
                const int C = (int)ctx.size();
                std::vector<int32_t> draft;
                int mlen = ng;  // the match the draft follows (N5 G387's trace)
                int pbest = 1, pat = -1;  // X5: the longest repeat of the context's suffix in prompt + prediction
                for (int end = (int)pctx.size(); end >= 1 && pbest < 16 && want > 0; --end) {
                    int m = 0;
                    while (m < 16 && end - 1 - m >= 0 && C - 1 - m >= 0 && pctx[end - 1 - m] == ctx[C - 1 - m]) ++m;
                    if (m > pbest && end < (int)pctx.size()) { pbest = m; pat = end; }
                }
                if (ng > 0) {
                    for (int s0 = C - ng - 1; s0 >= 0 && draft.empty() && want > 0; --s0) {  // most recent earlier match
                        bool m = true;
                        for (int j = 0; j < ng && m; ++j) m = ctx[s0 + j] == ctx[C - ng + j];
                        if (m) for (int j = s0 + ng; j < C && (int)draft.size() < want; ++j) draft.push_back(ctx[j]);
                    }
                } else if (want > 0) {
                    // X5 B1 P1 (ngram 0): the longest earlier repeat (2..16 tokens) of the context's suffix, the most
                    // recent one on ties; the draft is what followed it (research/x5/b1_replay.py "suffix")
                    int best = 1, at = -1;
                    for (int end = C - 1; end >= 1 && best < 16; --end) {
                        int m = 0;
                        while (m < 16 && end - 1 - m >= 0 && ctx[end - 1 - m] == ctx[C - 1 - m]) ++m;
                        if (m > best) { best = m; at = end; }
                    }
                    if (at >= 0 && best > pbest) for (int j = at; j < C && (int)draft.size() < want; ++j) draft.push_back(ctx[j]);
                    mlen = best;
                }
                if (draft.empty() && pat >= 0) {  // the prediction wins ties and fills in when the context has no match
                    for (int j = pat; j < (int)pctx.size() && (int)draft.size() < want; ++j) draft.push_back(pctx[j]);
                    mlen = pbest;
                }
                if (!draft.empty()) {
                    std::vector<int32_t> rows{cur};
                    rows.insert(rows.end(), draft.begin(), draft.end());
                    const double tp = trace ? now_ms() : 0;
                    const std::vector<int32_t> a = d.eng.verify_greedy(0, rows);
                    int acc = 0;
                    while (acc < (int)draft.size() && draft[acc] == a[acc] && !is_stop(a[acc])) ++acc;
                    d.l_passes += 1; d.l_proposed += (long long)draft.size(); d.l_accepted += acc;
                    d.l_hist[draft.size() - 1][acc] += 1;
                    if (lk_set < 0) lk_cur = acc == (int)draft.size() ? std::min(lk_max, 2 * lk_cur) : std::max(1, acc + 1);
                    d.eng.rollback(0, L + 1 + acc);
                    if (trace) tev.push_back({(double)rows.size(), (double)acc, (double)mlen, now_ms() - tp});
                    for (int j = 0; j < acc; ++j) ctx.push_back(a[j]);
                    if (spec) {  // G157c: the draft catches up on these later (fed = the tokens in the target's cache)
                        fed.push_back(cur);
                        for (int j = 0; j < acc; ++j) fed.push_back(a[j]);
                    }
                    for (int j = 1; j <= acc; ++j) pending.push_back(a[j]);
                    cur = a[0];
                    continue;
                }
            }
            const int K = spec ? std::min({d.draft_k, max_new - emitted - 1, d.eng.max_len() - L - 1}) : 0;
            if (K > 0) {
                carthage::Engine& dr = *d.draft;
                // DC1: exactly one token behind (the last pass was fully accepted) -> feed [fed[L-1], cur] in ONE 2-row
                // call; its second row's argmax is the first draft token
                const bool merge = d.dc1 && dr.seq_len(0) == L - 1;
                const int target = L - (merge ? 1 : 0);
                while (dr.seq_len(0) < target) {  // catch-up on accepted tokens the draft has not processed (<= 16 rows a pass)
                    const int c = std::min(16, target - dr.seq_len(0));
                    d.s_draft_catchup += c;
                    dr.verify_greedy(0, std::vector<int32_t>(fed.begin() + dr.seq_len(0), fed.begin() + dr.seq_len(0) + c));
                }
                std::vector<int32_t> rows{cur};
                if (merge) rows.push_back(dr.verify_greedy(0, {fed[L - 1], cur})[1]);
                for (int j = merge ? 1 : 0; j < K; ++j) rows.push_back(dr.decode_greedy(0, rows.back()));
                d.s_draft_merges += merge; d.s_draft_decode += K - (merge ? 1 : 0);
                const double tp = trace ? now_ms() : 0;
                const std::vector<int32_t> a = d.eng.verify_greedy(0, rows);
                int acc = 0;
                while (acc < K && rows[acc + 1] == a[acc] && !is_stop(a[acc])) ++acc;
                d.d_passes += 1; d.d_drafted += K; d.d_accepted += acc;
                d.eng.rollback(0, L + 1 + acc);
                if (trace) tev.push_back({(double)rows.size(), (double)acc, 0., now_ms() - tp});  // a draft model's pass
                dr.rollback(0, std::min(dr.seq_len(0), L + 1 + acc));
                fed.push_back(cur);
                for (int j = 0; j < acc; ++j) fed.push_back(a[j]);
                if (look) for (int j = 0; j < acc; ++j) ctx.push_back(a[j]);  // G157c: cur entered ctx in the lookup step
                for (int j = 1; j <= acc; ++j) pending.push_back(a[j]);
                cur = a[0];
                continue;
            }
            if (spec) fed.push_back(cur);
            d.s_plain += 1;
            if (greedy) {
                const double tp = trace ? now_ms() : 0;
                cur = d.eng.decode_greedy(0, cur);  // = session G
                if (trace) tev.push_back({1., 0., 0., now_ms() - tp});
            } else {
                d.eng.decode_logits(0, cur, lg);  // the same pass as step(), into the reused buffer
                cur = carthage::sample_token(lg.data(), V, temperature, top_p, rng, d.sample_ws);
            }
        }
        commit(d, prompt, n);  // every finish: rows [0, n) are the prompt's prefill, decode rows sit above (G340)
        if (spec && d.dpr) {  // the draft's cache = a prefix of fed (every rollback is to <= fed.size(); clamped anyway)
            if (d.draft->seq_len(0) > (int)fed.size()) d.draft->rollback(0, (int)fed.size());
            d.dprev.assign(fed.begin(), fed.begin() + d.draft->seq_len(0));
        }
        if (stats) {
            stats[0] = t1 - t0; stats[1] = now_ms() - t1; stats[2] = finish; stats[3] = emitted; stats[4] = k; stats[5] = n;
            stats[6] = dk;
        }
        if (trace && !tev.empty()) {
            if (FILE* f = std::fopen(d.l_trace.c_str(), "a")) {
                std::fprintf(f, "{\"prompt\": [");
                for (int i = 0; i < n; ++i) std::fprintf(f, i ? ", %d" : "%d", (int)prompt[i]);
                std::fprintf(f, "], \"out\": [");
                for (size_t i = 0; i < tout.size(); ++i) std::fprintf(f, i ? ", %d" : "%d", (int)tout[i]);
                std::fprintf(f, "], \"events\": [");
                for (size_t i = 0; i < tev.size(); ++i)
                    std::fprintf(f, "%s[%d, %d, %d, %.3f]", i ? ", " : "", (int)tev[i][0], (int)tev[i][1], (int)tev[i][2], tev[i][3]);
                std::fprintf(f, "]}\n");
                std::fclose(f);
            }
        }
        return emitted;
    } catch (const std::exception& ex) {
        if (dp) dp->valid = false;
        set_err(err, errlen, ex.what());
        return -1;
    }
}

// ROADMAP P2: the extended sampling options (native/sampling.h SampleOptions: logit bias, repetition / presence /
// frequency penalties, temperature, top_k, top_p, min_p) and per-token logprobs. Every step takes the host-logits path
// (plain decoding: no draft or lookup speculation), so cdense_stream stays the path for temperature / top_p requests.
// cb(token, logprob, top_ids, top_logprobs, ntop, user): logprob and the top_logprobs (0..20; -1 = no logprobs, logprob 0)
// most likely tokens are the model's raw log-softmax at that step. Prompt reuse, stop ids, the callback stop and stats are as cdense_stream.
struct CSampling {
    float temperature, top_p, min_p, repetition_penalty, presence_penalty, frequency_penalty;
    int top_k, n_bias;
    const int32_t* bias_ids;
    const float* bias_vals;
    unsigned long long seed;
};

int cdense_stream_ex(void* e, const int32_t* prompt, int n, int max_new, const int32_t* stop_ids, int n_stop,
                     const CSampling* so, int top_logprobs,
                     int (*cb)(int32_t, float, const int32_t*, const float*, int, void*), void* user, double* stats,
                     char* err, int errlen) {
    Dense* dp = (Dense*)e;
    if (dp) dp->pred.clear();  // X5: a prediction is for one request; this path never speculates
    try {
        // top_logprobs: -1 no logprobs (cb gets 0), 0 the chosen token's only, 1..20 also that many alternatives
        if (!dp || !so || n_stop < 0 || (n_stop > 0 && !stop_ids) || (max_new > 0 && !cb) || top_logprobs < -1 ||
            top_logprobs > 20 || so->n_bias < 0 || (so->n_bias > 0 && (!so->bias_ids || !so->bias_vals)))
            throw std::invalid_argument("bad arguments");
        Dense& d = *dp;
        check_args(d, prompt, n, max_new);
        const int V = d.eng.config().vocab;
        carthage::SampleOptions o;
        o.temperature = so->temperature; o.top_p = so->top_p; o.min_p = so->min_p; o.top_k = so->top_k;
        o.repetition_penalty = so->repetition_penalty; o.presence_penalty = so->presence_penalty;
        o.frequency_penalty = so->frequency_penalty;
        for (int i = 0; i < so->n_bias; ++i) o.logit_bias.emplace_back(so->bias_ids[i], so->bias_vals[i]);
        o.validate(V);
        auto is_stop = [&](int32_t t) { for (int i = 0; i < n_stop; ++i) if (stop_ids[i] == t) return true; return false; };
        const bool want_lp = top_logprobs >= 0;
        carthage::Rng rng(so->seed);
        carthage::PenaltyState st;
        st.reset(V, prompt, n);
        const bool shaped = !o.logit_bias.empty() || o.repetition_penalty != 1.f || o.presence_penalty != 0.f ||
                            o.frequency_penalty != 0.f;
        double finish = 0;
        int emitted = 0, k = 0;
        const double t0 = now_ms();
        int32_t unused = 0;
        std::vector<float> lg = prepare(d, prompt, n, &k, false, &unused);
        if (stopped_prefill(d, prompt, n, k, now_ms() - t0, stats)) return 0;
        std::vector<float> work;
        std::vector<int32_t> top_ids;
        std::vector<float> top_lps;
        double t1 = -1;
        while (emitted < max_new) {
            const std::vector<float>* l = &lg;
            if (shaped) { work = lg; carthage::apply_penalties(work, o, st); l = &work; }
            const int32_t cur = carthage::sample_processed(*l, o, rng, d.sample_ws);
            if (t1 < 0) t1 = now_ms();
            if (is_stop(cur)) { finish = 1; break; }
            const float lp = want_lp ? carthage::raw_logprobs(lg.data(), V, cur, top_logprobs, top_ids, top_lps) : 0.f;
            ++emitted;
            if (!cb(cur, lp, top_ids.data(), top_lps.data(), (int)top_ids.size(), user)) { finish = 2; break; }
            st.add_generated(cur);
            if (emitted >= max_new) break;
            if (d.eng.seq_len(0) + 1 > d.eng.max_len()) { finish = 3; break; }
            d.eng.decode_logits(0, cur, lg);
        }
        if (t1 < 0) t1 = now_ms();
        commit(d, prompt, n);  // every finish: rows [0, n) are the prompt's prefill, decode rows sit above (G340)
        if (stats) {
            stats[0] = t1 - t0; stats[1] = now_ms() - t1; stats[2] = finish; stats[3] = emitted; stats[4] = k; stats[5] = n;
            stats[6] = 0;
        }
        return emitted;
    } catch (const std::exception& ex) {
        if (dp) dp->valid = false;
        set_err(err, errlen, ex.what());
        return -1;
    }
}

// TEST ONLY (N5 E52, the X-DET layer trace): from now on every eager prefill pass hashes each of forward's stage points
// on the GPU, without changing the path (Engine::xdet_begin); cap = the marks kept. 0, or -1 with err.
int cdense_xdet_begin(void* e, int cap, char* err, int errlen) {
    try {
        if (!e) throw std::invalid_argument("bad arguments");
        ((Dense*)e)->eng.xdet_begin(cap);
        return 0;
    } catch (const std::exception& ex) {
        set_err(err, errlen, ex.what());
        return -1;
    }
}

// TEST ONLY (N5 E52): stops the trace; writes min(n, cap) marks (hashes[i], layers[i]; stage names joined by '\n' into
// stages, NUL-terminated) and *dropped (marks past xdet_begin's cap); returns n, the marks recorded, or -1 with err.
int cdense_xdet_read(void* e, unsigned long long* hashes, int* layers, char* stages, int stages_len, int cap,
                     int* dropped, char* err, int errlen) {
    try {
        if (!e || cap < 0 || (cap > 0 && (!hashes || !layers)) || !stages || stages_len < 1 || !dropped)
            throw std::invalid_argument("bad arguments");
        carthage::Engine& eng = ((Dense*)e)->eng;
        std::string names;  // sized and checked before the trace is consumed: a short buffer can retry (Codex xdet r1 #3)
        for (size_t i = 0; i < eng.xdet_marks().size(); ++i) names += (i ? "\n" : "") + std::string(eng.xdet_marks()[i].second);
        if (names.size() >= static_cast<size_t>(stages_len)) throw std::length_error("stages buffer too small");  // #4
        const auto t = eng.xdet_end(dropped);
        for (size_t i = 0; i < t.size() && i < static_cast<size_t>(cap); ++i) {
            hashes[i] = std::get<2>(t[i]);
            layers[i] = std::get<0>(t[i]);
        }
        std::copy(names.begin(), names.end(), stages);
        stages[names.size()] = '\0';
        return (int)t.size();
    } catch (const std::exception& ex) {
        set_err(err, errlen, ex.what());
        return -1;
    }
}

// TEST ONLY (EC1 v1 acceptance 1): the same prompt preparation as cdense_stream (reuse included), then `steps` greedy
// tokens decoded through step() (logits copied each step). Writes tokens[steps] and logits[steps + 1][vocab] (prefill
// logits first). Returns rows reused (>= 0) or -1. A successful call leaves its prompt reusable, as a stream would.
int cdense_debug_generate(void* e, const int32_t* prompt, int n, int steps, int32_t* tokens, float* logits,
                          char* err, int errlen) {
    Dense* dp = (Dense*)e;
    try {
        if (!dp || steps < 0 || !tokens || !logits) throw std::invalid_argument("bad arguments");
        Dense& d = *dp;
        check_args(d, prompt, n, steps);
        const size_t V = d.eng.config().vocab;
        int k = 0;
        int32_t unused = 0;
        std::vector<float> lg = prepare(d, prompt, n, &k, false, &unused);
        if (d.eng.prefill_stopped()) throw std::runtime_error("debug_generate: the prefill was stopped (cdense_set_stop)");
        for (int i = 0; i <= steps; ++i) {
            std::copy(lg.begin(), lg.end(), logits + (size_t)i * V);
            if (i == steps) break;
            tokens[i] = carthage::argmax_greedy(lg.data(), (int)lg.size());
            lg = d.eng.step({{0, {tokens[i]}}});
        }
        commit(d, prompt, n);
        return k;
    } catch (const std::exception& ex) {
        if (dp) dp->valid = false;
        set_err(err, errlen, ex.what());
        return -1;
    }
}
}
