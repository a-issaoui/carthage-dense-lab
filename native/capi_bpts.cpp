// C ABI of the BPTS engine for the server (ctypes): no PyTorch in the serving hot path.
#include "engine_bpts.h"

#include <cuda_runtime.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

// A slot's X5 prompt-reuse state (AG1-PC "prompt" rule, PREREG_AG1PC: 36 / 36 bit-exact; CR1).
struct Reuse {
    int gemm_rows = 0;              // prev's leading rows all computed by a GEMM-class prefill chunk (CR1)
    bool valid = false;             // prev's rows [0, prev.size()) hold a prefill's KV (no decode-written row)
    std::vector<int32_t> prev;      // the last prefilled ids (a request's prompt, or a warmed prompt + answer)
};

// X5 P3: one request of the batch scheduler; its caller waits on cv for tokens (delivered in the caller's thread)
struct Req {
    std::vector<int32_t> prompt;
    int max_new = 0, K = 3;
    float temperature = 0.f, top_p = 1.f;
    unsigned long long seed = 0;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<int32_t> toks;
    bool done = false;
    std::string err;
    std::atomic<bool> cancel{false};
    int emitted = 0;  // handed over (scheduler side)
    double stats[10] = {0};
};

// The handle: the engine, the reuse state per slot and, with > 1 slot, the batch scheduler (one thread owns the engine)
struct Bpts {
    carthage::BptsEngine eng;
    int reuse = 0;                  // reuse the previous prompt's prefilled rows: 0 off, 1 whole PREFILL_CHUNKs (AG1-PC),
                                    // 2 class-preserving (X5 CR1)
    std::vector<Reuse> rs;          // per slot; the single-sequence API uses slot 0
    std::vector<float> last_prefill;  // TEST ONLY: the last stream's prefill logits (cbpts_last_prefill_logits)
    int slots = 1;
    std::vector<int> kpol{3, 1, 1, 0};  // batch rounds' K by active users (1, 2, 3, 4+): CARTHAGE_BATCH_K
    int piece = 0;  // P3b: > 16 = a joining prompt prefills this many rows between rounds (CARTHAGE_BATCH_PIECE; 0 = all)
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Req*> q;
    bool stop = false;
    Req* solo = nullptr;  // the sampled request running alone (destroy cancels it); cleared before it finishes
    int inflight = 0;     // batch requests submitted and not yet returned (set_reuse needs none)
    std::thread th;
    Bpts(const char* path, int max_len, double lo, int n = 1) : eng(path, max_len, 0, lo, n), rs(n), slots(n) {}
    ~Bpts() {
        if (th.joinable()) {
            {
                std::lock_guard<std::mutex> g(mu);
                stop = true;
                if (solo) solo->cancel = true;
            }
            cv.notify_all();
            th.join();
            // X5 (Codex pre-merge P0): the scheduler finished every request ("engine closed"), but their callers may
            // not have returned yet - each still locks mu to leave; free the handle only after the last one has
            std::unique_lock<std::mutex> g(mu);
            cv.wait(g, [&] { return inflight == 0; });
        }
    }
};

// X5 (Codex pre-merge P1): temperature <= 0 is greedy; a sampled request needs a finite temperature and 0 < top_p <= 1
// (an infinite temperature became a uniform draw, top_p > 1 full sampling - silently, instead of an input error)
void check_sampling(float temperature, float top_p) {
    if (!std::isfinite(temperature) || (temperature > 0 && !(top_p > 0 && top_p <= 1)))
        throw std::invalid_argument("temperature must be finite, and top_p in (0, 1] when sampling");
}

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
int keep_for(int mode, const Reuse& r, int seq_len, const int32_t* ids, int n) {
    if (!mode || !r.valid) return 0;
    int lcp = 0;
    int lim = std::min({(int)r.prev.size(), seq_len, n - 1});
    if (mode == 2) lim = std::min(lim, r.gemm_rows);
    while (lcp < lim && r.prev[lcp] == ids[lcp]) ++lcp;
    if (mode == 1) return lcp / PC * PC;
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

// X5 P3 batch scheduler (the only thread that touches the engine of a batching handle). Greedy requests join free
// slots (the slot whose cached prompt they reuse most, CR1 per slot) and decode in shared rounds; K follows the number
// of active users (kpol); a sampled request runs alone through stream() once the batch has drained. Tokens go to the
// request's queue; finish() marks it done under its lock, after which the scheduler never touches it again.
void finish(Req* r, const char* e = nullptr) {
    std::lock_guard<std::mutex> g(r->mu);
    if (e) r->err = e;
    r->done = true;
    r->cv.notify_all();
}

bool give(Bpts& b, Req* r, int32_t t) {  // false: the request is over (end of sequence or its token budget)
    for (int x : b.eng.eos) if (t == x) return false;
    std::lock_guard<std::mutex> g(r->mu);
    r->toks.push_back(t);
    r->cv.notify_all();
    return ++r->emitted < r->max_new;
}

int pick_slot(Bpts& b, const std::vector<Req*>& act, const std::vector<int32_t>& ids) {
    int best = -1, best_keep = -1;
    for (int u = 0; u < b.slots; ++u) {
        if (act[u]) continue;
        b.eng.select_slot(u);
        const int k = keep_for(b.reuse, b.rs[u], b.eng.seq_len(), ids.data(), (int)ids.size());
        if (k > best_keep) { best = u; best_keep = k; }
    }
    return best;
}

void run_solo(Bpts& b, Req* r, int slot, int mode) {
    Reuse& rs = b.rs[slot];
    try {
        b.eng.select_slot(slot);
        const int n = (int)r->prompt.size();
        const int keep = keep_for(mode, rs, b.eng.seq_len(), r->prompt.data(), n);
        rs.valid = false;
        carthage::BptsStats st;
        auto fn = [](int32_t t, void* u) -> bool {
            Req* q = (Req*)u;
            std::lock_guard<std::mutex> g(q->mu);
            q->toks.push_back(t);
            q->cv.notify_all();
            ++q->emitted;
            return !q->cancel;
        };
        b.eng.stream(r->prompt, r->max_new, r->K, r->temperature, r->top_p, r->seed, fn, r, &st, keep);
        rs.prev = r->prompt;
        rs.gemm_rows = gemm_prefix(keep, n);
        rs.valid = mode != 0;
        r->stats[0] = st.drafted; r->stats[1] = st.accepted; r->stats[2] = st.passes; r->stats[3] = st.prefill_ms;
        r->stats[4] = st.draft_ms; r->stats[5] = st.verify_ms; r->stats[7] = keep;
        r->stats[8] = st.copy_passes; r->stats[9] = st.copy_accepted;
        bool closing;
        {
            std::lock_guard<std::mutex> g(b.mu);
            closing = b.stop;
            b.solo = nullptr;  // before finish(): r is gone once its caller sees done
        }
        finish(r, closing ? "engine closed" : nullptr);
    } catch (const std::exception& ex) {
        rs.valid = false;
        {
            std::lock_guard<std::mutex> g(b.mu);
            b.solo = nullptr;
        }
        finish(r, ex.what());
    }
}

void schedule(Bpts& b) {
    std::vector<Req*> act(b.slots, nullptr);
    std::vector<int> jpos(b.slots, -1), jkeep(b.slots, 0);  // P3b: next prompt row of a joining slot (-1: decoding)
    std::vector<double> jms(b.slots, 0.0);
    auto ndec = [&] { int c = 0; for (int u = 0; u < b.slots; ++u) c += act[u] && jpos[u] < 0; return c; };
    // one step of a joining slot: a piece (all of the rest when nobody decodes); false: it left (done / failed)
    auto join_step = [&](int u) {
        Req* r = act[u];
        Reuse& rs = b.rs[u];
        if (r->cancel) { rs.valid = false; finish(r); act[u] = nullptr; jpos[u] = -1; return; }
        try {
            int32_t cur = 0;
            const auto t0 = std::chrono::steady_clock::now();
            const bool all = ndec() == 0;  // nobody decodes: no one to stall, prefill the rest at once
            const int rows = all ? (int)r->prompt.size() : b.piece;
            bool done = false;
            while (!done) {
                done = b.eng.batch_join_piece(u, r->prompt, jpos[u], std::max(rows, carthage::BptsEngine::PREFILL_GEMV_ROWS + 1), &cur);
                if (!all) break;
            }
            jms[u] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!done) return;
            r->stats[3] = jms[u];
            r->stats[7] = jkeep[u];
            rs.prev = r->prompt;
            rs.gemm_rows = gemm_prefix(jkeep[u], (int)r->prompt.size());
            rs.valid = b.reuse != 0;
            jpos[u] = -1;
            if (!give(b, r, cur)) { finish(r); act[u] = nullptr; }
        } catch (const std::exception& ex) {
            rs.valid = false;
            finish(r, ex.what());
            act[u] = nullptr;
            jpos[u] = -1;
        }
    };
    auto nact = [&] { int c = 0; for (Req* r : act) c += r != nullptr; return c; };
    for (;;) {
        std::unique_lock<std::mutex> g(b.mu);
        if (nact() == 0) b.cv.wait(g, [&] { return b.stop || !b.q.empty(); });
        if (b.stop) {  // the handle is closing: nothing more is served
            for (int u = 0; u < b.slots; ++u) if (act[u]) { b.rs[u].valid = false; finish(act[u], "engine closed"); act[u] = nullptr; }
            for (Req* r : b.q) finish(r, "engine closed");
            b.q.clear();
            return;
        }
        while (!b.q.empty()) {  // admission between rounds
            Req* r = b.q.front();
            if (r->temperature > 0) {  // sampled: alone, once the batch has drained
                if (nact() > 0) break;
                b.q.pop_front();
                const int u = pick_slot(b, act, r->prompt);
                b.solo = r;
                const int mode = b.reuse;
                g.unlock();
                run_solo(b, r, u, mode);
                g.lock();
                continue;
            }
            const int u = pick_slot(b, act, r->prompt);
            if (u < 0) break;
            b.q.pop_front();
            const int mode = b.reuse;
            g.unlock();
            Reuse& rs = b.rs[u];
            if (b.piece > 0) {  // P3b: the slot is taken now; its prompt prefills in pieces between rounds
                try {
                    b.eng.select_slot(u);
                    const int keep = keep_for(mode, rs, b.eng.seq_len(), r->prompt.data(), (int)r->prompt.size());
                    rs.valid = false;
                    b.eng.batch_join_begin(u, keep);
                    act[u] = r; jpos[u] = keep; jkeep[u] = keep; jms[u] = 0.0;
                } catch (const std::exception& ex) {
                    rs.valid = false;
                    finish(r, ex.what());
                }
                g.lock();
                continue;
            }
            try {
                b.eng.select_slot(u);
                const int n = (int)r->prompt.size();
                const int keep = keep_for(mode, rs, b.eng.seq_len(), r->prompt.data(), n);
                rs.valid = false;
                const auto t0 = std::chrono::steady_clock::now();
                const int32_t cur = b.eng.batch_join(u, r->prompt, keep);
                r->stats[3] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                r->stats[7] = keep;
                rs.prev = r->prompt;
                rs.gemm_rows = gemm_prefix(keep, n);
                rs.valid = mode != 0;
                if (give(b, r, cur)) act[u] = r;
                else finish(r);
            } catch (const std::exception& ex) {
                rs.valid = false;
                finish(r, ex.what());
            }
            g.lock();
        }
        g.unlock();
        for (int u = 0; u < b.slots; ++u) if (act[u] && jpos[u] >= 0) { join_step(u); break; }  // one joining slot per round
        std::vector<std::pair<int, int>> users;
        for (int u = 0; u < b.slots; ++u) {
            Req* r = act[u];
            if (!r || jpos[u] >= 0) continue;
            if (r->cancel) { finish(r); act[u] = nullptr; continue; }  // the caller stopped reading
            users.push_back({u, r->max_new - r->emitted});
        }
        if (users.empty()) continue;
        const int K = b.kpol[std::min(users.size(), b.kpol.size()) - 1];
        std::vector<std::vector<int32_t>> res;
        std::vector<std::pair<int, int>> info;
        try {
            res = b.eng.batch_round(users, K, nullptr, &info);
        } catch (const std::exception& ex) {
            for (auto& [u, budget] : users) { b.rs[u].valid = false; finish(act[u], ex.what()); act[u] = nullptr; }
            continue;
        }
        for (size_t i = 0; i < users.size(); ++i) {
            const int u = users[i].first;
            Req* r = act[u];
            r->stats[2] += 1;
            if (!res[i].empty()) {  // drafted, accepted (all but the verifier's own token), copy passes / accepted
                const int acc = (int)res[i].size() - 1;
                r->stats[0] += info[i].first;
                r->stats[1] += acc;
                if (info[i].second) { r->stats[8] += 1; r->stats[9] += acc; }
            }
            bool alive = !res[i].empty();  // empty: the slot is full (its context is used up)
            for (int32_t t : res[i]) {
                alive = give(b, r, t);
                if (!alive) break;
            }
            if (!alive) { finish(r); act[u] = nullptr; }
        }
    }
}

void set_err(char* err, int errlen, const char* m) {
    if (err && errlen > 0) { strncpy(err, m, errlen - 1); err[errlen - 1] = 0; }
}

// N5 G213 b1 (plan rounds 12 / 13, resolution 3): the PID guard. CUDA does not survive fork(): the first creating call
// claims owner_pid; every export first compares getpid() (async-signal-safe) and, in a forked child, returns its error
// value with a static message (copied by a bounded byte loop) before any construction, allocation, logging, TLS or
// mutex. Codex code r1 #3: owner_pid is the library-load PID (a static initializer), so a fork before the first
// create (another component may have initialised CUDA) is caught too; 0 only before that initializer has run.
std::atomic<pid_t> owner_pid{0};
const struct OwnerPid { OwnerPid() { owner_pid.store(getpid(), std::memory_order_relaxed); } } owner_pid_at_load;
static_assert(std::atomic<pid_t>::is_always_lock_free && sizeof(std::atomic<pid_t>) == sizeof(pid_t), "PID guard");
const char kForked[] = "BPTS: CUDA cannot be used in a forked child";

bool forked() {
    const pid_t o = owner_pid.load(std::memory_order_relaxed);
    return o != 0 && o != getpid();
}

bool forked_err(char* err, int errlen) {  // true in a forked child (message copied)
    if (!forked()) return false;
    if (err && errlen > 0) {
        int i = 0;
        for (; i < errlen - 1 && kForked[i]; ++i) err[i] = kForked[i];
        err[i] = 0;
    }
    return true;
}

bool claim(char* err, int errlen) {  // a creating path: 0 -> getpid(); false (message copied) in a forked child
    pid_t z = 0;
    const pid_t me = getpid();
    if (owner_pid.compare_exchange_strong(z, me) || z == me) return true;
    forked_err(err, errlen);
    return false;
}

}  // namespace

extern "C" {

void* cbpts_create(const char* path, int max_len, double lo_cache_mb, char* err, int errlen) {
    if (!claim(err, errlen)) return nullptr;
    try {
        if (!path) throw std::invalid_argument("null path");
        return new Bpts(path, max_len, lo_cache_mb);
    } catch (const std::exception& e) {
        set_err(err, errlen, e.what());
        return nullptr;
    }
}

int cbpts_stream(void* e, const int32_t* prompt, int n, int max_new, int K, float temperature, float top_p,
                 unsigned long long seed, int (*cb)(int32_t, void*), void* user, double* stats, char* err, int errlen);

// X5 P3: a handle with `slots` independent sequences; with > 1 slot a scheduler thread serves cbpts_batch_stream calls
// from any number of threads (continuous batching). CARTHAGE_BATCH_K="3,1,1,0" sets the rounds' K by active users.
// stream_layers: the PCIe tier (n non-cached layers' low planes streamed into VRAM per verification), set before the
// scheduler starts (X5 BT-PCIe: batched passes are CPU-residual bound; a different numerics configuration, like the
// LO cache, exact against its own plain verification).
void* cbpts_create_slots(const char* path, int max_len, double lo_cache_mb, int slots, int stream_layers, char* err,
                         int errlen) {
    if (!claim(err, errlen)) return nullptr;
    try {
        if (!path) throw std::invalid_argument("null path");
        if (slots < 1 || slots > 16) throw std::invalid_argument("slots must be 1..16");
        Bpts* b = new Bpts(path, max_len, lo_cache_mb, slots);
        if (stream_layers > 0) {
            try {
                b->eng.set_stream_layers(stream_layers);
            } catch (...) {
                delete b;
                throw;
            }
        }
        if (const char* ev = getenv("CARTHAGE_BATCH_K")) {
            std::vector<int> k;
            for (const char* c = ev; *c;) {
                char* end = nullptr;
                const long v = strtol(c, &end, 10);
                if (end == c || v < 0 || v > 15) { delete b; throw std::invalid_argument("CARTHAGE_BATCH_K: comma-separated 0..15"); }
                k.push_back((int)v);
                c = *end == ',' ? end + 1 : end;
                if (*end && *end != ',') { delete b; throw std::invalid_argument("CARTHAGE_BATCH_K: comma-separated 0..15"); }
            }
            if (k.empty()) { delete b; throw std::invalid_argument("CARTHAGE_BATCH_K: empty"); }
            b->kpol = k;
        }
        if (const char* ev = getenv("CARTHAGE_BATCH_PIECE")) {
            char* end = nullptr;
            const long v = strtol(ev, &end, 10);
            b->piece = (end == ev || *end) ? -1 : (int)v;  // the whole string must be the number
            if (b->piece != 0 && (b->piece <= carthage::BptsEngine::PREFILL_GEMV_ROWS || b->piece > 4096)) {
                delete b;
                throw std::invalid_argument("CARTHAGE_BATCH_PIECE: 0, or 17..4096 rows");
            }
        }
        if (const char* ev = getenv("CARTHAGE_PREBUILD_GRAPHS"); ev && ev[0] == '1') {  // X5: graphs at load
            try {
                b->eng.prebuild_draft_graphs();
            } catch (...) {
                delete b;
                throw;
            }
        }
        if (slots > 1) {
            try {
                b->th = std::thread([b] { schedule(*b); });
            } catch (...) {
                delete b;
                throw;
            }
        }
        return b;
    } catch (const std::exception& e) {
        set_err(err, errlen, e.what());
        return nullptr;
    }
}

// Thread-safe on a batching handle (the request waits for a slot, then decodes in shared rounds; greedy requests are
// exact: tokens equal a solo stream; sampled ones run alone); on a 1-slot handle the same as cbpts_stream. cb runs in
// the caller's thread; returning 0 stops the request. Returns tokens handed to cb, or -1 (message in err). stats as
// cbpts_stream ([2] = rounds the request took part in, [3] its prefill ms, [7] rows reused).
int cbpts_batch_stream(void* e, const int32_t* prompt, int n, int max_new, int K, float temperature, float top_p,
                       unsigned long long seed, int (*cb)(int32_t, void*), void* user, double* stats, char* err,
                       int errlen) {
    if (forked_err(err, errlen)) return -1;
    if (e && ((Bpts*)e)->slots == 1)
        return cbpts_stream(e, prompt, n, max_new, K, temperature, top_p, seed, cb, user, stats, err, errlen);
    try {
        if (!e || n < 1 || !prompt || max_new < 0 || (max_new > 0 && !cb)) throw std::invalid_argument("bad arguments");
        if (K < 0 || K > 15) throw std::invalid_argument("K must be 0..15 (verify rows <= 16)");
        check_sampling(temperature, top_p);
        if (max_new == 0) return 0;
        Bpts& b = *(Bpts*)e;
        Req r;
        r.prompt.assign(prompt, prompt + n);
        r.max_new = max_new; r.K = K; r.temperature = temperature; r.top_p = top_p; r.seed = seed;
        {
            std::lock_guard<std::mutex> g(b.mu);
            if (b.stop) throw std::runtime_error("engine closed");
            b.q.push_back(&r);
            ++b.inflight;
            b.cv.notify_all();  // under the lock: the handle cannot be destroyed in between
        }
        int delivered = 0;
        bool stopped = false;
        for (;;) {
            std::deque<int32_t> got;
            bool done;
            {
                std::unique_lock<std::mutex> g(r.mu);
                r.cv.wait(g, [&] { return !r.toks.empty() || r.done; });
                got.swap(r.toks);
                done = r.done;
            }
            for (int32_t t : got) {
                if (stopped) break;
                ++delivered;
                if (!cb(t, user)) { stopped = true; r.cancel = true; }
            }
            if (done) break;
        }
        {
            std::lock_guard<std::mutex> g(b.mu);
            --b.inflight;
            b.cv.notify_all();  // a destroy waiting for the last request to leave (b is not touched after the unlock)
        }
        if (!r.err.empty()) throw std::runtime_error(r.err);
        if (stats) std::copy(r.stats, r.stats + 10, stats);
        return delivered;
    } catch (const std::exception& ex) {
        set_err(err, errlen, ex.what());
        return -1;
    }
}

// PCIe tier: stream the low planes of n non-cached layers during verification; returns the n actually used
int cbpts_set_stream_layers(void* e, int n) {
    if (forked()) return -1;
    try {
        if (!e) return -1;
        Bpts& b = *(Bpts*)e;
        if (b.slots > 1) return n == b.eng.stream_layers() ? n : -1;  // the scheduler owns a batching handle's engine
        for (Reuse& r : b.rs) r.valid = false;  // the verify path changes: nothing cached before is reusable
        return b.eng.set_stream_layers(n);
    } catch (const std::exception&) {
        return -1;
    }
}

void cbpts_destroy(void* e) {
    if (forked()) return;  // the child cannot touch the parent's CUDA objects: a no-op
    // Codex code r3 #1 (partial; the contract is FIXES G226: destroy only after every call returned): a destroy while a
    // verification is in flight on the handle leaks it instead of freeing members that call still uses
    // (single-slot handles only: a multi-slot engine's own scheduler thread may be mid-round, and ~Bpts joins it first)
    if (e && !((Bpts*)e)->th.joinable() && ((Bpts*)e)->eng.busy()) {
        fprintf(stderr, "BPTS: cbpts_destroy during a call on the same handle: the engine is leaked (FIXES G226)\n");
        return;
    }
    delete (Bpts*)e;
}

// X5: prompt reuse 0 off (default: every request resets, the certified path) / 1 whole chunks / 2 class-preserving (CR1). Any change invalidates.
int cbpts_set_reuse(void* e, int on) {
    if (forked()) return -1;
    if (!e || on < 0 || on > 2) return -1;
    Bpts& b = *(Bpts*)e;
    std::lock_guard<std::mutex> g(b.mu);
    if (b.inflight > 0) return -1;  // a batching handle: only while no request is in flight
    b.reuse = on;
    for (Reuse& r : b.rs) r.valid = false;
    return 0;
}

// X5: keep lazily built draft graphs only while the device stays at or under mib (the server's VRAM cap; 0 = no limit):
// a graph that would go past it is dropped and the chain launches the same kernels itself. Only while nothing is in
// flight.
int cbpts_set_graph_limit(void* e, double mib) {
    if (forked()) return -1;
    if (!e || !(mib >= 0)) return -1;
    Bpts& b = *(Bpts*)e;
    std::lock_guard<std::mutex> g(b.mu);
    if (b.inflight > 0) return -1;
    b.eng.set_graph_limit(mib);
    return 0;
}

// returns the number of tokens emitted (>= 0) or -1 on error (message in err). stats must hold >= 10 doubles: [0..6] =
// drafted, accepted, passes, prefill_ms, draft_ms, verify_ms, chain_hits (passes whose drafts were made during the
// previous pass), [7] prompt rows reused (X5), [8] copy passes, [9] copy-drafted tokens accepted (X5 Track L 3).
int cbpts_stream(void* e, const int32_t* prompt, int n, int max_new, int K, float temperature, float top_p,
                 unsigned long long seed, int (*cb)(int32_t, void*), void* user, double* stats, char* err, int errlen) {
    if (forked_err(err, errlen)) return -1;
    Bpts* bp = (Bpts*)e;
    try {
        if (!e || (n > 0 && !prompt) || n < 0 || max_new < 0 || (max_new > 0 && !cb))
            throw std::invalid_argument("bad arguments");
        if (K < 0 || K > 15) throw std::invalid_argument("K must be 0..15 (verify rows <= 16)");  // round-2 C9
        check_sampling(temperature, top_p);
        Bpts& b = *bp;
        carthage::BptsStats st;
        struct Ctx { int (*cb)(int32_t, void*); void* user; } ctx{cb, user};
        auto fn = [](int32_t t, void* u) -> bool { Ctx* c = (Ctx*)u; return c->cb(t, c->user) != 0; };
        if (b.slots > 1) throw std::invalid_argument("a batching handle serves through cbpts_batch_stream");
        Reuse& rs = b.rs[0];
        const int keep = n > 0 ? keep_for(b.reuse, rs, b.eng.seq_len(), prompt, n) : 0;
        rs.valid = false;  // until this request's prefill is done
        b.eng.prefill_logits_out = &b.last_prefill;
        const int r = b.eng.stream(std::vector<int32_t>(prompt, prompt + n), max_new, K, temperature, top_p, seed, fn,
                                   &ctx, &st, keep);
        b.eng.prefill_logits_out = nullptr;
        if (n > 0) {  // rows [0, n) now hold this prompt's prefill (decode rows sit above n, never reused)
            rs.prev.assign(prompt, prompt + n);
            rs.gemm_rows = gemm_prefix(keep, n);
            rs.valid = b.reuse != 0;
        }
        if (stats) {
            stats[0] = st.drafted; stats[1] = st.accepted; stats[2] = st.passes;
            stats[3] = st.prefill_ms; stats[4] = st.draft_ms; stats[5] = st.verify_ms; stats[6] = st.chain_hits;
            stats[7] = keep;
            stats[8] = st.copy_passes; stats[9] = st.copy_accepted;  // X5 Track L 3
        }
        return r;
    } catch (const std::exception& ex) {
        if (bp) { bp->eng.prefill_logits_out = nullptr; bp->rs[0].valid = false; }
        set_err(err, errlen, ex.what());
        return -1;
    }
}

// X5 H03 on 7B: idle-time re-prefill. Makes ids (typically the last prompt + its answer) the cached prefix with its
// KV exactly a fresh prefill's: rows from the aligned reuse boundary on are prefilled again (the answer's decode-written
// rows included: their verify-path KV is not a prefill's, the AG1-PC "full" mode that failed). Needs reuse on.
// Returns rows reused (>= 0) or -1 (message in err; the cached prefix is then invalid).
int cbpts_warm(void* e, const int32_t* ids, int n, char* err, int errlen) {
    if (forked_err(err, errlen)) return -1;
    Bpts* bp = (Bpts*)e;
    try {
        if (!e || !ids || n < 1) throw std::invalid_argument("bad arguments");
        Bpts& b = *bp;
        if (!b.reuse) throw std::invalid_argument("warm needs prompt reuse on (cbpts_set_reuse)");
        if (b.slots > 1) throw std::invalid_argument("warm is not served by a batching handle");
        Reuse& rs = b.rs[0];
        const int keep = keep_for(b.reuse, rs, b.eng.seq_len(), ids, n);
        rs.valid = false;
        if (keep == 0) b.eng.reset(); else b.eng.rollback(keep);
        b.eng.prefill(std::vector<int32_t>(ids + keep, ids + n));  // returns its logits: the GPU work is complete
        rs.prev.assign(ids, ids + n);
        rs.gemm_rows = gemm_prefix(keep, n);
        rs.valid = true;
        return keep;
    } catch (const std::exception& ex) {
        if (bp) bp->rs[0].valid = false;
        cudaDeviceSynchronize();  // a failed warm leaves no queued work behind it
        set_err(err, errlen, ex.what());
        return -1;
    }
}

// TEST ONLY: copies the last stream's prefill logits (vocab floats) to out; returns vocab or -1.
int cbpts_last_prefill_logits(void* e, float* out, int cap) {
    if (forked()) return -1;
    if (!e || !out) return -1;
    const std::vector<float>& v = ((Bpts*)e)->last_prefill;
    if (v.empty() || (int)v.size() > cap) return -1;
    std::copy(v.begin(), v.end(), out);
    return (int)v.size();
}

int cbpts_vocab(void* e) { return !forked() && e ? ((Bpts*)e)->eng.vocab() : -1; }

int cbpts_eos(void* e, int32_t* out, int cap) {
    if (forked()) return -1;
    if (!e || (cap > 0 && !out)) return -1;
    auto& v = ((Bpts*)e)->eng.eos;
    int n = 0;
    for (int x : v) if (n < cap) out[n++] = x;
    return n;
}

// N5 G213 b1: the process's stage-ahead probe state ("unknown" / "on" / "off: <reason>" / "fatal: <reason>"), a static
// string read lock-free; in a forked child the PID guard's message
const char* cbpts_stage_ahead_state() { return forked() ? kForked : carthage::stage_ahead_state(); }

#ifdef CARTHAGE_BPTS_TEST_HOOKS  // TEST ONLY: build/libcarthage_bpts_test.so (tests/test_bpts_stage_ahead.py)
// the fork test: a parent thread holds the probe mutex across fork() (hold 1, then 0 from the same thread)
void cbpts_test_hold_probe_mutex(int hold) {
    if (forked()) return;  // Codex code r1 #4: the PID guard on every export, the test hooks included
    carthage::stage_ahead_test_hold_mutex(hold != 0);
}

// the probe of the current device context without an engine (the same mutex / latch / cache path as an init): 0 = on,
// -1 = off / an error (the state or the message in out). Scratch is kept after any exception (a gate may spin).
int cbpts_test_probe(char* out, int cap) {
    if (!claim(out, cap)) return -1;
    try {
        carthage::stage_ahead_check_latch();
        if (cudaSetDevice(0) != cudaSuccess) throw std::runtime_error("cudaSetDevice failed");
        float *yhi = nullptr, *copy = nullptr;
        __half* o = nullptr;
        if (cudaMalloc(&yhi, 4096) != cudaSuccess || cudaMalloc(&copy, 4096) != cudaSuccess || cudaMalloc(&o, 2048) != cudaSuccess)
            throw std::runtime_error("cudaMalloc failed");
        const char* why = carthage::stage_ahead_probe(yhi, copy, o);
        cudaFree(yhi); cudaFree(copy); cudaFree(o);
        set_err(out, cap, carthage::stage_ahead_state());
        return why ? -1 : 0;
    } catch (const std::exception& ex) {
        set_err(out, cap, ex.what());
        return -1;
    }
}

int cbpts_test_device_reset() {
    if (forked()) return -1;  // Codex code r2 #2
    return cudaDeviceReset() == cudaSuccess ? 0 : -1;
}
#endif
}
