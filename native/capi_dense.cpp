// C ABI of the fast dense engine for the server (ctypes; results/step5/PREREG_EC1.md): no PyTorch in the serving hot
// path. Greedy decoding issues exactly the certified `carthage-native session` G sequence (argmax_host(prefill), then
// decode_greedy) so its tokens are those of the certified engine; sampling runs on the CPU (native/sampling.h).
// EC1 v1 (results/step5/PREREG_EC1V1.md): opt-in cross-request PROMPT reuse (cdense_set_reuse); off = exactly v0.
// N35 stage 6 P3: a family with recurrent state reuses its prefix through grid snapshots (native/snapshot_store.h).
#include "engine.h"
#include <cuda_runtime.h>
#include "sampling.h"
#include "digest.h"
#include "sha256.h"
#include "snapshot_store.h"
#include "trace.h"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

extern char** environ;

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

// N35 P10, stage 6 P3: a slot with recurrent state (Gated DeltaNet) goes back to a partial length only by restoring a
// snapshot (Engine::rollback with a state). Prefix reuse does that at grid positions (prepare_recurrent); the warm
// and the three speculations, which roll back rows a decode or a verify pass wrote, are refused for such a family by
// name (stage 6 D8: a pre-verify copy per pass, not built), so no path reaches a partial rollback without a state
void refuse_recurrent(const carthage::Engine& eng, const char* what) {
    if (eng.recurrent())
        throw std::invalid_argument(std::string(what) + " is off for a family with recurrent state (Gated DeltaNet): "
                                    "it rolls back rows a decode or verify pass wrote, which needs a state copy per "
                                    "pass (stage 6 D8); prefix reuse restores grid snapshots instead");
}

// TEST ONLY mutants of the recurrent reuse rule (CARTHAGE_TEST_FAULT, comma-separated, read once per process; the
// engine's own parser is file-local to native/engine_forward.cu). Each is named where it acts.
bool capi_fault(const char* name) {
    const char* e = std::getenv("CARTHAGE_TEST_FAULT");
    const std::string all = std::string(",") + (e ? e : "") + ",";
    return all.find(std::string(",") + name + ",") != std::string::npos;
}

// TEST ONLY (Codex r6 #1): a streaming callback that throws a value that is not a std::exception
const bool cb_throws_int = capi_fault("capi_cb_throw_int");

// whole pinned buffers for the snapshot store (Engine::state_load refuses pageable bytes; G612 b)
void* pinned_alloc(size_t n) {
    void* p = nullptr;
    if (cudaMallocHost(&p, n) == cudaSuccess) return p;
    (void)cudaGetLastError();  // a failed allocation is a refused admission, not a sticky error
    return nullptr;
}
void pinned_free(void* p) { cudaFreeHost(p); }

// sha256 of a file's bytes, or of its first `limit` bytes (hex; "" if unreadable)
std::string file_sha256(const std::string& path, size_t limit = (size_t)-1) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    carthage::Sha256 h;
    std::vector<char> buf(1 << 20);
    for (size_t left = limit; left && f;) {
        f.read(buf.data(), (std::streamsize)std::min(buf.size(), left));
        const size_t got = (size_t)f.gcount();
        if (!got) break;
        h.update(buf.data(), got);
        left -= got;
    }
    return h.hex();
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
    // N35 stage 6 P3, a recurrent family's prefix reuse: the snapshot store (while reuse is on), its key, this
    // request's grid snapshots until its commit (staged, with the slot identity they must carry and the rows they may
    // cover), a cap below the derived one (cdense_set_snapshot_cap, -1: none), the frozen prefix's rows (-1: none),
    // the counters (cdense_reuse_stats) and a pinned scratch block (two TEST ONLY mutants)
    std::string path;
    std::unique_ptr<carthage::SnapshotStore> store;
    carthage::SnapshotKey key;
    std::vector<carthage::Engine::GridSnap> staged;
    uint64_t staged_gen = 0, staged_epoch = 0;
    int staged_k = 0;
    long long cap_override = -1;
    int pin_rows = -1;
    long long r_restores = 0, r_miss = 0, r_rows = 0, r_last_k = 0, r_last_rows = 0, r_last_chunk = 0, r_published = 0;
    double r_restore_ms = 0;
    // Codex r2 #1 / #4: the blocks this request charged to the ledger for the engine's harvested snapshots (released
    // as they are published or dropped), the most bytes the reuse path held (the store's buffers and the staged
    // vectors, counted apart from the ledger), and the counters of stores replaced by cdense_set_reuse
    size_t staged_blocks = 0, held_peak = 0, ledger_peak = 0;
    long long r_discarded = 0;  // grid snapshots harvested by a prefill that publishes nothing (Codex r4 #2: none)
    carthage::SnapshotStore::Stats r_base;
    void* scratch = nullptr;
    Dense(const char* p, int max_len) : eng(p, 1, max_len, FRESH_CHUNK, 0, expert_gpu_mb()), path(p) {}
    ~Dense() { if (scratch) cudaFreeHost(scratch); }
    Dense(const Dense&) = delete;
    Dense& operator=(const Dense&) = delete;
};

// N35 stage 6 P3: the key every snapshot of this engine carries (native/snapshot_store.h SnapshotKey, its version
// and fields). The model's content digest does not exist yet (G600 a: the converter will record it); its stand-in,
// valid only for an in-memory store that dies with the process that loaded the file, is the sha256 of the file's
// first MiB (its header, then the blob's start) and its size. The disk prefix (P6) stays refused on it.
carthage::SnapshotKey snapshot_key(const Dense& d) {
    carthage::SnapshotKey k;
    std::ifstream f(d.path, std::ios::binary | std::ios::ate);
    const long long size = f ? (long long)f.tellg() : -1;
    k.model = "first-mib-sha256:" + file_sha256(d.path, (size_t)1 << 20) + ":size=" + std::to_string(size);
    static const std::string binary = [] {  // the file holding this code (the library, or the server executable)
        Dl_info info{};
        return dladdr((void*)&file_sha256, &info) && info.dli_fname ? file_sha256(info.dli_fname) : std::string();
    }();
    if (binary.empty()) throw std::runtime_error("snapshot key: the engine binary's sha256 is not readable");
    k.binary = binary;
    k.grid = d.eng.grid_rows();
    k.group = d.eng.prefill_group();
    k.batch_min = d.eng.batch_min_rows();
    k.row_class = GEMV_ROWS;
    size_t layers = 0, s = 0, w = 0;
    for (const auto& b : d.eng.layer_bytes())
        if (b.state) { ++layers; s = b.state; w = b.window; }
    k.layout = "deltanet=" + std::to_string(layers) + ",S=" + std::to_string(s) + ",W=" + std::to_string(w) +
               ",fp32,block=" + std::to_string(d.eng.state_bytes());
    k.kv_format = d.eng.kv_cache_format();
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
        k.device = "sm" + std::to_string(prop.major * 10 + prop.minor) + "," + prop.name;
    std::vector<std::string> knobs;  // every CARTHAGE_* variable: a superset of the numerics knobs (only misses more)
    for (char** e = environ; e && *e; ++e)
        if (!std::strncmp(*e, "CARTHAGE_", 9)) knobs.emplace_back(*e);
    std::sort(knobs.begin(), knobs.end());
    for (const std::string& v : knobs) k.knobs += (k.knobs.empty() ? "" : ",") + v;
    return k;
}

// Codex r7 #2: the most an entry's (and a staged snapshot's) metadata can take: max_len prefix ids and the serialised
// key, with room for the string's growth. KAT at 24,576 [calc]: 98,304 B of ids + the key (about 1 KiB) per entry,
// 0.15% of its 65,863,680-byte state.
size_t meta_bytes(const Dense& d) {
    const size_t key = d.key.serialise().size();
    return (size_t)d.eng.max_len() * sizeof(int32_t) + 2 * key + 64;
}

// D2's budget: MemAvailable now (after the host experts are pinned at create), less a reserve of a quarter of it (a
// stated bound until O2 measures the process's growth per request), in whole entries of state_bytes(), at most the
// grid points of max_len plus the frozen prefix; then the caller's lower cap, if any
size_t snapshot_cap_bytes(const Dense& d) {
    size_t avail = 0;
    std::ifstream f("/proc/meminfo");
    for (std::string name; f >> name;) {
        unsigned long long kb = 0;
        f >> kb;
        if (name == "MemAvailable:") { avail = (size_t)kb * 1024; break; }
        f.ignore(1 << 10, '\n');
    }
    const size_t E = d.eng.state_bytes() + meta_bytes(d);  // the charge per entry (Codex r7 #2)
    size_t cap = E * carthage::snapshot_cap_entries(avail, avail / 4, E, d.eng.max_len(), d.eng.grid_rows(), 1);
    if (d.cap_override >= 0) cap = std::min(cap, (size_t)d.cap_override);
    return cap;
}

// a pinned block of state_bytes() for the TEST ONLY mutants reuse_keep_state / reuse_nan_state
void* scratch_block(Dense& d) {
    if (!d.scratch && cudaMallocHost(&d.scratch, d.eng.state_bytes()) != cudaSuccess) {
        d.scratch = nullptr;
        throw std::runtime_error("reuse: no pinned scratch block");
    }
    return d.scratch;
}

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

// N35 stage 6 P3 (plan D4, review round 4 item 1): the restore point of prompt p (n ids) on a recurrent slot, a
// function of p's tokens and the store alone: the deepest grid position mR <= n - 1 (at least one row is prefilled:
// its logits are the request's) whose snapshot's prefix ids equal p's, id for id; *hit its entry. 0: no snapshot (a
// cold prefill from row 0). The store holds only states of the slot's own rows (drop_above below), so the K / V rows
// [0, mR) are the ones a cold prefill of p writes. TEST ONLY mutants: reuse_first_found, the shallowest match
// (G431 a); reuse_by_length, an entry chosen by its position alone, its ids not compared (round 4 item 1).
int snap_k(Dense& d, const int32_t* p, int n, const carthage::SnapshotStore::Entry** hit) {
    static const bool first = capi_fault("reuse_first_found"), by_length = capi_fault("reuse_by_length");
    *hit = nullptr;
    if (!d.align || !d.valid || !d.store || prefill_chunk() != FRESH_CHUNK) return 0;
    const int R = d.eng.grid_rows(), top = (n - 1) / R;
    for (int i = 0; i < top; ++i) {
        const int pos = (first ? i + 1 : top - i) * R;
        const carthage::SnapshotStore::Entry* e = nullptr;
        if (by_length) {
            for (const auto& x : d.store->entries()) if (x.pos == pos) e = &x;
        } else {
            e = d.store->find(d.key, p, pos);
        }
        if (e) { *hit = e; return pos; }
    }
    return 0;
}

// N35 stage 6 P3 (Codex r2 #1): the bytes the reuse path holds now, counted apart from the ledger: the store's
// buffers (entries and spares) and the staged snapshot vectors; its maximum is held_peak
void note_held(Dense& d, size_t extra = 0) {
    if (!d.store) return;
    // every live byte (Codex r7 #2): the pinned buffers, the entries' ids and keys, the staged sources' states and ids
    size_t b = (d.store->entries().size() + d.store->spare_count()) * d.store->entry_bytes() + d.store->meta_live_bytes() +
               extra;
    for (const auto& s : d.staged) b += s.state.capacity() + s.ids.capacity() * sizeof(int32_t);
    d.held_peak = std::max(d.held_peak, b);
}

// the store's allocation observer (Codex r6 #2): the bytes held, sampled at the moment a new buffer exists
void observe_alloc(void* ctx, size_t entry) {  // the new buffer is not an entry yet: counted with its metadata
    Dense& d = *(Dense*)ctx;
    if (d.store) note_held(d, entry);
}

// Codex r7 #1: the engine's harvested and still-pending grid snapshots dropped (the pending copies waited for), so
// no block outlives the charge released by unstage
void drain(Dense& d) {
    if (d.eng.grid_snapshots_pending()) d.eng.wait_grid_snapshots();
    (void)d.eng.take_grid_snapshots();
}

// the staged snapshots dropped and their charge released (a stop, a failure, a replaced store)
void unstage(Dense& d) {
    d.staged.clear();
    if (d.store) d.store->release_staged(d.staged_blocks);
    d.staged_blocks = 0;
}

// N35 stage 6 P3: prepare() for a recurrent slot. The slot is rewritten from row k, so every snapshot past k is
// dropped first (G607 d: compaction, truncation, another conversation). k > 0: restore = state_load of the entry and
// the K / V length set back to k (Engine::rollback with the state), then rows [k, n) prefilled in pieces cut at
// absolute multiples of R, the cold prefill's partition (G431 b). k = 0: a counted miss (reuse_miss, when reuse is
// on) and a fresh batched prefill from row 0 (G431 d), never row by row. The grid snapshots the prefill crosses are
// held in d.staged until the request commits (publish). TEST ONLY mutants: reuse_from_zero, a restore found and then
// a prefill from row 0 (G431 b); reuse_keep_state, the length set back with the state left as it is (the bug
// llama.cpp shipped); reuse_nan_state, a restore of NaN bytes (G431 f); reuse_miss_chunk1, a miss prefilled row by
// row (G431 d); reuse_keep_stale, nothing dropped (G607 d); reuse_publish_stopped, a stopped prefill's snapshots
// taken for publication (G431 e).
std::vector<float> prepare_recurrent(Dense& d, const int32_t* p, int n, int* k_out, bool greedy, int32_t* tok) {
    static const bool from_zero = capi_fault("reuse_from_zero"), keep_state = capi_fault("reuse_keep_state"),
                      nan_state = capi_fault("reuse_nan_state"), chunk1 = capi_fault("reuse_miss_chunk1"),
                      keep_stale = capi_fault("reuse_keep_stale"), publish_stopped = capi_fault("reuse_publish_stopped");
    const carthage::SnapshotStore::Entry* hit = nullptr;
    int k = snap_k(d, p, n, &hit);
    d.prefill_reused = -1;
    d.valid = false;  // until this request finishes successfully
    unstage(d);
    if (d.store && !keep_stale) d.store->drop_above(k);
    if (d.store && !hit) ++d.r_miss;
    if (hit && from_zero) { hit = nullptr; k = 0; }
    int chunk = FRESH_CHUNK;
    if (!hit) {
        d.eng.reset(0);
        chunk = chunk1 ? 1 : prefill_chunk();
    } else {
        const double t0 = now_ms();
        const void* src = hit->bytes;
        if (keep_state) { d.eng.state_save(0, scratch_block(d)); src = d.scratch; }
        if (nan_state) { std::memset(scratch_block(d), 0xff, d.eng.state_bytes()); src = d.scratch; }
        d.eng.rollback(0, k, src);  // state_load (one sync), then the length
        if (d.eng.seq_len(0) != k) throw std::runtime_error("reuse: the restore did not leave k positions");
        ++d.r_restores;
        d.r_restore_ms += now_ms() - t0;
    }
    *k_out = k;
    if (carthage::trace::log_on())
        carthage::trace::log_line("{\"engine\":\"dense\",\"event\":\"prepare\",\"prompt\":" + std::to_string(n) +
                                  ",\"reused\":" + std::to_string(k) + ",\"grid\":" + std::to_string(d.eng.grid_rows()) +
                                  ",\"restored\":" + (hit ? "true" : "false") + "}");
    d.staged_gen = d.eng.slot_generation(0);
    d.staged_epoch = d.eng.kv_epoch(0);
    d.staged_k = k;
    // Codex r2 #1: the grid cells this prefill will snapshot are host bytes the engine holds until publish: charged to
    // the ledger first (spares freed, then old entries evicted); when they cannot fit (pinned entries in the way) this
    // request takes no snapshot, its cells counted as refused. TEST ONLY reuse_stage_uncharged: not charged.
    static const bool uncharged = capi_fault("reuse_stage_uncharged");
    const int R = d.eng.grid_rows();
    const size_t cells = d.store && chunk == R ? (size_t)(n / R - k / R) : 0;
    const bool snaps = cells == 0 || uncharged || d.store->reserve_staged(cells);
    d.staged_blocks = snaps && !uncharged ? cells : 0;
    if (!snaps) d.eng.set_grid_snapshots(false);
    struct Back {  // the grid snapshots back on after this request's prefill, whatever its outcome
        Dense& d;
        bool on;
        ~Back() { if (on) d.eng.set_grid_snapshots(true); }
    } back{d, !snaps};
    std::vector<float> lg;
    const std::vector<int32_t> ids(p + k, p + n);
    if (!greedy) lg = d.eng.prefill(0, ids, chunk, hit != nullptr);
    else *tok = d.eng.prefill_greedy(0, ids, chunk, hit != nullptr);
    d.prefill_reused = k;
    const int done = d.eng.prefill_stopped() ? d.eng.seq_len(0) - k : n - k;  // Codex r7 #3: rows committed
    d.r_last_k = k; d.r_last_rows = done; d.r_last_chunk = chunk; d.r_rows += done;
    static bool skip_take = capi_fault("capi_skip_take_once");  // TEST ONLY: the first request's harvest left in the
    const bool skip = skip_take;                                  // engine
    skip_take = false;
    if (d.store && (!d.eng.prefill_stopped() || publish_stopped) && !skip) d.staged = d.eng.take_grid_snapshots();
    note_held(d);
    return lg;
}

// N35 stage 6 P3: the request ended well: its grid snapshots become visible (round 1 item 6), each checked against
// the slot identity of this request's prefill (round 1 item 1: slot, generation, K / V epoch, a position in (k, n],
// the prompt's own ids and the block's size); a record of any other call (a stopped one's, kept by the engine's
// TEST ONLY snap_keep) is never published. Copies not yet taken from staging are waited for here (counted by the
// engine), after the answer.
void publish(Dense& d, const int32_t* p, int n) {
    if (!d.store) return;
    if (d.eng.grid_snapshots_pending()) {
        d.eng.wait_grid_snapshots();
        for (auto& s : d.eng.take_grid_snapshots()) d.staged.push_back(std::move(s));
    }
    const size_t E = d.eng.state_bytes();
    note_held(d);
    for (auto& s : d.staged) {
        const bool mine = s.slot == 0 && s.gen == d.staged_gen && s.kv_epoch == d.staged_epoch && s.pos > d.staged_k &&
                          s.pos <= n && s.ids.size() == (size_t)s.pos && s.state.size() == E &&
                          !std::memcmp(s.ids.data(), p, (size_t)s.pos * sizeof(int32_t));
        // Codex r2 #1: a charged block pays for its own buffer, and its vector is freed right after the copy
        const bool charged = mine && d.staged_blocks;
        if (charged) {
            --d.staged_blocks;
            if (d.store->put_staged(d.key, p, s.pos, s.state.data())) ++d.r_published;
        } else if (mine && d.store->put(d.key, p, s.pos, s.state.data())) {
            ++d.r_published;
        }
        std::vector<char>().swap(s.state);
        if (charged) d.store->staged_freed();  // the source gone: its charge is the next copy's headroom
        note_held(d);
    }
    unstage(d);
}

// a request that threw: nothing it staged is published, and a recurrent slot's store is emptied (review round 2
// item 4: after a failure the next request resets and prefills fresh). TEST ONLY mutant reuse_keep_on_fail: the
// store and the record kept.
// Called from the C ABI's catch blocks: noexcept (Codex r4 #3); the store's clear allocates nothing, and anything
// else that throws here leaves the store dropped whole rather than escaping the C ABI.
void fail_request(Dense* dp) noexcept {
    if (!dp) return;
    try {
        static const bool keep = capi_fault("reuse_keep_on_fail");
        drain(*dp);
        unstage(*dp);
        if (keep && dp->store) { dp->valid = dp->align != 0; return; }
        dp->valid = false;
        if (dp->store) dp->store->clear();
    } catch (...) {
        dp->valid = false;
        dp->staged_blocks = 0;
        dp->store.reset();
        dp->align = 0;
        dp->eng.set_grid_snapshots(false);
    }
}

// Prefill of prompt p into slot 0; reuses [0, k) when allowed. *k_out = rows reused. Greedy requests get the next
// token from the device argmax (*tok; 4-byte copy) and an empty vector; sampled requests get the last row's logits.
// Only the final piece projects the vocabulary: earlier pieces' logits were always discarded. A recurrent family
// takes prepare_recurrent (grid snapshots), every other family the EC1 v1 rule below.
std::vector<float> prepare(Dense& d, const int32_t* p, int n, int* k_out, bool greedy, int32_t* tok) {
    carthage::trace::Range r("capi.prepare");
    if (d.eng.recurrent()) return prepare_recurrent(d, p, n, k_out, greedy, tok);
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
// it did (whole groups of 512-row pieces cut at absolute multiples, after the reused [0, k)) are kept as the record.
// N35 stage 6 P3 (round 1 item 6): on a recurrent slot a stopped prefill publishes no snapshot; the store keeps the
// entries at or below its restore point (TEST ONLY reuse_publish_stopped: it publishes what it took)
bool stopped_prefill(Dense& d, const int32_t* p, int n, int k, double ms, double* stats) {
    static const bool publish_stopped = capi_fault("reuse_publish_stopped");
    if (!d.eng.prefill_stopped()) return false;
    if (publish_stopped) publish(d, p, n);
    drain(d);
    unstage(d);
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
int cdense_abi_version() { return 16; }  // 3: DD1P draft speculation (cdense_set_draft); 4: DC1 (cdense_set_draft_merge); 5: DPR (cdense_set_draft_reuse, stats[6]); 6: S6 lookup (cdense_set_lookup, cdense_lookup_counts); 7: R1 tokenizer + chat templates (ctok_*, native/capi_tokenizer.cpp); 8: P2 cdense_stream_ex (sampling options, logprobs); 9: X5 cdense_set_prediction; 10: X5 H03 cdense_warm; 11: G162 cdense_verify_stats; 12: N5 E68 cdense_spec_detail; 13: N5 E52 cdense_xdet_begin / cdense_xdet_read; 14: cdense_prefill_reused + ctok_chat_source (/v1/messages); 15: N5 G374 cdense_lookup_hist; 16: N35 stage 6 P3 recurrent prefix reuse on grid snapshots (cdense_set_reuse on a recurrent family, cdense_reuse_grid, cdense_reuse_stats, cdense_snapshot_list, cdense_state_digest, cdense_set_snapshot_cap, cdense_snapshot_pin)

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

// N35 stage 6 P3: on a family with recurrent state any nonzero align turns on reuse on the snapshot grid R (the
// engine's largest pass, 512: cdense_reuse_grid), whatever the value: the grid snapshots, the store (its key and its
// derived cap) and the rule of prepare_recurrent; 0 turns them off and frees the store. -1 also when the store
// cannot be set up (its key unreadable).
int cdense_set_reuse(void* e, int align, int unsafe_tail) {
    if (!e || (align != 0 && align != 64 && align != 512)) return -1;
    Dense& d = *(Dense*)e;
    try {
        if (d.eng.recurrent()) {
            unstage(d);
            if (d.store) {  // Codex r2 #4: the cumulative counters outlive the store they were counted in
                const auto& st = d.store->stats();
                d.r_base.published += st.published; d.r_base.evicted += st.evicted; d.r_base.refused += st.refused;
                d.r_base.invalidated += st.invalidated; d.r_base.alloc_failed += st.alloc_failed;
                d.ledger_peak = std::max(d.ledger_peak, d.store->peak_bytes());  // Codex r3 #3
            }
            d.store.reset();
            d.eng.set_grid_snapshots(align != 0);
            if (align) {
                d.key = snapshot_key(d);
                carthage::SnapshotStore::Faults f;
                f.evict_keep_index = capi_fault("evict_keep_index");
                f.meta_bad_alloc = capi_fault("store_meta_bad_alloc");
                f.spare_growth_throws = capi_fault("store_spare_growth_throws");
                d.store = std::make_unique<carthage::SnapshotStore>(
                    d.eng.state_bytes(), snapshot_cap_bytes(d),
                    carthage::SnapshotStore::Alloc{pinned_alloc, pinned_free, observe_alloc, &d}, f, meta_bytes(d));
                if (d.pin_rows >= 0) d.store->set_pin(d.pin_rows / d.eng.grid_rows() * d.eng.grid_rows());
            }
        }
    } catch (...) {  // Codex r5 #2: nothing crosses the C ABI
        d.store.reset();
        d.eng.set_grid_snapshots(false);
        d.align = 0;
        d.valid = false;
        return -1;
    }
    d.align = align;
    d.unsafe_tail = unsafe_tail != 0;
    d.valid = false;
    return 0;
}

// N35 stage 6 P3: 1 if the model has recurrent state (Gated DeltaNet: reuse on the snapshot grid, no warm, no
// speculation), 0 if not, -1 on a null handle
int cdense_recurrent(void* e) { return e ? (((const Dense*)e)->eng.recurrent() ? 1 : 0) : -1; }

// N35 stage 6 P3: the rows of the reuse grid: R on a recurrent family with reuse on (restores at multiples of R
// only), the alignment on any other family, 0 with reuse off or a null handle
int cdense_reuse_grid(void* e) {
    if (!e) return 0;
    const Dense& d = *(const Dense*)e;
    return !d.align ? 0 : d.eng.recurrent() ? d.eng.grid_rows() : d.align;
}

// N35 stage 6 P3: the recurrent reuse counters since creation, min(n, 16) of them; returns 16 (a later ABI may append):
// [0] restores, [1] reuse_miss (requests with reuse on that found no snapshot), [2] prompt rows prefilled, [3] the last
// request's restore point, [4] its rows prefilled, [5] its prefill chunk, [6] snapshots published, [7] store entries,
// [8] the byte ledger (entries, spares and staged blocks), [9] its cap, [10] evictions, [11] refused admissions, [12]
// invalidated entries, [13] the bytes of one entry (Engine::state_bytes), [14] the grid R, [15] the restores' time in
// microseconds, [16] the ledger's peak (across stores), [17] the most bytes the reuse path held, counted apart from the ledger (store
// buffers and staged vectors), [18] grid snapshots harvested by a prefill that publishes nothing (cdense_prefill_logits)
// and dropped, [19] the bytes the ledger charges per entry (its state plus the most its ids and key can take). [10] to
// [12] are cumulative across stores (cdense_set_reuse replaces the store). Returns 20 (a later ABI may append), -1 on a
// bad argument.
int cdense_reuse_stats(void* e, long long* out, int n) try {
    if (!e || n < 0 || (n > 0 && !out)) return -1;
    const Dense& d = *(const Dense*)e;
    const carthage::SnapshotStore* s = d.store.get();
    const carthage::SnapshotStore::Stats& b = d.r_base;
    const long long v[20] = {d.r_restores, d.r_miss, d.r_rows, d.r_last_k, d.r_last_rows, d.r_last_chunk, d.r_published,
                             s ? (long long)s->entries().size() : 0, s ? (long long)s->ledger_bytes() : 0,
                             s ? (long long)s->cap_bytes() : 0, b.evicted + (s ? s->stats().evicted : 0),
                             b.refused + (s ? s->stats().refused : 0), b.invalidated + (s ? s->stats().invalidated : 0),
                             (long long)d.eng.state_bytes(), d.eng.grid_rows(), (long long)(d.r_restore_ms * 1000.0),
                             (long long)std::max(d.ledger_peak, s ? s->peak_bytes() : 0), (long long)d.held_peak,
                             d.r_discarded, s ? (long long)s->slot_bytes() : (long long)d.eng.state_bytes()};
    for (int i = 0; i < n && i < 20; ++i) out[i] = v[i];
    return 20;
} catch (...) {  // Codex r5 #2: every exported call of this package returns, never throws
    return -1;
}

// N35 stage 6 P3: the store's entries in position order, at most cap: pos[i], the FNV-1a 64 of its state bytes,
// (nonfinite may be null) the count of its fp32 values that are not finite (G431 f) and (ids_hash may be null) the
// FNV-1a 64 of its prefix ids. Returns the entries held (may exceed cap), -1 on a bad argument or an exception (its
// text in err; Codex r5 #2: nothing crosses the C ABI). TEST ONLY capi_list_bad_alloc: the allocation fails.
int cdense_snapshot_list(void* e, int* pos, unsigned long long* fnv, long long* nonfinite, unsigned long long* ids_hash,
                         int cap, char* err, int errlen) {
    try {
        if (!e || cap < 0 || (cap > 0 && (!pos || !fnv))) throw std::invalid_argument("bad arguments");
        const Dense& d = *(const Dense*)e;
        if (!d.store) return 0;
        static const bool list_fault = capi_fault("capi_list_bad_alloc");
        if (list_fault) throw std::bad_alloc();
        std::vector<const carthage::SnapshotStore::Entry*> es;
        for (const auto& x : d.store->entries()) es.push_back(&x);
        std::sort(es.begin(), es.end(), [](const auto* a, const auto* b) { return a->pos < b->pos; });
        for (int i = 0; i < cap && i < (int)es.size(); ++i) {
            pos[i] = es[(size_t)i]->pos;
            fnv[i] = carthage::fnv1a64(es[(size_t)i]->bytes, d.store->entry_bytes());
            if (ids_hash) ids_hash[i] = es[(size_t)i]->hash;
            if (!nonfinite) continue;
            const float* f = (const float*)es[(size_t)i]->bytes;
            long long bad = 0;
            for (size_t j = 0; j < d.store->entry_bytes() / sizeof(float); ++j) bad += !std::isfinite(f[j]);
            nonfinite[i] = bad;
        }
        return (int)es.size();
    } catch (const std::exception& ex) {
        set_err(err, errlen, ex.what());
        return -1;
    }
}

// N35 stage 6 P3 (N5 G608 d): the slot's full state digest, Engine::kv_digest from the FNV basis: the committed K / V
// rows of every attention layer and every DeltaNet layer's S and conv window. 0, or -1 with err.
int cdense_state_digest(void* e, unsigned long long* out, char* err, int errlen) {
    try {
        if (!e || !out) throw std::invalid_argument("bad arguments");
        *out = ((Dense*)e)->eng.kv_digest(0xcbf29ce484222325ull);
        return 0;
    } catch (const std::exception& ex) {
        set_err(err, errlen, ex.what());
        return -1;
    }
}

// N35 stage 6 P3: a cap on the store below the derived one (D2), in bytes (< 0: the derived cap alone); unpinned entries
// past it are evicted at once. Kept across cdense_set_reuse. Returns the effective cap, -1 on a bad handle, -2 (Codex
// r3 #1) when it is below the pinned snapshots' bytes: refused, the cap and the pins unchanged (the frozen prefix of
// a client's system prompt is never dropped by a cap).
long long cdense_set_snapshot_cap(void* e, long long bytes) try {
    if (!e) return -1;
    Dense& d = *(Dense*)e;
    const long long was = d.cap_override;
    d.cap_override = bytes < 0 ? -1 : bytes;
    if (!d.store) return 0;
    try {  // Codex r6 #3: a failure restores the previous override
        static const bool cap_throw = capi_fault("capi_cap_bytes_throw");
        if (cap_throw) throw std::bad_alloc();  // TEST ONLY: snapshot_cap_bytes (its strings) failing
        if (!d.store->set_cap(snapshot_cap_bytes(d))) {
            d.cap_override = was;
            return -2;
        }
    } catch (...) {
        d.cap_override = was;
        return -1;
    }
    return (long long)d.store->cap_bytes();
} catch (...) {  // snapshot_cap_bytes reads /proc/meminfo (strings): an allocation failure is -1, the cap unchanged
    return -1;
}

// N35 stage 6 P3 (D2, the frozen prefix; P5 passes the end of system prompt + tools): the snapshot at the deepest grid
// position at or below rows is pinned, now and whenever it is published: eviction never takes it (an invalidation
// does, when the slot's rows below it are rewritten). rows < 0: none. Kept across cdense_set_reuse. 0, -1 bad handle.
int cdense_snapshot_pin(void* e, int rows) try {
    if (!e) return -1;
    Dense& d = *(Dense*)e;
    d.pin_rows = rows < 0 ? -1 : rows;
    const int R = d.eng.grid_rows();
    if (d.store) d.store->set_pin(d.pin_rows < R ? -1 : d.pin_rows / R * R);
    return 0;
} catch (...) {
    return -1;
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
    } catch (...) {  // Codex r6 #1: nothing crosses the C ABI, whatever was thrown
        if (dp) dp->valid = false;
        cudaDeviceSynchronize();
        set_err(err, errlen, "a value that is not a std::exception was thrown");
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
        if (d.store) d.store->clear();  // N35 stage 6 P3: the slot is rewritten from row 0
        d.eng.reset(0);
        // Codex r4 #2: this prefill publishes nothing, so it takes no grid snapshot (no harvest outside the budget)
        struct Capture {
            Dense& d;
            bool on;
            ~Capture() { if (on) d.eng.set_grid_snapshots(true); }
        } capture{d, d.store != nullptr};
        if (capture.on) d.eng.set_grid_snapshots(false);
        const std::vector<float> lg = d.eng.prefill(0, std::vector<int32_t>(ids, ids + n), prefill_chunk());
        if (d.store) d.r_discarded += (long long)d.eng.take_grid_snapshots().size();  // not a request: none published
        std::copy(lg.begin(), lg.end(), out);
        return V;
    } catch (const std::exception& ex) {
        set_err(err, errlen, ex.what());
        return -1;
    } catch (...) {  // Codex r6 #1: nothing crosses the C ABI, whatever was thrown
        set_err(err, errlen, "a value that is not a std::exception was thrown");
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
            if (cb_throws_int) throw 1;  // TEST ONLY (capi_cb_throw_int): a callback that throws a non-std value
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
        publish(d, prompt, n);  // N35 stage 6 P3: a recurrent slot's snapshots, at the request's end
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
        fail_request(dp);
        set_err(err, errlen, ex.what());
        return -1;
    } catch (...) {  // Codex r6 #1: nothing crosses the C ABI, whatever was thrown
        fail_request(dp);
        set_err(err, errlen, "a value that is not a std::exception was thrown");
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
            if (cb_throws_int) throw 1;  // TEST ONLY (capi_cb_throw_int)
            st.add_generated(cur);
            if (emitted >= max_new) break;
            if (d.eng.seq_len(0) + 1 > d.eng.max_len()) { finish = 3; break; }
            d.eng.decode_logits(0, cur, lg);
        }
        if (t1 < 0) t1 = now_ms();
        publish(d, prompt, n);
        commit(d, prompt, n);  // every finish: rows [0, n) are the prompt's prefill, decode rows sit above (G340)
        if (stats) {
            stats[0] = t1 - t0; stats[1] = now_ms() - t1; stats[2] = finish; stats[3] = emitted; stats[4] = k; stats[5] = n;
            stats[6] = 0;
        }
        return emitted;
    } catch (const std::exception& ex) {
        fail_request(dp);
        set_err(err, errlen, ex.what());
        return -1;
    } catch (...) {  // Codex r6 #1: nothing crosses the C ABI, whatever was thrown
        fail_request(dp);
        set_err(err, errlen, "a value that is not a std::exception was thrown");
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
        publish(d, prompt, n);
        commit(d, prompt, n);
        return k;
    } catch (const std::exception& ex) {
        fail_request(dp);
        set_err(err, errlen, ex.what());
        return -1;
    } catch (...) {  // Codex r6 #1: nothing crosses the C ABI, whatever was thrown
        fail_request(dp);
        set_err(err, errlen, "a value that is not a std::exception was thrown");
        return -1;
    }
}
}
