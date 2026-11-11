// Bit-Plane Tiered Speculation engine (docs/BPTS_NATIVE.md): a W4 model whose 3-bit high planes live in VRAM (the
// draft model) and whose 1-bit low planes live in host RAM; verification adds the CPU's exact low-plane residual to
// the GPU's high-plane partial sums, so accepted tokens are the W4 model's greedy tokens.
#pragma once
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <stdexcept>
#include <vector>

namespace carthage {

// N5 G213 b1 (research/n5/plans/2026-11-10_g213_b1_stage_ahead.md): the stage-ahead verify's process-wide probe state
// (engine_bpts.cu). stage_ahead_state: a lock-free read of the last published record - "unknown", "on",
// "off: <reason>" or "fatal: <reason>" (static strings). stage_ahead_check_latch: throws when an earlier probe timed
// out after its publication (the context may hold a spinning gate); called before any CUDA work. stage_ahead_probe:
// under the probe mutex, the cached result for the current (device, context, context id), running the probe once per
// key on the caller's device scratch (yhi, copy: >= 1024 floats; out: >= 1024 halves); nullptr = b1 may run, else
// the static reason; throws on the fatal timeout (latch set, every probe resource kept).
const char* stage_ahead_state();
void stage_ahead_check_latch();
const char* stage_ahead_probe(float* yhi, float* copy, __half* out);
#ifdef CARTHAGE_BPTS_TEST_HOOKS
void stage_ahead_test_hold_mutex(bool hold);  // TEST ONLY (build/libcarthage_bpts_test.so): the fork test's held mutex
#endif

struct BLinear {
    int group = 0, n = 0, k = 0;
    const uint32_t* hi = nullptr;      // GPU 3-bit planes
    const __half *scales = nullptr, *offsets = nullptr, *bias = nullptr;
    const uint8_t* lo = nullptr;       // host 1-bit plane (LUT layout)
    const uint16_t* hs = nullptr;      // host copy of the fp16 group scales (CPU residual)
    const uint32_t* lo_gpu = nullptr;  // low plane cached in VRAM (one word per 32-k block): no CPU residual
    size_t lo_off = 0;                 // offset of the low plane within its layer's PCIe-streamed ring slot
};

struct BLayer {
    const __half *in_norm = nullptr, *post_norm = nullptr;
    BLinear q, k, v, o, gate, up, down;
};

struct BptsStats {
    long drafted = 0, accepted = 0, passes = 0, emitted = 0, chain_hits = 0;  // chain_hits: passes drafted in advance
    long copy_passes = 0, copy_accepted = 0;  // X5 Track L 3: passes whose drafts were copied from the context
    double draft_ms = 0, verify_ms = 0, verify_cpu_ms = 0, prefill_ms = 0;  // plane passes (passes - copy_passes)
    double copy_ms = 0, copy_cpu_ms = 0;  // copy passes, timed apart (N5 G212: they were in neither timer)
};

struct MultiStats {  // generate_multi: one verification pass per round serves every active user
    long rounds = 0, rows = 0, emitted = 0, drafted = 0, accepted = 0;
    double draft_ms = 0, verify_ms = 0, verify_cpu_ms = 0, prefill_ms = 0, decode_ms = 0;
    std::vector<std::vector<double>> token_ms;  // per user: time of each emitted token since the decode start
};

// one user's draft chain: KV ring, device-side token / position / split / step, pinned staging, captured graph
struct DraftSlot {
    std::vector<__half*> kr, vr;
    int32_t *dtok = nullptr, *dstep = nullptr, *dlist = nullptr, *hci32 = nullptr, *hlist = nullptr;
    int64_t *dpos = nullptr, *dsplit = nullptr, *hci64 = nullptr;
    float *dplist = nullptr, *hplist = nullptr;
    cudaGraphExec_t graph = nullptr;
    cudaEvent_t done = nullptr;  // recorded after the chain's results reach the host
    int chain_n = 0, len = 0;
};

class BptsEngine {
  public:
    uint64_t logits_digest() const { return dig_; }  // G1 (CARTHAGE_GATE_DIGEST=1): raw fp16 logits fold
    // lo_cache_mb: VRAM for caching low planes (whole layers from the first); those layers need no CPU residual
    // slots: independent sequences (users), each with max_len positions of KV cache and its own draft chain
    BptsEngine(const std::string& cbin, int max_len = 2048, int device = 0, double lo_cache_mb = 0, int slots = 1);
    int cached_layers = 0;
    ~BptsEngine();
    BptsEngine(const BptsEngine&) = delete;
    BptsEngine& operator=(const BptsEngine&) = delete;

    static constexpr int PREFILL_CHUNK = 256;  // rows per prefill chunk; chunks end on absolute multiples of it (CR1)
    static constexpr int PREFILL_GEMV_ROWS = 16;  // launch_qlinear runs a chunk of <= 16 rows on GEMV (GEMV_MAXM), else GEMM
    int vocab() const { return V_; }
    int seq_len() const { return len_; }
    void reset() { len_ = 0; }
    // full-model (W4 = hi + lo) pass over rows appended at seq_len; returns fp32 logits [rows, vocab] (rows <= 16)
    std::vector<float> verify(const std::vector<int32_t>& ids);
    // V1 (docs/reviews/DECODE_IDEAS_2026-10-16.md): the same verification pass, argmax on the device (launch_argmax: max
    // value, lowest index on ties = argmax_row for finite logits) and only S token ids back (no 1.2 MB logits copy)
    std::vector<int32_t> verify_argmax(const std::vector<int32_t>& ids);
    // prompt: GPU-only W4 GEMM in chunks of up to 256 rows (weights rebuilt per matrix from the 3-bit planes + the low
    // plane streamed over PCIe or cached in VRAM); returns the last row's logits
    std::vector<float> prefill(const std::vector<int32_t>& ids);
    std::vector<float> prefill_verify(const std::vector<int32_t>& ids);  // verify() in 16-row chunks (reference)
    void rollback(int n) {
        if (n < 0 || n > len_) throw std::runtime_error("bad rollback");
        len_ = n;
    }
    // greedy speculative generation (K draft tokens per verification pass, pipelined drafting); returns the tokens
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt, int max_new, int K, BptsStats* st = nullptr);
    std::vector<int32_t> generate_plain(const std::vector<int32_t>& prompt, int max_new);  // verify() one token at a time
    // streaming entry point: K draft tokens per verification pass — greedy (temperature <= 0): exact speculation;
    // temperature / top-p: exact speculative sampling (same output distribution as sampling the verification model).
    // K <= 0: the verification model one token at a time. on_token returns false to stop.
    typedef bool (*TokenFn)(int32_t token, void* user);
    // keep > 0 (AG1-PC prefix reuse, opt-in): positions 0 .. keep-1 already hold the KV of prompt[0 .. keep-1] (the
    // caller checked the tokens); only prompt[keep ..] is prefilled. keep = 0: reset + full prefill (the default).
    int stream(const std::vector<int32_t>& prompt, int max_new, int K, float temperature, float top_p, uint64_t seed,
               TokenFn on_token, void* user, BptsStats* st, int keep = 0);
    // multi-user greedy speculation: every prompt in its own slot; each round drafts K tokens per active user, then
    // one verification pass carries all users' rows (users * (K + 1) <= 16). Each user's tokens equal generate()'s.
    std::vector<std::vector<int32_t>> generate_multi(const std::vector<std::vector<int32_t>>& prompts, int max_new,
                                                     int K, MultiStats* st = nullptr);
    void select_slot(int u);  // the single-sequence API (prefill / verify / generate / stream) acts on slot u
    void prebuild_draft_graphs();  // X5: every draft graph now (per slot, per batch size), not on first use
    void set_graph_limit(double mib) { graph_limit_mib_ = mib; }  // X5: the server's VRAM cap for optional graph memory
    // X5 P3 continuous batching: a request joins a slot (prefill of prompt[keep:] on the slot's kept rows; returns its
    // first greedy token), then takes part in rounds: each round drafts per user (an exact copy draft when its context
    // repeats, else batched plane drafts, at most K), one verification pass carries every user's rows, each user
    // accepts as speculate() does. users: (slot, token budget >= 1); returns per user its tokens of the round (accepted
    // drafts, then the verifier's next token; empty when the slot is full). Greedy; each user's tokens equal generate().
    int32_t batch_join(int slot, const std::vector<int32_t>& prompt, int keep);
    // P3b: the same join in pieces between rounds. begin: the slot keeps its first `keep` rows. piece: prefill
    // prompt[pos .. e) inside the current absolute PREFILL_CHUNK, at most max_rows + 16 rows (max_rows, extended to the
    // chunk's end rather than leave a <= 16-row remnant in it, so every piece is GEMM-class or a whole cold chunk: rows
    // equal a fresh prefill's, CR1); returns
    // true and *first (the first greedy token) once the prompt is complete.
    void batch_join_begin(int slot, int keep);
    bool batch_join_piece(int slot, const std::vector<int32_t>& prompt, int& pos, int max_rows, int32_t* first);
    // info (optional): per user {drafted, 1 if those were a copy draft}
    std::vector<std::vector<int32_t>> batch_round(const std::vector<std::pair<int, int>>& users, int K,
                                                  MultiStats* st = nullptr, std::vector<std::pair<int, int>>* info = nullptr);
    int slots() const { return nslots_; }
    size_t lo_host_bytes() const;  // low-plane bytes the CPU residual reads per verification pass
    size_t gpu_weight_bytes() const { return gpu_bytes_; }
    // PCIe tier: n of the non-cached layers (evenly spaced) get their low planes streamed into VRAM during each
    // verification pass and run the complete W4 GEMV on the GPU; the CPU residual covers the rest. Returns the n used.
    int set_stream_layers(int n);
    int stream_layers() const { return (int)stream_order_.size(); }
    std::vector<int> eos;
    std::vector<float>* prefill_logits_out = nullptr;  // debug (AG1-PC): stream() copies its prefill logits here

  private:
    int H_ = 0, NH_ = 0, KVH_ = 0, D_ = 0, I_ = 0, L_ = 0, V_ = 0, max_len_;
    float eps_ = 1e-6f;
    int len_ = 0;
    void* arena_ = nullptr;
    size_t gpu_bytes_ = 0;
    std::vector<uint8_t> host_;        // host-side tensors (lo planes, host copy of the group scales, embedding)
    std::vector<BLayer> layers_;
    const uint32_t* head_qw_ = nullptr;
    const __half *head_s_ = nullptr, *head_o_ = nullptr, *final_norm_ = nullptr, *rope_cos_ = nullptr,
                 *rope_sin_ = nullptr;
    const __half* embed_ = nullptr;    // host [V, H]
    std::vector<__half*> kc_, vc_;
    float* dpart_ = nullptr;  // O18a: per (head, part) softmax partials of the draft attention; null = the old kernel
    // device activations (max 16 rows)
    __half *x_, *h_, *qp_, *kp_, *vp_, *q_, *att_, *g_, *u_, *m_, *y_, *logits_;
    int32_t* vam_out_ = nullptr; float* vam_pv_ = nullptr; int* vam_pi_ = nullptr; int32_t* vam_host_ = nullptr;  // V1
    // V1 (PREREG_V1, x1.0073, identical): device argmax for the greedy verification, DEFAULT ON (gate rule
    // --readback v1_argmax); CARTHAGE_V1=0 = the old full-logits readback (A/B switch)
    bool v1_ = [] { const char* e = std::getenv("CARTHAGE_V1"); return !(e && e[0] == '0'); }();
    uint64_t dig_ = 0xcbf29ce484222325ull;  // G1: fold of every prefill / verification logits row (digest mode only)
    float *yhi_[3], *ylo_[3];
    int32_t *qa_, *qasum_, *argmax_;
    float* dprob_;
    float* hprob_;
    float* qxs_;
    int64_t *slot_, *pos_;
    // host pinned
    int8_t* ha_;
    float *hxs_, *hlo_[3];
    __half* hemb_;
    int64_t* hrows_;
    int32_t* hargmax_;
    std::vector<uint8_t> tl_, th_;     // residual LUT scratch
    cudaStream_t st_ = nullptr, cst_ = nullptr, dst_ = nullptr;  // verification (high priority), PCIe streaming, draft
    // draft chain (forward_draft on dst_): 1-row activations, KV ring per layer, device-side inputs, pinned staging
    __half *dx_, *dh_, *dy_, *dqp_, *dkp_, *dvp_, *dq_, *datt_, *dg_, *du_, *dm_, *dlogits_;
    int32_t *dqa_, *dqasum_, *dtok_, *dstep_, *dlist_;
    float *dqxs_, *dplist_;
    int64_t *dpos_, *dsplit_;
    std::vector<__half*> kr_, vr_;
    int32_t *hci32_, *hlist_;
    int64_t* hci64_;
    float* hplist_;
    __half* hdlog_ = nullptr;
    int chain_n_ = 0;
    cudaEvent_t chain_done_ = nullptr;
    int nslots_ = 1, cur_slot_ = 0;
    size_t kv_off_ = 0;                // slot base within each layer's cache (draft attention)
    std::vector<DraftSlot> ds_;
    bool build_draft_graph();       // the selected slot's single-row draft step (draft_graph_); false: none kept
    bool build_rows_graph(int M);   // the M-row batched draft step (bgraph_[M]); false: none kept
    double graph_limit_mib_ = 0;    // X5: a draft graph is kept only while the device stays at or under this (0: no limit)
    int graph_cooldown_ = 0;        // chains left before a graph that could not be kept is tried again
    bool prebuilt_ = false;         // prebuild_draft_graphs() ran: no graph is built lazily afterwards
    void save_slot();
    void load_slot(int u);
    // batched drafting (generate_multi): rows of several users in one draft step; per-row slot / token / position /
    // split on the device, one captured graph per row count
    bool batch_draft_ = true;          // CARTHAGE_BATCH_DRAFT=0: per-user chains (A/B)
    __half *bx_, *bh_, *by_, *bqp_, *bkp_, *bvp_, *bq_, *batt_, *bg_, *bu_, *bm_, *blogits_;
    int32_t *bqa_, *bqasum_, *btok_, *bstep_, *blist_, *bargmax_, *hb32_, *hblist_;
    float *bqxs_, *bplist_, *bprob_, *hbplist_;
    int64_t *bpos_, *bsplit_, *bslot_, *hb64_;
    cudaGraphExec_t bgraph_[17] = {};
    cudaEvent_t bdone_ = nullptr;
    int bchain_m_ = 0, bchain_n_ = 0;
    struct ChainReq { int slot; int32_t tok; int pos, split; };
    void forward_draft_rows(int M);
    void start_chains(const std::vector<ChainReq>& reqs, int n);  // n steps for every request, one batch
    std::vector<std::vector<int32_t>> finish_chains();
    int pipe_depth_ = 0;               // draft steps run during each verification (CARTHAGE_PIPELINE, 0 = off; X5)
    struct BatchUser { int32_t cur = 0; std::vector<int32_t> hist; };  // P3: the next input token; prompt + emitted
    std::vector<BatchUser> busr_;
    void start_chain(int32_t tok, int pos, int split, int n);
    std::vector<int32_t> finish_chain();
    std::vector<float> chain_p_;       // finish_chain(): the chain's draft top-1 probabilities
    float draft_tau_ = 0.f;            // R7b(2): stop drafting after a token with top-1 p < tau (CARTHAGE_DRAFT_TAU, 0 = off)
    // N5 G221: the truncated draft head (CARTHAGE_DRAFT_VOCAB_N, native/draft_vocab.h; 0 = the full head drafts): the
    // lm_head columns of dvn_ ids gathered at load ([H/8][dvn_] words, [H/128][dvn_] scales / offsets), the ids on the
    // device (draft_advance maps a compact argmax through them) and on the host (the sampled path's logits)
    int dvn_ = 0;
    uint32_t* dvqw_ = nullptr;
    __half *dvs_ = nullptr, *dvo_ = nullptr;
    int32_t* dvmap_ = nullptr;
    std::vector<int32_t> hdvmap_;
    // X5 Track L 3, exact copy drafts (default on, below): a pass whose context has an earlier repeat of its suffix (>= copy_min_
    // tokens) verifies the tokens that followed it (<= copy_k_) instead of drafting on the planes
    // default 3 since X5 (2026-11-01; paired A B B A on the 28 b1 trace prompts: code edit x1.92, agent x1.25, rag x1.14,
    // math x1.04, chat x1.02, json x0.99; 336 / 336 requests token-identical): CARTHAGE_COPY_DRAFT=0 turns it off
    int copy_k_ = 3, copy_min_ = 2;    // CARTHAGE_COPY_DRAFT (0 = off), CARTHAGE_COPY_MIN
    bool copy_adapt_ = false;          // CARTHAGE_COPY_ADAPT: start at 3, double on full acceptance up to copy_k_
    void draft_gated(int32_t tok, int pos, int split, int n, std::vector<int32_t>& props, std::vector<float>& pp);
    int speculate(int32_t cur, int max_new, int K, BptsStats& S, const std::function<bool(int32_t)>& emit,
                  const std::vector<int32_t>* prompt = nullptr);
    cudaEvent_t ev_quant_ = nullptr, ev_ready_[2] = {}, ev_free_[2] = {};
    std::vector<void*> dev_allocs_, pinned_allocs_;
    bool host_registered_ = false;
    bool hadamard_ = false;            // layer inputs block-Hadamard rotated (the .cbin's weights are W R)
    bool zero_copy_ = true;            // combine reads the CPU residual from pinned host memory directly
    void init(const std::string& path, int device, double lo_cache_mb);
    void release();
    void* dmalloc(size_t n);
    void* hmalloc(size_t n);
    std::vector<int> stream_order_;    // streamed layers, ascending
    std::vector<int> stream_idx_;      // per layer: its index in stream_order_, or -1
    uint8_t* ring_[2] = {};            // two layer-sized slots for streamed low planes (LUT layout)
    size_t layer_lo_bytes_ = 0;
    bool prefetched_ = false;          // slots 0/1 already hold the next pass's first streamed layers
    const uint8_t* cur_ring_ = nullptr;  // set while forward_verify runs a streamed layer
    void issue_stream(int j);          // enqueue the j-th streamed layer's low planes into ring_[j % 2] on cst_
    cudaGraphExec_t draft_graph_ = nullptr;

    void embed_rows(const std::vector<int32_t>& ids);  // CPU gather into pinned, async H2D into x_
    void stage_rows(int S);                            // slot/pos rows for positions len_..len_+S-1
    // one quantized input shared by up to 3 linears: GPU hi GEMVs || CPU lo residuals, combined into outs
    void split_linears(const __half* x_in, int S, int K, const BLinear* const* lin, __half* const* outs, int n);
    void forward_verify(int S);
    void forward_verify_body(int S);
    // N5 G213 b1, stage-ahead verify (default on when eligible, CARTHAGE_STAGE_AHEAD=0 off): a CPU stage's combine and
    // everything after it are enqueued behind a gate kernel on st_ (launch_stage_gate) instead of the host blocking;
    // the stage stays pending until the next split_linears call (or the flush after the head) runs its residual and
    // release-stores its epoch into sa_word_ (host-mapped; only ever accessed through a system-scope atomic_ref)
    bool sa_on_ = false;
    bool sa_terminal_ = false;      // a drain failed (or the probe timed out): every resource is kept, calls refused
    std::atomic<bool> in_call_{false};  // single-owner guard: forward_verify / release() re-entry throws / leaks
    uint64_t* sa_word_ = nullptr;   // the epoch word (cudaHostAllocMapped) and its device pointer
    uint64_t* sa_dword_ = nullptr;
    uint64_t sa_epoch_ = 0;         // the greatest epoch a gate waits for (an abort publishes it: every gate released)
    cudaEvent_t sa_evq_[2] = {};    // evq(k % 2): one event would put stage k's record behind stage k - 1's gate
    struct SaPending {
        const BLinear* lin[3] = {};
        int n = 0, S = 0, K = 0, prof_stage = 0, ev = 0, ordinal = 0;
        uint64_t epoch = 0;
        long ops0 = 0;              // sa_ops_ when its gate was enqueued
        bool live = false;
    } sa_pend_;
    int sa_k_ = 0;                  // CPU stages enqueued in this pass (the pending ordinal)
    long sa_ops_ = 0, sa_max_ops_ = 0;  // operations enqueued on st_; the most enqueued behind one gate (<= 64)
    struct SaFail { int n, where; };    // TEST ONLY: CARTHAGE_TEST_FAIL_STAGE=N:WHERE[,..], each fires once, in order
    std::vector<SaFail> sa_fail_;
    size_t sa_fail_next_ = 0;
    bool sa_fail_drain_ = false;   // CARTHAGE_TEST_FAIL_DRAIN (TEST ONLY): treat the drain after a failure as failed
    uint64_t *sa_hash_ = nullptr, *sa_hhash_ = nullptr;  // TEST ONLY: CARTHAGE_TEST_STAGE_HASH per-linear hashes
    int sa_hslot_ = 0;
    FILE* sa_hfile_ = nullptr;
    void sa_setup();
    void sa_inject(int ordinal, int where);
    void sa_complete_pending();
    void sa_abort_and_drain();
    void sa_hash(const float* lo, const __half* out, int n);
    bool o18b_ = false;          // O18b (results/step5/PREREG_O18B.md): multi-row verify attention (default on; CARTHAGE_O18B=0 off)
    bool rows_one_slot_ = false; // every verify row is in one slot (set where the rows are staged)
    void forward_prefill(int S);
    void w4_linear(const BLinear& L, int S, int K, __half* out);  // on the already-quantized qa_ (prefill)
    uint32_t* w4_stage_ = nullptr;
    uint8_t* lo_stage_ = nullptr;
    bool ger_ = true;              // X5 GER: streamed layers with the CPU residual's exact arithmetic (CARTHAGE_GER=0: W4)
    float* gylo_[3] = {nullptr, nullptr, nullptr};  // GER low-plane products [MAXR][N] per linear of a group
    // X5 PF-OV: the host-resident low planes of a prefill chunk are copied on pst_ one linear ahead into two staging
    // buffers (lo_stage_, lo_stage2_), overlapping the copy with the previous linear's rebuild + GEMM (same bytes, same
    // kernels); CARTHAGE_PF_OVERLAP=0 keeps the serial copy on st_
    bool pf_ov_ = true;
    uint8_t* lo_stage2_ = nullptr;
    cudaStream_t pst_ = nullptr;
    cudaEvent_t pf_ready_[2] = {nullptr, nullptr}, pf_free_[2] = {nullptr, nullptr};
    std::vector<const BLinear*> pf_seq_;  // the chunk's linears with host low planes, in launch order
    size_t pf_used_ = 0;
    void pf_issue(size_t i);
    void forward_draft();
    double cpu_ms_ = 0;
  public:
    double prof_[4][2] = {};  // per stage kind (qkv, o, gate/up, down): [tables ms, residual ms], accumulated
    int prof_stage_ = 0;
    bool busy() const { return in_call_.load(); }  // N5 G213 b1: a verification is in flight (cbpts_destroy leaks then)
};

}  // namespace carthage
