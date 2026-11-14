// Bit-Plane Tiered Speculation engine (docs/BPTS_NATIVE.md): a W4 model whose 3-bit high planes live in VRAM (the
// draft model) and whose 1-bit low planes live in host RAM; verification adds the CPU's exact low-plane residual to
// the GPU's high-plane partial sums, so accepted tokens are the W4 model's greedy tokens.
#pragma once
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <stdexcept>
#include <vector>

#include "dt1_parts.h"
#include "host_buffer.h"
#include "kv_layout.h"

namespace carthage {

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

// N5 G208 F.2 point 2 / H.2 Q2 (carthage-bpts kvprobe): the GPU facts the KV8V family choice depends on (after
// cudaSetDevice). bps: resident decode_tiled_quant_kernel<G, false, true, false> blocks per SM (0 = no DT1 kernel)
struct Kv8vProbe {
    int sms = 0, bps = 0, cc_major = 0, cc_minor = 0;
    Dt1Parts parts{1, 1, 1024};
    bool dt1_capable = false;  // family A: head_dim 128, G in {1, 2, 4, 6, 7, 8}, bps > 0
    bool kv8_capable = false;  // family B: kv8v_draft_shape
};
bool kv8v_draft_shape(int D, int G);
Kv8vProbe kv8v_probe(int NH, int KVH, int D, int minpos_override);
// auto's family: the one Q6 measured faster on this GPU where it is capable, else B (nullptr *measured: unmeasured)
char kv8v_auto_family(const Kv8vProbe& p, const char** measured);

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
    // X5: the server's VRAM cap for optional graph memory (0 = no limit); N5 G208: above a certified cap's limit refused
    void set_graph_limit(double mib);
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

    // ---- N5 G208 stage 1: the KV cache format (research/n5/plans/2026-11-11_g208_stage1_design.md) ----
    // CARTHAGE_BPTS_KV = fp16 (default: per-layer fp16 caches, the pre-G208 engine byte for byte) | kv8v (fp16 K + int8
    // V in three slabs, native/kv_layout.h); CARTHAGE_BPTS_ATTN = auto | dt1 (family A) | kv8 (family B), KV8V only
    bool kv8v() const { return kv8v_; }
    char kv_family() const { return family_; }       // 'A' / 'B' in KV8V, 0 in fp16
    const std::string& knobs_json() const { return knobs_json_; }  // the memory-affecting knob vector (BPTS knobs:)
    // specplain (G236 / G243): every logits row the engine produces is checked finite on the host (full readback)
    bool check_finite_logits = false;
    // test driver hooks (carthage-bpts kvtest, FIXES G242): no effect unless called
    uint64_t state_digest();                         // FNV-1a of len_ and every cache byte (KV + draft ring), all slots
    void poison_stale();                             // the selected slot's rows past len_: V codes +-127, scales / K 1e4
    struct KvRow { std::vector<uint8_t> k, v8, vs, k_pre, v_pre; };  // one (pos, head) row; *_pre: captured pre-RoPE
    std::vector<std::vector<KvRow>> kvdump(int layer, int slot, const std::vector<int>& pos);  // [pos][head]
    void capture_pre_rope(bool on);                  // keep every written row's pre-RoPE K / V on the host (kvdump)
    std::map<int, uint64_t> row_digests;             // position -> FNV-1a of its logits row (when record_rows is set)
    bool record_rows = false;
    void run_chain(int32_t tok, int pos, int split, int n);  // start_chain + finish_chain (the E.2 admission check)
    struct TestChainReq { int slot; int32_t tok; int pos, split; };
    void run_chains(const std::vector<TestChainReq>& reqs, int n);

  private:
    int H_ = 0, NH_ = 0, KVH_ = 0, D_ = 0, I_ = 0, L_ = 0, V_ = 0, max_len_;
    float eps_ = 1e-6f;
    int len_ = 0;
    void* arena_ = nullptr;
    size_t gpu_bytes_ = 0;
    HostBuffer host_;                  // host-side tensors (lo planes, host copy of the group scales, embedding): huge pages (G327)
    std::vector<BLayer> layers_;
    const uint32_t* head_qw_ = nullptr;
    const __half *head_s_ = nullptr, *head_o_ = nullptr, *final_norm_ = nullptr, *rope_cos_ = nullptr,
                 *rope_sin_ = nullptr;
    const __half* embed_ = nullptr;    // host [V, H]
    // the main KV cache. fp16: kc_ / vc_ per-layer allocations (owned through dev_allocs_). KV8V: kc_ / vc8_ / vs_ are
    // NON-OWNING per-layer views into the three slabs kslab_ / vslab_ / sslab_ (each one dmalloc, freed through
    // dev_allocs_; release() clears the views and nulls the slabs)
    std::vector<__half*> kc_, vc_;
    std::vector<int8_t*> vc8_;
    std::vector<__half*> vs_;
    void *kslab_ = nullptr, *vslab_ = nullptr, *sslab_ = nullptr;
    KvLayout lay_;
    bool kv8v_ = false;
    char family_ = 0;
    bool family_auto_ = false;  // CARTHAGE_BPTS_ATTN auto / unset: resolved after the probe (FIXES G285)
    bool pa2_prefill_ = false;  // fp16: CARTHAGE_BPTS_PREFILL_ATTN=pa2, > 16-row prefill chunks on PA2 (FIXES G274)
    Dt1Parts dt1p_{1, 1, 1024};  // family A: the shared DT1 part rule (native/dt1_parts.h)
    float* dt1scr_ = nullptr;    // family A: DT1R_MAX_ROWS x dt1_scratch_floats(NH, PG) floats, LAST in init
    int* dt1cnt_ = nullptr;      // family A: DT1R_MAX_ROWS x KVH self-resetting tickets
    std::string knobs_json_;
    // the memory-affecting knob vector (code-derived: every getenv / init parameter that changes a device or pinned
    // allocation; tools/knob_registry.json bpts_memory names each knob's key). dir: +1 = a larger value takes more memory,
    // -1 = a smaller one does, 0 = the ordered strings (kv: kv8v < fp16; family: B < A)
    struct Knob { std::string key, str; double num; int dir; };
    std::vector<Knob> knobs_;
    void build_knobs(int dt1_pg, double lo_mb);
    void cert_check(bool have_pg);  // CARTHAGE_BPTS_CERT (design round 5 #5 / round 6, FIXES G244)
    int minpos_ovr_ = 0;            // CARTHAGE_LONG_MIN_POS (native/dt1_parts.h's parser)
    bool cert_ = false;          // CARTHAGE_BPTS_CERT bound this engine to a certified vector
    double cert_graph_mib_ = 0;  // its graph limit (0 = none)
    int cert_stream_ = 0;        // its stream layers
    int dmalloc_n_ = 0, dmalloc_fail_ = 0;  // CARTHAGE_TEST_DMALLOC_FAIL=n: the n-th dmalloc throws (I.7)
    long nan_row_ = -1, logits_rows_ = 0;   // CARTHAGE_TEST_NAN_LOGITS=r:i: a NaN at [r][i] of the r-th logits row
    int nan_idx_ = 0;
    void inject_nan(int rows);              // the hook, on st_ (rows = rows just written to logits_)
    void check_rows(const __half* h, int rows, int base);  // check_finite_logits / record_rows on a host copy
    void write_kv(int li, int S);           // the cache writer of S staged rows (fp16 rope_kv / KV8V rope_kv8)
    std::vector<__half> pre_k_, pre_v_;     // capture_pre_rope: [slot][layer][pos][KVH][D]
    bool capture_ = false;
    void capture_rows(int li, int S);       // copy kp_ / vp_ of S staged rows (hrows_) into pre_k_ / pre_v_
    void check_kv_format();                 // F.2 point 1 (before the CUDA context)
    void attention_rows(int li, int S, bool prefill);  // the cache's attention for S staged rows (verify / prefill)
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
    void check_ring_span(int64_t pos, int n, int64_t split) const;  // E.2 (both modes)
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
};

}  // namespace carthage
