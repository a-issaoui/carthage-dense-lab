// Native Carthage engine (docs/NATIVE_RUNTIME.md, step N1): dense Qwen2-family models fully resident on the GPU,
// no PyTorch. The forward pass reproduces runtime/engine.py operation for operation (same kernels, same fp16
// rounding order), so the Python engine is an exact oracle for the row-wise path.
#pragma once
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../kernels/cpu_moe.h"
#include "dt1_parts.h"
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <array>
#include <atomic>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace carthage {

// An on/off launch flag: unset -> def; exactly "1" / "0" -> on / off; anything else throws at engine construction
// (a value such as "10" or "yes" used to switch a path on or off by its first character).
inline bool env_flag(const char* name, bool def) {
    const char* e = std::getenv(name);
    if (!e || !*e) return def;
    if (!std::strcmp(e, "1")) return true;
    if (!std::strcmp(e, "0")) return false;
    throw std::runtime_error(std::string(name) + "='" + e + "': expected 0 or 1");
}

// N5 G539, for a launcher, first thing in main (one thread, nothing of CUDA called yet): the driver loads every
// kernel module with the context instead of at a kernel's first launch, unless the caller exported a mode. A
// qwen3_5_moe engine refuses a process whose mode is lazy (engine_load.cu); the Python loader does the same before it
// loads the library (runtime/native_dense.py). Never called by the library: setenv is not safe in a threaded host.
inline void eager_modules() {
    if (!std::getenv("CUDA_MODULE_LOADING")) setenv("CUDA_MODULE_LOADING", "EAGER", 1);
}

struct Linear {
    int bits = 0, group = 0, n = 0, k = 0;
    const uint32_t* qw = nullptr;
    const uint32_t* qh = nullptr;  // W5 / W6 only: the high-bit plane (kernels/carthage_qlinear_hb.cu)
    const __half* scales = nullptr;
    const __half* offsets = nullptr;
    const __half* bias = nullptr;
};

// N35 P6: what mixes the sequence in a layer (the header's `layer_types`; every family but qwen3_5_moe: attention)
enum class Mixer { Attention, DeltaNet };

struct LayerW {
    Mixer mixer = Mixer::Attention;  // Attention: K / V in kc_ / vc_; DeltaNet: the recurrent state in dn_s_ / dn_win_
    // in_norm: before attention; post_norm: before the MLP; *_out_norm: on the branch outputs (Gemma, OLMo 2);
    // q_norm / k_norm: over the whole projection (OLMo 2) or each head (Qwen3, Gemma 3). Absent = nullptr.
    const __half *in_norm = nullptr, *post_norm = nullptr, *attn_out_norm = nullptr, *mlp_out_norm = nullptr;
    const __half *q_norm = nullptr, *k_norm = nullptr;
    const __half *in_norm_b = nullptr, *post_norm_b = nullptr;  // LayerNorm shifts (GPT-NeoX)
    Linear q, k, v, o, gate, up, down;
    Linear q_gate;  // qwen3_5_moe attention layers: the output gate's rows of q_proj (N35 P7)
    // MLA (kv_lora_rank > 0): q_a -> q_a_norm -> q_b (or q), kv_a -> kv_a_norm; kv_b absorbed as w_uk / w_uv
    Linear q_a, q_b, kv_a;
    // Gated DeltaNet (mixer == DeltaNet): the q | k | v and z projections, the output projection and the fp32 rows:
    // gate rows a / b [value heads, hidden], A_log / dt_bias [value heads], conv taps [qkv, dn_conv], norm gain [value dim]
    Linear dn_qkv, dn_z, dn_out;
    const float *dn_a = nullptr, *dn_b = nullptr, *dn_A_log = nullptr, *dn_dt_bias = nullptr, *dn_conv = nullptr;
    const float* dn_norm = nullptr;
    const __half *q_a_norm = nullptr, *kv_a_norm = nullptr, *w_uk = nullptr, *w_uv = nullptr;
    // MoE (router set): experts on the GPU (gpu_slot0 = first slot in the expert buffer) or on the CPU (cpu_experts:
    // per expert gate / up / down in the CPU kernel layout); optional sigmoid-gated shared expert
    const __half* router = nullptr;
    int gpu_slot0 = -1;
    std::vector<std::array<W4Cpu, 3>> cpu_experts;
    const uint8_t* cpu_raw = nullptr;  // pinned: the CPU-layout experts back to back (streamed to the GPU for batches)
    Linear sh_gate, sh_up, sh_down;
    const __half* sh_router = nullptr;
};

struct Config {
    std::string model_type;
    int hidden = 0, heads = 0, kv_heads = 0, head_dim = 0, intermediate = 0, layers = 0, vocab = 0;
    float eps = 1e-6f;
    bool tied = false;
    std::vector<int> eos;
    // architecture options (runtime/engine.py ModelConfig); defaults = Llama / Qwen2
    bool qk_norm = false, qk_head_norm = false;
    bool gelu = false;                 // GELU-tanh gate (Gemma) instead of SiLU
    bool hadamard = false;             // weights quantized as W R: layer inputs block-Hadamard rotated
    float embed_scale = 1.f, residual_scale = 1.f, attn_scale = 0.f;  // attn_scale 0: 1/sqrt(head_dim)
    float logits_div = 1.f, attn_softcap = 0.f, final_softcap = 0.f;
    std::vector<int> windows;          // per-layer sliding window (0 = full)
    int kv_lora_rank = 0, q_lora_rank = 0, qk_nope = 0, qk_rope = 0, v_head_dim = 0;  // MLA (0 = standard attention)
    // GPT-NeoX (ROADMAP Track A): LayerNorm with bias, plain exact-GELU MLP with biases, a partial rotary width
    // (rotary_dim < head_dim: the rest of each head passes through), parallel or sequential residual
    bool neox = false, parallel = false;  // neox: the LayerNorm-family layer (gpt_neox, stablelm)
    bool ln_gated = false;                 // that layer's MLP: gated SiLU (stablelm) or plain exact GELU (gpt_neox)
    int rotary_dim = 0;
    bool rope_interleave = false;
    // MoE: experts per layer, routed per token, top-k renormalization, expert slot layout (runtime/moe.py)
    int num_experts = 0, experts_per_tok = 0, moe_inter = 0, moe_group = 0;
    bool norm_topk = false;
    float routed_scale = 1.f;  // DeepSeek routed_scaling_factor
    long long slot_bytes = 0, slot_offs[9] = {};
    // qwen3_5_moe (N35): the Gated DeltaNet layers' key / value heads and head widths, the causal conv's taps, and
    // the attention layers' output gate (runtime/engine.py ModelConfig, same names)
    int dn_key_heads = 0, dn_value_heads = 0, dn_key_dim = 0, dn_value_dim = 0, dn_conv = 0;
    bool attn_gate = false;
};

class Engine {
  public:
    // n_slots sequences of max_len tokens each; max_rows = largest pass (prefill chunk)
    // expert_gpu_mb: MoE experts of the last layers that fit this budget stay in VRAM, the others run on the CPU;
    // < 0 = auto (G360): NE1 with an empty cache that expert_fit sizes under the caller's device cap
    // (the Python engine's expert_policy "cpu" with the same expert_cache_mb places them identically)
    Engine(const std::string& cbin_path, int n_slots = 1, int max_len = 4096, int max_rows = 512, int device = 0,
           double expert_gpu_mb = 0);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    const Config& config() const { return cfg_; }
    const std::vector<LayerW>& layers() const { return layers_; }  // read-only (probes: cpuexp)
    int n_slots() const { return n_slots_; }
    int max_len() const { return max_len_; }
    const char* kv_cache_format() const { return kv8v_ ? "kv8v" : kv8_ ? "kv8" : "fp16"; }  // resolved at load
    void check_slot(int slot) const {
        if (slot < 0 || slot >= n_slots_) throw std::runtime_error("slot out of range");
    }
    int seq_len(int slot) const { check_slot(slot); return lens_[slot]; }
    void reset(int slot) { check_slot(slot); new_sequence(slot); lens_[slot] = 0; if (dn_layers_) dn_zero(slot); }
    // keep the first n positions. A slot with recurrent state (Gated DeltaNet layers) holds its whole prefix folded
    // into that state: n is its length (nothing to do) or 0 (the state and the conv's window zeroed), else it throws.
    // N35 stage 6 P1: src, a state_save block taken at length n (n <= the length: the K / V rows below n are untouched
    // by anything written at or above it), restores the slot to n through state_load; the length is set after it
    void rollback(int slot, int n, const void* src = nullptr);
    // N35 stage 6 P1 (N5 G580): a slot's recurrent state block, state_bytes() host bytes: every DeltaNet layer's S,
    // then its conv window, in layer order, fp32 (0 bytes without DeltaNet layers). One async copy per buffer on the
    // compute stream (after the passes queued on it), then one sync. state_load marks the slot torn before its first
    // copy and clears it after the sync (dn_zero's pattern): a load that throws leaves the slot refused until a reset
    // or a load that completes. On any failure the copies queued are waited for before the throw (dst / src are the
    // caller's, and must be page-locked: pageable bytes are refused by name, a copy to them being host-synchronous)
    size_t state_bytes() const { return dn_layers_ ? (size_t)dn_layers_ * (dn_s_bytes_ + dn_win_bytes_) / n_slots_ : 0; }
    void state_save(int slot, void* dst);
    void state_load(int slot, const void* src);
    // N35 stage 6 P2: grid snapshots. With them on, a prefill piece that completes a whole cell [kR, (k + 1)R) of the
    // grid (R = max_rows_, the C ABI's FRESH_CHUNK) on a slot whose rows below were all written that way (the cold
    // prefill's partition: G581) has its state block copied to pinned host staging inside the pass, each layer's S and
    // window right after that piece's mixer and before the next piece's (forward's group), owned by an event until
    // the host takes the bytes; the host never waits for it (Codex P2 item 2): a snapshot is taken from staging once
    // its event has completed at a sync the engine makes anyway (each MoE layer's routing sync), checked after each
    // group. Each record keeps its identity (round 1 item 1, round 2 item 8). take_grid_snapshots() never waits (Codex
    // round 2): it moves out the records, of this call or of an earlier committed one, whose copies have ended; the
    // rest stay staged and owned (grid_snapshots_pending), for a later take or for wait_grid_snapshots(), which waits
    // for them, each wait counted in grid_snapshot_waits. A later prefill keeps them owned and plans from the free
    // blocks; a request whose grid snapshots the free blocks cannot cover is refused by name before it runs. A
    // call that throws or is stopped keeps none (round 1 item 6: publication, P3's, is per committed request), its
    // copies ended before their staging is reused (Codex P2 item 1). Off by default.
    struct GridSnap {
        uint64_t call = 0;                // the prefill call (Engine-wide count) that produced it
        int slot = 0, pos = 0, grid = 0;  // the state after rows [0, pos) of the slot, on a grid of `grid` rows
        uint64_t gen = 0, kv_epoch = 0, hash = 0;  // the slot's generation and K / V epoch then; fnv1a64 of ids
        std::vector<int32_t> ids;  // rows [0, pos): compared byte for byte before a restore (the hash is an index)
        std::vector<char> state;   // state_bytes(), state_save's layout
    };
    // on: refused by name unless every layer has MoE (the 2g staging bound relies on each MoE layer's routing sync)
    void set_grid_snapshots(bool on);
    static long live_snapshot_blocks();  // staging blocks allocated and not freed, process-wide (tests)
    std::vector<GridSnap> take_grid_snapshots();
    void wait_grid_snapshots() { snap_settle(true); }  // every staged snapshot taken from staging (waits counted)
    size_t grid_snapshots_pending() const { return snap_pend_.size(); }  // copied, not yet taken from staging
    size_t grid_snapshot_free_blocks() const { return (size_t)std::count(snap_busy_.begin(), snap_busy_.end(), 0); }
    size_t snapshot_staging_bytes() const { return snap_stage_.size() * state_bytes(); }  // pinned host, 0 device
    long long grid_snapshot_waits() const { return snap_waits_; }  // host waits for a copy no existing sync covered
    // a slot's generation (moves on reset / rollback to 0) and K / V epoch (also on any rollback below the length)
    uint64_t slot_generation(int slot) const { check_slot(slot); return gen_[slot]; }
    uint64_t kv_epoch(int slot) const { check_slot(slot); return kv_epoch_[slot]; }
    // N35 stage 6 P3: the fields of a snapshot's key (native/snapshot_store.h SnapshotKey) the engine decides: the
    // grid R (the largest pass), g (pieces per batched group) and the batch threshold (rows from which a prompt pass
    // takes the batched MoE path)
    int grid_rows() const { return max_rows_; }
    int prefill_group() const { return std::max<int>(1, (int)pc_.size()); }
    int batch_min_rows() const { return moe_batch_min_; }
    // tests only (tests/test_q35_snapshots.py, carthage-native snapshots): the compute stream, to queue work ahead of a
    // load and to query that a failed load returned with nothing outstanding
    cudaStream_t debug_stream() const { return st_; }
    // N35 P10: the serving layer's question (native/capi_dense.cpp refuses prefix reuse, warm and speculation by name)
    bool recurrent() const { return dn_layers_ != 0; }
    // N35 P6: the engine's own accounting, per layer (bytes over every slot; 0: the layer has no such buffer), for
    // the VRAM model (tools/carthage_cost/moe.py allocations) and tests/test_q35_layout.py
    struct LayerBytes { size_t k = 0, v = 0, state = 0, window = 0; };
    std::vector<LayerBytes> layer_bytes() const;
    size_t arena_bytes() const { return blob_bytes_; }
    size_t kv_position_bytes() const { return kv_pos_bytes(); }
    // one slot's S [value heads, key dim, value dim] (window = false) or conv window [qkv, dn_conv - 1] of a
    // DeltaNet layer, fp32, read / written whole (fixture comparisons; the layout test's one changed float)
    std::vector<float> dn_get(int layer, int slot, bool window);
    void dn_set(int layer, int slot, bool window, const std::vector<float>& v);
    // N35 P8: one Gated DeltaNet mixer on its own (tests/test_q35_deltanet*.py; forward runs the same Engine::dn_mixer):
    // h [rows, hidden] the mixer's normed input, one row per entry of slots (a slot's rows in order are its next
    // tokens). Advances those slots' state and window; returns each stage. Lengths are not touched.
    struct DnDebug {
        std::vector<__half> pre, z, o, y;         // qkv and z projections, the gated norm's output, the mixer's output
        std::vector<float> beta, decay, c, out;   // gates [rows, value heads], q | k | v after the conv, S^T q
    };
    DnDebug dn_debug(int layer, const std::vector<int>& slots, const std::vector<__half>& h);
    std::vector<size_t> dn_scratch_bytes() const;  // the mixer's scratch buffers, in allocation order (empty: none)
    void debug_set_len(int slot, int n);  // tests only: a length without a pass (the layout test's digests and rollbacks)
    // tests only (N35 P7, tests/test_q35_attention.py): one qwen3_5_moe attention layer on given stream rows x
    // [S, hidden] fp16, written at positions start .. start + S - 1 of a slot; the code forward() runs for the layer
    struct AttentionRows { std::vector<uint16_t> att, y, x; };  // gated attention [S, heads * head_dim], o's output, x + y
    AttentionRows debug_attention(int layer, int slot, int start, const std::vector<uint16_t>& x);
    // N35 P9, tests only, qwen3_5_moe only (tests/test_q35_moe.py: the block on given rows; any other family is refused
    // here, its MoE block is tested through forward): one
    // layer's MoE block on rows [S, H] fp16, as forward runs it (moe_block, the batched pass from moe_batch_min_
    // rows), flushed and joined. ids / w [S, k]: the routing, for S <= MOE_ROWS (one sub-chunk); y [S, H] fp16.
    // Batched calls come as whole passes (the first MoE layer, then the others in order); any other order is refused.
    struct MoeDebug { std::vector<int32_t> ids; std::vector<float> w; std::vector<uint16_t> y; };
    MoeDebug debug_moe_layer(int layer, const std::vector<uint16_t>& rows, int S);
    // the per-expert cache: routed experts served from it, one-row picks, uploads (the release log's three)
    void ne1_counters(long long out[3]) const { out[0] = ne1_hits_; out[1] = ne1_picks_; out[2] = ne1_uploads_; }
    // the sizes passed to the allocators (the VRAM model's `experts` group: the cache, its table, the six row
    // buffers; empty without the cache) and the pinned host blocks of the CPU experts, all layers
    const std::vector<size_t>& expert_alloc_bytes() const { return ne1_alloc_; }
    size_t host_expert_bytes() const { return cpu_pinned_bytes_; }
    uint64_t expert_block_fnv(int layer) const;  // FNV-1a 64 of a layer's host block, its E experts as held

    // Appends tokens to a slot in chunks of `chunk` rows; returns the fp32 logits of the last token.
    // chunk <= 16 uses only the row-wise kernels (bit-exact with the Python oracle's chunk=16 prefill).
    // align: pieces cut at the context's absolute multiples of chunk (the C API's reuse rule) instead of from the first id
    std::vector<float> prefill(int slot, const std::vector<int32_t>& ids, int chunk = 512, bool align = false);
    // The same prefill, returning only argmax(logits of the last token) computed on the device (ties -> lowest index,
    // NaN never selected): a 4-byte copy instead of the full-vocabulary logits (greedy time to first token).
    int32_t prefill_greedy(int slot, const std::vector<int32_t>& ids, int chunk = 512, bool align = false);
    // The same prefill without any vocabulary projection (KV rows only; e.g. a prompt piece followed by more rows).
    void prefill_kv(int slot, const std::vector<int32_t>& ids, int chunk = 512, bool align = false);
    // N5 G410: a prefill (prefill / prefill_greedy) stops before its next group of pieces once *stop is true, or once
    // stop_after groups ran (a test knob; -1: off). It then returns with seq_len at the rows done (whole groups) and
    // no logits read (prefill: empty, prefill_greedy: -1); prefill_stopped() says so until the next prefill.
    // N35 stage 6 P4: inside a batched group the flag is also read after each MoE layer, on the host right after that
    // layer's routing sync (no sync added); a stop there returns the slot to the group's start (the length not
    // advanced, the recurrent state loaded back: state_load's copy, one sync on that path only) and the group
    // publishes nothing; prefill_stop_layer() is then the layers the group had run (0: stopped between groups). The
    // group-start state is this call's grid snapshot at that position, else a copy queued before the group into one
    // pinned block of state_bytes() (cancel_ckpt_, allocated at load, 0 device bytes). TEST ONLY (CARTHAGE_TEST_FAULT):
    // stop_in_group:L, the stop set_stop_after(n) asks for is taken after L layers of group n + 1 instead of before it;
    // stop_no_restore, the group-start state not loaded back; stop_knob_only, the flag not read inside a group (the
    // mutants).
    void set_stop(const std::atomic<bool>* stop) { stop_ = stop; }
    void set_stop_after(int groups) { stop_after_ = groups; }
    bool prefill_stopped() const { return prefill_stopped_; }
    int prefill_stop_layer() const { return stop_layer_; }
    // One pass over rows of several slots: batch = [(slot, tokens)], each slot once, tokens appended at the
    // slot's current length. Returns fp32 logits [total rows, vocab] (decode / speculative verification).
    std::vector<float> step(const std::vector<std::pair<int, std::vector<int32_t>>>& batch);
    int decode_greedy(int slot, int32_t token);  // step one token, return argmax (on device, no logits copy)
    // step one token and write its fp32 logits into out (resized once, then reused: the sampled-decode path)
    void decode_logits(int slot, int32_t token, std::vector<float>& out);
    // speculative verification: tokens [last, d0..dK-1] in one pass (<= 16 rows) -> argmax after each row (on the
    // device; only the ids are copied). Advances the slot by toks.size(); the caller rolls back rejected positions.
    std::vector<int32_t> verify_greedy(int slot, const std::vector<int32_t>& toks);
    // N5 G162: verifier launch statistics since construction, in this order: max_verify_rows (the most rows one
    // verify pass submitted), graph_verify_passes, eager_verify_passes. A pass counts once its launch call returned
    // (submitted, not completed: no synchronization added); graph capture (warm-up) never counts. Plain counters:
    // an engine is driven by one host thread.
    void verify_stats(uint64_t out[3]) const {
        out[0] = max_verify_rows_; out[1] = graph_verify_passes_; out[2] = eager_verify_passes_;
    }
    // serving decode: one token for each (slot, token) pair in one pass; device argmax, returns one id per row
    std::vector<int32_t> step_greedy(const std::vector<std::pair<int, int32_t>>& batch);
    // G1 (gate v3, CARTHAGE_GATE_DIGEST=1 only): fold the last pass's fp16 logits of R rows into h (native/digest.h)
    uint64_t logits_digest(int R, uint64_t h);
    // the whole KV cache (every layer's keys and values and their KV8 scales, zero at load) folded into h: tests of byte_identical paths
    uint64_t kv_digest(uint64_t h);

    bool use_graphs = true;
    // Captures the one-row decode graph now (no kernel runs, no state changes) so the first request does not pay for
    // capture and instantiation. Respects use_graphs / dump; a no-op for MoE models.
    void warm_decode_graph();
    void warm_rows_graphs(int rows);  // N5 G6: the 2..min(rows, GRAPH_MAX_ROWS)-row verify graphs, before a request
    // N5 H28: the launch plan of one S-row pass (long_ctx: O19 / AS1's long-context class, S == 1 only), as JSON: forward
    // captured into a graph (nothing runs), every kernel node read back. A dedicated engine (the CLI's plan command).
    std::string launch_plan(int S, bool long_ctx);
    // N5 E52 (X-DET layer trace): while on, every debug_half point of an eager prefill pass (prefill_rows) is hashed on
    // the GPU in stream order (xdet_hash_kernel), without changing the path: stage_debug_ stays off, nothing syncs, and
    // graph passes (decode / verify) never record. xdet_begin(cap) clears the trace (cap marks; later ones are dropped and
    // counted); xdet_end() returns (layer, stage, hash) per mark and stops.
    void xdet_begin(int cap);
    std::vector<std::tuple<int, std::string, uint64_t>> xdet_end(int* dropped = nullptr);
    // the marks recorded so far (layer, stage): a reader sizes its buffers before xdet_end consumes the trace
    const std::vector<std::pair<int, const char*>>& xdet_marks() const { return xdet_marks_; }
    FILE* dump = nullptr;  // debug: hidden state [S, hidden] fp16 before every layer and after the last one
    size_t weight_bytes() const { return blob_bytes_; }
    void report_stream(FILE* f);  // profiling: when the expert stream started / ended relative to the pass
    size_t vram_bytes() const;
    // N5 G360: size the NE1 expert cache of an engine created with expert_gpu_mb < 0 ("auto") to what a device cap
    // leaves: the most blocks whose allocation, in the driver's whole granules, keeps the device at or below cap_mib
    // (native/expert_fit.h, G621 b). Before the first pass; a no-op once fitted, on a dense model or when NE1 is off.
    // Returns the cache's blocks.
    long long expert_fit(double cap_mib);
    // N5 G380 b: the KV / expert-cache boundary (kv_reserve). out: elastic layout (0 / 1), the KV stride in
    // positions, the cache's usable blocks, growths, shrinks, the resident blocks the growths evicted
    void kv_state(long long out[6]) const;

  private:
    // step 5.2b-2: RMSNorm + activation quantisation fused into one launch (bit-identical); CARTHAGE_FUSE_NQ=0 disables
    bool fuse_nq_ = env_flag("CARTHAGE_FUSE_NQ", true);
    // step 5.2c F2 small-op fusions (bit-identical, tested in native/test_gemv_ref.cu): a = silu_mul + quantise,
    // b = residual add + the next norm + quantise, c = per-head q / k norm + RoPE. CARTHAGE_F2 = letters to enable
    // (default "abc"; "0" none) - diagnostic attribution only
    const char* f2_ = [] { const char* e = std::getenv("CARTHAGE_F2"); return e ? e : "abc"; }();
    bool f2a_ = strchr(f2_, 'a'), f2b_ = strchr(f2_, 'b'), f2c_ = strchr(f2_, 'c');
    // step 5.2c PA1: prefill passes (> 16 rows, no sliding window) run attention with row tiles - each K / V row loaded
    // once per tile, per-row arithmetic unchanged (bit-identical, native/test_prefill_attn.cu); CARTHAGE_PA1=0 disables
    bool pa1_ = env_flag("CARTHAGE_PA1", true);
    // PA2 (kernels/carthage_prefill_flash.cu): tiled causal prefill attention for single-slot prompt chunks; tier 2
    // (different FP32 association from PA1, position-determined). Default since 2026-10-25: x1.14 .. x2.60 prefill
    // at 128 .. 4,096 tokens, quality deltas inside every gate (reports/CLAUDE_PREFILL_TTFT_PROFILE.md); =0 -> PA1
    bool pa2_ = env_flag("CARTHAGE_PA2", true);
    bool rows_contiguous_ = false;  // stage_rows: every row is one slot at consecutive positions (prefill chunks)
    // AS1 (kernels/carthage_attention.cu): one-row decode attention + o-proj quantiser with each head split over
    // AS1_PARTS blocks at positions >= long_min_pos_ (the long_rows_ graph class); byte-identical to the default kernel
    // (native/test_as1_ref.cu), more blocks on the 14 SMs. Default since 2026-10-25: paired decode x1.0145 / x1.0291 /
    // x1.0426 at context 1,024 / 2,048 / 4,096 (P = 2; P = 4 measured equal at 4K and lower at 1K); =0 disables.
    static constexpr int AS1_PARTS = 2;
    bool as1_ = env_flag("CARTHAGE_AS1", true);
    float* as1_scr_ = nullptr;
    int* as1_cnt_ = nullptr;
    // KV8 (kernels/carthage_kv8.cu): INT8 KV cache with one fp16 scale per 32 stored values of a (slot, kv head,
    // position) row (KV8_GROUP) for K and for V;
    // halves the cache bytes read per decoded token at long context. Tier 2, opt-in CARTHAGE_KV8=1; needs KV1, dense
    // attention without sliding windows, head_dim 64 / 128 and O19 off (refused at load otherwise).
    bool kv8_ = env_flag("CARTHAGE_KV8", false);
    // KV8V (CARTHAGE_KV8V=1, tier 2): only V is INT8, K stays fp16 (no K scales). Rounding K and V together cost GSM8K
    // points, either alone did not (reports/CLAUDE_DECODE_PROFILE.md section 4.5). At load it sets kv8_ too, so every
    // KV8 path is taken with k8 = !kv8v_. CARTHAGE_KV8V=auto (the Qwen3-0.6B artifacts' configuration) resolves at load:
    // KV8V when max_len >= KV8V_AUTO_MIN_LEN and the model supports the INT8 cache, else FP16 (section 4.14).
    static constexpr int KV8V_AUTO_MIN_LEN = 2048;
    int kv8v_mode_ = [] {  // 0 off, 1 on, 2 auto
        const char* e = std::getenv("CARTHAGE_KV8V");
        if (e && !std::strcmp(e, "auto")) return 2;
        return env_flag("CARTHAGE_KV8V", false) ? 1 : 0;
    }();
    bool kv8v_ = kv8v_mode_ == 1;
    std::vector<__half*> ks_, vs_;  // KV8 scales per layer: [NS, KVH, L]
    // KV8 simulation (research, CARTHAGE_KV8_SIM = 0 / k / v / kv): the FP16 cache with the new K and / or V rows rounded
    // through KV8's quantiser in place (launch_kv8_sim) - attributes KV8's quality loss to K or V. Needs KV1, KV8 off.
    int kv8_sim_ = [] {
        const char* e = std::getenv("CARTHAGE_KV8_SIM");
        if (!e || !*e || !std::strcmp(e, "0")) return 0;
        if (!std::strcmp(e, "k")) return 1;
        if (!std::strcmp(e, "v")) return 2;
        if (!std::strcmp(e, "kv")) return 3;
        throw std::runtime_error(std::string("CARTHAGE_KV8_SIM='") + e + "': expected 0, k, v or kv");
    }();
    // DT1 (kernels/carthage_decode_tiled.cu): the one-row KV8 decode reader - tiled GQA attention + o-proj quantiser,
    // one block per (KV head, part): dt1_parts_short_ parts below long_min_pos_, dt1_parts_long_ from it (the long_rows_
    // graph class). Set at load: short = max(1, SMs / (2 KVH)) (one part = no merge; a short context is latency-bound),
    // long = one wave, resident blocks per SM * SMs / KVH <= 32 (GTX 1650, Qwen3-0.6B: 1 and 3; test_dt1_ref bench).
    // Tier 2 like KV8 itself; active whenever kv8_ is set (KV8 or KV8V, so the shipped 0.6B with KV8V=auto runs it)
    // and, with CARTHAGE_DT1F (auto since r2), on the FP16 cache; =0 -> decode_attention_kv8_quant (N5 G58).
    int dt1_parts_short_ = 1, dt1_parts_long_ = 8;
    // N5 A14, the FP16 (DT1F) short class below long_min_pos_: dt1_gb_short_ query heads per block of the one-row launch
    // (0 = the whole GQA group; every value is byte-identical), at most dt1f_parts_short_ parts, one per dt1f_tpp_short_
    // KV tiles of the row's own position (0 = always dt1f_parts_short_). DT1R rows use the same part rule (whole
    // groups), so speculation stays exact. Set at load (engine_load.cu kDt1fShort: measured per GPU and shape).
    int dt1_gb_short_ = 0, dt1f_parts_short_ = 1, dt1f_tpp_short_ = 0;
    bool dt1_ = env_flag("CARTHAGE_DT1", true);
    // N5 A1 / A2: DT1 / DT1R on the FP16 KV1 cache too (K8 = V8 = false): every one-row decode and 2 - DT1R_MAX_ROWS
    // decode rows, ahead of the FP16 chain so verify rows stay bit-identical to plain decode. Tier 2 (reassociation vs
    // kv1_quant / AS1). Unset = auto (stage 2, release r2): resolved at load, on only where its launch is measured and
    // its gates ran (engine_load.cu kDt1fShort); =1 forces it on any model; =0 restores r1's chain (the rollback flag).
    // Needs CARTHAGE_DT1 (default on).
    bool dt1f_auto_ = !std::getenv("CARTHAGE_DT1F") || !*std::getenv("CARTHAGE_DT1F");
    bool dt1f_ = env_flag("CARTHAGE_DT1F", true);
    float* dt1_scr_ = nullptr;
    int* dt1_cnt_ = nullptr;
    // O19 (results/step5/PREREG_O19.md): long-context single-row decode attention (split parts + merge; NOT
    // byte-identical) at positions >= long_min_pos_; opt-in (CARTHAGE_O19=1). long_rows_ is set by stage_rows.
    // N5 G168: the position from which a one-row decode runs the long-context class (and DT1R rows their long part
    // count): on the FP16 DT1F path the G196 rule's switch (native/dt1_rule.h, set at load), else 1,024;
    // CARTHAGE_LONG_MIN_POS=N sets it (the crossover A/B; 1024 is r2's switch).
    int long_min_pos_ = long_min_pos_env();  // 0 = auto: engine_load sets it (native/dt1_parts.h, shared with the 7B)
    bool o19_ = env_flag("CARTHAGE_O19", false);
    bool long_rows_ = false;
    float* o19_part_ = nullptr;
    bool x5_vatt_ = env_flag("CARTHAGE_X5_VATT", false);  // research/x5: verify attention over (KV head, stream, pairs)
    float* x5_part_ = nullptr;
    // O20 (results/step5/PREREG_O20.md): long-context MLA decode attention (DeepSeek-V2-Lite shape), positions >= 1,024
    // (long_rows_); opt-in CARTHAGE_O20=1, NOT byte-identical; scratch allocated last, only when on
    bool o20_ = env_flag("CARTHAGE_O20", false);
    float* o20_scratch_ = nullptr;
    // KV1 (2026-10-15): the dense KV cache stores each row permuted so a lane's dims are contiguous (one vector load per
    // row in attention); same values and arithmetic (bit-identical, native/test_kv1_ref.cu); CARTHAGE_KV1=0 disables.
    // Every writer (rope_kv*) and reader (decode / prefill attention) of kc_ / vc_ in forward() follows this flag.
    bool kv1_ = env_flag("CARTHAGE_KV1", true);
    // NQ1 (2026-10-15): add + RMSNorm + quantise with registers / shared memory instead of global re-reads (bit-identical,
    // native/test_nq1_ref.cu); CARTHAGE_NQ1=0 disables
    bool nq1_ = env_flag("CARTHAGE_NQ1", true);
    // U06d (results/step5/PREREG_U06D.md, 2026-10-18): byte-identical latency cuts (native/test_u06d_ref.cu).
    // -5 CARTHAGE_NQ_ILV: NQ1 with each warp's chunk quantisations interleaved (needs nq1_);
    // -1 CARTHAGE_ATT_QFUSE: single-row decode attention + o_proj's activation quantiser in one launch (D 128)
    // U06d ADOPTED 2026-10-18 (PREREG_U06D, quiet re-run): -5 x1.0025 CI [1.0019, 1.0029], -1 x1.0115 CI [1.0113, 1.0126]
    // on the 0.6B, tokens identical every trial -> default ON (bit-identical by construction); =0 disables each.
    // -6 ROPE_EARLY was x0.9999 (no gain) and is removed.
    bool nq_ilv_ = env_flag("CARTHAGE_NQ_ILV", true);
    bool att_qfuse_ = [] {  // off under CARTHAGE_QUANT=row (the per-row quantiser A/B: the fused one is the warp path)
        const char* qm = std::getenv("CARTHAGE_QUANT");
        return env_flag("CARTHAGE_ATT_QFUSE", true) && !(qm && !strcmp(qm, "row"));
    }();
    // U06e (results/step5/PREREG_U06E.md, 2026-10-18): byte-identical, OPT-IN (native/test_u06d_ref.cu).
    // -3 CARTHAGE_PAIR_SILUFUSE=1: silu_mul_quant folded into the gate + up pair GEMV (M == 1); the down GEMV reads
    //    qa2_ / qxs2_ / qasum2_ (allocated LAST and only when on: the default allocation trace is unchanged). A/B on the
    //    0.6B x1.0036 CI [1.0034, 1.0040], tokens identical -> a SERVING CONFIG of qwen3-0.6b-native (O19 was never
    //    gated for the 3B and DT1F supersedes it, N5 G61), not a default (its extra buffers are outside the gate's fusion declarations). -2 ROPEFUSE was x0.935: removed.
    bool pair_silufuse_ = env_flag("CARTHAGE_PAIR_SILUFUSE", false);
    // ORF1: O-projection + residual add + post-attention RMSNorm/quantise. Opt-in; part of the accepted 0.6B
    // configuration (runtime/production_config.py, N5 G59); supported only by the one-row W4/N=1024 launcher.
    bool o_resfuse_ = env_flag("CARTHAGE_O_RESFUSE", false);
    // DRF1: down projection + residual add + the next layer's input norm/quantise (or final norm on the last layer).
    bool d_resfuse_ = env_flag("CARTHAGE_D_RESFUSE", false);
    int* resfuse_cnt_ = nullptr;
    // TRW1: q/k/v GEMV + the attention cache writer (per-head norm, RoPE, KV1 / KV8 / KV8V row) in one launch,
    // byte-identical (native/test_trw1_ref.cu). trw_cnt_: H + 2 KVH self-resetting per-head tickets.
    bool trw1_ = env_flag("CARTHAGE_TRW1", false);
    int* trw_cnt_ = nullptr;
    // HA1: exact W4 head GEMV + argmax. Opt-in until byte-identity, sanitizer and paired latency gates pass.
    bool head_argmax_ = env_flag("CARTHAGE_HEAD_ARGMAX", false);
    // set by forward(): the last pass's argmax_ was written by the fused head (callers skip launch_argmax only then)
    bool head_argmax_ran_ = false;
    uint64_t max_verify_rows_ = 0, graph_verify_passes_ = 0, eager_verify_passes_ = 0;  // G162 (verify_stats)
    unsigned warned_fallbacks_ = 0;  // forward(): bit per requested fusion already reported as refused
    // MoE host routing scratch (moe_block / cpu_experts), reused across layers and tokens instead of reallocated
    std::vector<int> moe_uni_, moe_mexp_, moe_prow_, moe_pwidx_, cx_uni_;
    std::vector<float> cx_hf_, cx_wts_;
    std::vector<const W4Cpu*> cx_ex_;
    std::vector<const float*> cx_yg_;
    std::vector<int64_t> cx_rows_, cx_off_;
    // PH1: non-final prefill chunks only contribute KV rows; their vocabulary logits are dead.  =0 is the A/B
    // escape hatch for exactness/performance comparison with the historical behavior.
    bool prefill_skip_intermediate_head_ = env_flag("CARTHAGE_PREFILL_SKIP_INTERMEDIATE_HEAD", true);
    int* head_argmax_cnt_ = nullptr;
    int32_t *qa2_ = nullptr, *qasum2_ = nullptr;
    float* qxs2_ = nullptr;
    int* silu_cnt_ = nullptr;
    Config cfg_;
    void release();  // frees every device / pinned resource (destructor, or a constructor that throws)
    int n_slots_, max_len_, max_rows_;
    std::vector<int> lens_;
    // N35 P11, engines with recurrent state only (else empty): the slots of the pass stage_rows last staged, and the
    // slots a pass that threw midway left with their state ahead of lens_ (forward's Torn), or a zeroing that threw
    // midway (dn_zero sets it on entry, clears it once every memset is issued)
    std::vector<char> pass_slots_, torn_;
    // N35 stage 6 P2 (GridSnap): per slot, the generation and K / V epoch, the leading rows written as whole grid cells
    // by prefill pieces (cold_), and the prompt ids at their positions (tok_, written by prefill_rows)
    std::vector<uint64_t> gen_, kv_epoch_;
    std::vector<int> cold_;
    std::vector<std::vector<int32_t>> tok_;
    void new_sequence(int slot) { ++gen_[slot]; ++kv_epoch_[slot]; cold_[slot] = 0; }
    // the staging: 2g whole cudaMallocHost blocks (g = pieces per group): a group takes at most g, and the blocks still
    // owned when it is planned are at most the previous group's g, since every MoE layer's routing sync of a group
    // completes the copies queued before it. A block is owned (snap_busy_) from its first copy until the host has
    // taken it; snap_rec_: its event is recorded after its copies (until then only a stream sync orders them);
    // snap_of_[piece]: its block in the pass forward runs, or -1; snap_pend_: the snapshots copied, not yet taken from
    // staging, in position order
    bool grid_snaps_on_ = false;
    std::vector<char*> snap_stage_;
    std::vector<cudaEvent_t> snap_ev_;
    std::vector<char> snap_busy_, snap_rec_;
    std::vector<int> snap_of_;
    struct SnapPend {
        int block, slot, pos, grid;
        uint64_t gen, kv_epoch, call;
        std::vector<int32_t> ids;  // rows [0, pos), kept at the group's commit (the slot may be reset before it is taken)
    };
    uint64_t snap_call_ = 0;  // prefill calls so far (SnapPend / GridSnap::call)
    std::vector<SnapPend> snap_pend_;
    void snap_settle(bool wait);  // take the pending snapshots whose copies ended (wait: all of them, counted)
    void snap_discard();  // a failed / stopped call: its own copies ended (a stream sync if an event is missing), its
                          // records and blocks dropped; earlier calls' staged snapshots stay owned
    struct SnapRequest;              // prefill / prefill_greedy: a throw after prefill_rows discards the request's
    void snap_discard_unless_kept();  // snapshots (Codex round 3 item 1)
    std::vector<size_t> snap_off_;  // per layer: its S's offset in the block (state_save's order)
    int snap_slot_ = 0, snap_last_dn_ = -1;  // the pass's slot; the last DeltaNet layer (the event follows its copies)
    long long snap_waits_ = 0;
    std::vector<GridSnap> grid_snaps_;
    void snap_copy(int piece, int layer);  // that piece's S and window of the layer into its staging, queued
    // weights
    void* arena_ = nullptr;
    size_t blob_bytes_ = 0;
    Linear lm_head_, embed_;
    const __half *final_norm_ = nullptr, *rope_cos_ = nullptr, *rope_sin_ = nullptr;
    // N5 P5 (the .cbin feature f32_norms): every RMSNorm gain, router row, gate row and RoPE table of the file is fp32
    // behind the pointers above and in LayerW; read only through engine_internal.h's launch_*_w / *_f32 launchers
    bool f32w_ = false;
    const __half* final_norm_b_ = nullptr;  // GPT-NeoX final LayerNorm shift
    int rope_len_ = 0;
    __half *rope_ext_cos_ = nullptr, *rope_ext_sin_ = nullptr;  // N1: a CARTHAGE_ROPE_TABLE sidecar's max_len rows
    std::vector<LayerW> layers_;
    // KV cache: per layer [NS, KVH, L, D]
    std::vector<__half*> kc_, vc_;        // indexed by layer; nullptr on a layer without a cache (DeltaNet)
    size_t kc_bytes_ = 0, vc_bytes_ = 0;  // one layer's allocation
    int kv_layers_ = 0;                   // layers that hold a cache (every layer but the DeltaNet ones)
    bool has_kv(size_t layer) const { return layers_[layer].mixer == Mixer::Attention; }
    // N35 P6: the Gated DeltaNet layers' recurrent state, fp32, indexed by layer (nullptr on attention layers):
    // S [NS, value heads, key dim, value dim] and the conv's last dn_conv - 1 input columns [NS, qkv, dn_conv - 1].
    // Zero = an empty sequence. reset / rollback(slot, 0) zero a slot's; kv_digest folds every byte in.
    std::vector<float*> dn_s_, dn_win_;
    size_t dn_s_bytes_ = 0, dn_win_bytes_ = 0;  // one layer's allocation (all slots)
    int dn_layers_ = 0;
    bool q35_ = false;  // model_type qwen3_5_moe, loaded under CARTHAGE_Q35_LAYOUT (engine_load.cu)
    void dn_zero(int slot);
    uint64_t dn_digest(uint64_t h);  // kv_digest's tail
    std::pair<float*, size_t> dn_span(int layer, int slot, bool window) const;  // a slot's floats in a layer's buffer
    // the one copy of state_save / state_load / dn_get / dn_set: layer < 0 every buffer of the slot in block order,
    // else that layer's S (window = false) or conv window alone; to dst or from src (exactly one given); one sync, or
    // none with sync = false (stage 6 P2's grid snapshots: queued in the pass, ordered by an event)
    void dn_copy(int slot, int layer, bool window, void* dst, const void* src, bool sync = true);
    // P8: the Gated DeltaNet mixer of layer li on the pass's S rows: h_ (normed) -> y_, the rows' slots (slot_) advanced
    void dn_mixer(const LayerW& L, int li, int S);
    // its scratch, [max_rows, ...]: qkv projection, q | k | v after the conv, z projection, the gates, S^T q, the gated
    // norm's output (tools/carthage_cost/moe.py allocations, group dn_scratch: the same order)
    __half *dn_pre_ = nullptr, *dn_z_ = nullptr, *dn_o_ = nullptr;
    float *dn_c_ = nullptr, *dn_beta_ = nullptr, *dn_decay_ = nullptr, *dn_out_ = nullptr;
    void gated_attention(int li, int S);  // P7: attention with the output gate and the partial rotary, x_ += o(att)
    bool qkv(const LayerW& L, int S);     // q, k, v on the staged quantisation: TRI1 (true), else pair / single launches
    // N5 G380 b, the elastic boundary (MoE with the fitted adaptive NE1 cache, fp16 KV, one slot): expert_fit moves
    // the KV into one slab shared with the cache. The KV sits at the bottom with a stride of kv_cap_ positions (a
    // multiple of kv_step_, never above max_len_), kc_ / vc_ are views into it; the cache's blocks are counted from
    // the slab's top, and the blocks below ne1_floor_ are the ones the KV covers at this cap. kv_reserve(n) runs
    // before a pass writes position n - 1: it grows the cap (evicting the covered blocks, then moving the live rows
    // to the new stride, a byte copy) and, at the start of a request only, shrinks it. Every kernel reads the stride
    // from kv_cap_ (= max_len_ in the fixed layout) and the tokens do not depend on the cache's content (NE1), so
    // both layouts give the same bytes.
    int kv_cap_ = 0;
    uint8_t* kv_slab_ = nullptr;
    size_t kv_slab_bytes_ = 0, kv_off0_ = 0;  // block 0's offset in the slab
    int kv_step_ = 0;
    int kv_top_ = 0;   // rows [0, kv_top_) of the slot may have been written under this cap
    int ne1_floor_ = 0;
    bool kv_dead_ = false;  // a resize failed half way: the rows are lost
    long long kv_grows_ = 0, kv_shrinks_ = 0, kv_evicted_ = 0;
    double kv_ms_ = 0;
    size_t kv_pos_bytes() const { return (size_t)kv_layers_ * 2 * cfg_.kv_heads * cfg_.head_dim * 2; }  // one position, every buffer
    int ne1_floor_for(int cap) const;
    int kv_step() const;                    // the elastic KV's step in positions (CARTHAGE_KV_STEP, else 1,024)
    bool kv_slab_scope() const;             // the slab's scope, whatever the cache's size
    bool kv_slab_eligible(long long nblk) const;  // the scope, and a cache of nblk blocks in [1, every expert)
    long long alloc_gran_ = 0;              // cudaMalloc's granularity, measured at load for the automatic fit (G621 b)
    bool kv_slab_fit(long long nblk);       // false: the fixed layout stays (the caller fits the cache as before)
    void kv_place();                        // kc_ / vc_ at kv_cap_
    void kv_resize(int cap, int live);
    void kv_reserve(long long need, bool request_start);
    // activations
    __half *x_ = nullptr, *h_ = nullptr, *qp_ = nullptr, *kp_ = nullptr, *vp_ = nullptr, *q_ = nullptr,
           *att_ = nullptr, *g_ = nullptr, *u_ = nullptr, *m_ = nullptr, *y_ = nullptr, *logits_ = nullptr;
    int32_t *qa_ = nullptr, *qasum_ = nullptr, *ids_ = nullptr, *argmax_ = nullptr;
    float* qxs_ = nullptr;
    int64_t *slot_ = nullptr, *pos_ = nullptr;  // views into rows_dev_ (as is ids_)
    int64_t* rows_dev_ = nullptr;               // device [3][max_rows] 8-byte rows mirroring host_rows_
    int64_t* host_rows_ = nullptr;  // pinned staging: [3][max_rows] (ids as int64, slot, pos)
    // E2: embedding table in host RAM (untied W8 tables; CARTHAGE_EMBED_HOST=1): each pass gathers its tokens'
    // columns ([K/4, S] int32 codes, [K/g, S] fp16 scales) and runs the same kernel on them (V = S, ids 0..S-1)
    bool embed_host_ = false;
    std::vector<int32_t> emb_qw_host_;
    std::vector<uint16_t> emb_sc_host_;
    int32_t *emb_qw_dev_ = nullptr, *emb_iota_ = nullptr, *emb_qw_stage_ = nullptr;
    __half* emb_sc_dev_ = nullptr;
    uint16_t* emb_sc_stage_ = nullptr;
    int32_t* host_argmax_ = nullptr;
    __half* host_logits_ = nullptr;  // pinned [16][vocab] fp16: logits_to_host copies here (no pageable D2H)
    float* am_pv_ = nullptr;  // per-engine argmax scratch (two-stage reduction)
    int* am_pi_ = nullptr;
    __half *mqa_ = nullptr, *mq_ = nullptr, *mkv_ = nullptr, *mc_ = nullptr;  // MLA activations
    // MoE
    uint8_t* expert_buf_ = nullptr;                                  // GPU layers' experts, slot format
    std::vector<void*> cpu_pinned_;                                  // CPU layers' experts (pinned CPU layout)
    size_t cpu_pinned_bytes_ = 0;                                    // their bytes (2 MiB multiples per layer)
    uint8_t* expert_block(size_t bytes);                             // one layer's block: aligned, faulted in, pinned
    size_t expert_raw_bytes_ = 0;                                    // one expert in the CPU layout
    size_t raw_off_[9] = {};                                         // gate/up/down w, s, o inside it
    bool moe_sym_ = false;                                           // offsets not stored (= -8 * scale)
    int moe_batch_min_ = 48;                                         // rows from which prompts take the GPU path
    cudaStream_t cst_ = nullptr;                                     // expert streaming
    // streaming ring (prompt path): CPU-layer experts are copied in execution order, continuously across layers, into
    // ring_n_ slots; each layer consumes its experts in order (untouched ones just release their slot)
    int ring_n_ = 32;
    uint8_t* ring_raw_ = nullptr;
    std::vector<cudaEvent_t> ring_ready_, ring_free_;
    std::vector<std::pair<int, int>> jobs_;  // (layer, expert) in execution order for the current pass
    size_t next_issue_ = 0, next_consume_ = 0;
    int dbg_next_ = -1;                     // debug_moe_layer: the layer an open batched pass takes next (-1: none)
    uint8_t* stage_slot_[2] = {};           // slot-format conversion targets (alternating)
    void ring_start();                      // plan and start this pass's expert stream (S >= moe_batch_min_)
    void ring_issue();                      // issue copies while ring slots are free
    int layer_index(const LayerW& L) const;
    int *brow_ = nullptr, *host_brow_ = nullptr;
    float *bw_ = nullptr, *host_bw_ = nullptr;
    __half *bh_ = nullptr, *bexp_y_ = nullptr;
    void moe_block_batch(const LayerW& L, const __half* const* hs, int n, int S);  // n pieces' rows (S: outside a group)
    // G366 d: up to share_ batched prefill pieces of one request run layer by layer on ONE expert stream (forward's
    // group). Each piece owns the buffers that live across a piece switch; pc_[0] is the engine's own set, the others
    // are allocated at load. use_piece(p) points the members at piece p's. byte_identical to separate passes.
    struct Piece {
        __half *x, *h, *y;
        float* moe_out;
        int* brow;
        float* bw;
        int64_t* rows;
        int32_t* emb_qw;
        __half* emb_sc;
        int S;
        bool contiguous, long_rows, pending;  // pending: forward's fused residual add (y into x) not yet launched
    };
    std::vector<Piece> pc_;
    std::vector<std::vector<int>> pstart_;  // per piece: its bucket offsets per expert in the current layer
    std::vector<const __half*> grp_h_;      // per piece: the current layer's expert input
    int share_ = 3;   // pieces per group (CARTHAGE_MOE_SHARE; 1 = every pass streams alone): plans/2026-11-14_g366d
    int grp_n_ = 0;   // pieces of the group forward() is running (0: a plain pass)
    long long moe_passes_ = 0, moe_streams_ = 0;  // batched prefill passes and the expert streams they ran on
    void use_piece(int p);
    void run_expert(const uint8_t* slot, const int* rows, const float* w, int n, const __half* h);
    void shared_expert(const LayerW& L, const __half* h, __half* y, int M);
    // MOE1: the same work split in two - compute (into moe_y16_ / bexp_y_, sg_) and the add into y
    void shared_expert_compute(const LayerW& L, const __half* h, int M);
    void shared_expert_add(const LayerW& L, __half* y, int M);
    float *probs_ = nullptr, *rw_ = nullptr, *moe_y_ = nullptr, *moe_out_ = nullptr, *sg_ = nullptr;
    int *ridx_ = nullptr, *meta_ = nullptr;
    __half *moe_h_ = nullptr, *moe_y16_ = nullptr, *sh_g_ = nullptr, *sh_u_ = nullptr, *sh_m_ = nullptr;
    int32_t *mqa2_ = nullptr, *mqasum2_ = nullptr;
    float* mqxs2_ = nullptr;
    int* host_meta_ = nullptr;
    float *host_rw_ = nullptr, *host_moe_ = nullptr;
    int* host_ridx_ = nullptr;
    void moe_block(const LayerW& L, const __half* h, int S);
    // one GPT-NeoX layer on x_ (runtime/engine.py's gpt_neox branch, the same row-wise kernels): LayerNorm, biased
    // q/k/v, partial RoPE + cache write, per-row attention, o, then parallel x + attn + mlp(ln2(x)) or sequential
    void neox_layer(const LayerW& L, int li, int S, float scale);  // y_ = routed experts (+ shared expert) of h
    // HG1 (results/step5/PREREG_HG1.md): a one-row CPU-expert layer's experts run only after the next layer's head is
    // queued; the GPU waits for them in wait_flag on a mapped flag. hg1_flush() runs the pending job (and must precede
    // every host sync inside forward()); forward() flushes before it returns, so no job crosses a forward() call.
    void cpu_experts(const LayerW& L, int M);  // CPU branch of moe_block on host_h -> host_out (routing on the host)
    void hg1_flush();
    const LayerW* hg1_L_ = nullptr;
    int hg1_M_ = 0;
    unsigned *hg1_flag_ = nullptr, *hg1_flag_dev_ = nullptr;  // [0] flag, [1] timeout error word
    unsigned hg1_seq_ = 0;
    cudaEvent_t hg1_ev_ = nullptr;
    // NE1 (results/step5/PREREG_MOE6R.md, CARTHAGE_NE1=1): every MoE layer is a CPU layer (host copies of all
    // experts); a VRAM cache of (layer, expert) blocks in the CPU layout serves HG1 passes (one-row decode, and the
    // 2..16-row verify pass: N5 G356 c) through the exact NE1 kernels (kernels/carthage_ne1.cu) -> the output does
    // not depend on the placement. Only one-row passes drive the placement (ne1_plan), so it does not depend on drafts
    bool ne1_ = false;
    uint8_t* ne1_cache_ = nullptr;          // blocks of expert_raw_bytes_
    std::vector<size_t> ne1_alloc_;         // the bytes of ne1_setup's device allocations, the cache first
    int* ne1_tab_ = nullptr;                // device [layers][E] -> block or -1
    std::vector<int> ne1_tab_h_;            // host copy
    std::vector<int> ne1_layer_n_;          // resident experts per layer
    int8_t* ne1_a_ = nullptr;
    float *ne1_xs_ = nullptr, *ne1_as_ = nullptr, *ne1_g_ = nullptr, *ne1_u_ = nullptr, *ne1_y_ = nullptr;
    float* ne1_hy_ = nullptr;               // pinned [MOE_ROWS * k][H]: the resident experts' y of the pending rows
    long long ne1_rows_hits_ = 0, ne1_rows_picks_ = 0;  // 2..16-row passes: routed expert rows from the cache / all
    long long ne1_rows_bhits_ = 0, ne1_rows_blocks_ = 0;  // the same in distinct experts per layer call
    double ne1_rows_wait_ms_ = 0;                       // the CPU's wait for the GPU rows after its own experts
    cudaEvent_t ne1_ev_ = nullptr;          // after the D2H of ne1_hy_
    bool ne1_pending_ = false;
    long long ne1_hits_ = 0;                // routed experts served from the cache (reported at release)              // the pending HG1 job has GPU experts (wait ne1_ev_ before its combine)
    void ne1_setup();                       // parameters, tables, the small buffers: an empty cache
    // the cache of nblk blocks: placement, uploads (once, before any pass). slab: the blocks live there (G380 b),
    // filled from the top down to block floor
    void ne1_fit(long long nblk, uint8_t* slab = nullptr, int floor = 0);
    int ne1_static_n_ = 0;                  // the static cache's blocks (CARTHAGE_NE1_ADAPT=0)
    bool ne1_auto_ = false;                 // G360: the cache waits for expert_fit (budget "auto")
    // G359: the cache adapts to the session (CARTHAGE_NE1_ADAPT, on with NE1). Every one-row layer call counts its
    // routed experts; a non-resident one whose count exceeds the least used resident block's by ne1_margin_ replaces it
    // (upload queued on the compute stream after the layer's flag release); every ne1_half_life_ tokens the counts
    // halve. Deterministic in the token sequence; tools/moe_route_stats.py adaptive() is its replay. The output never
    // depends on the placement (byte_identical), only the speed does.
    bool ne1_adapt_ = false;
    int ne1_margin_ = 3;                    // = ceil(one upload / the time a hit saves) on this host (plan G359; H3)
    int ne1_half_life_ = 128;               // tokens (sweep: results/n32/g359/sweep.json)
    int ne1_routers_ = 0;                   // MoE layers: half_life tokens = half_life * routers one-row calls
    std::vector<uint32_t> ne1_cnt_;         // [layers][E] decayed picks
    std::vector<int> ne1_owner_;            // block -> layer * E + expert, or -1
    struct Ne1Promo { int id, old, block; };
    std::vector<Ne1Promo> ne1_promo_;       // the pending layer's replacements, planned before the flag release
    std::vector<int> ne1_cand_;
    long long ne1_calls_ = 0, ne1_picks_ = 0, ne1_uploads_ = 0;
    void ne1_plan(int li);                  // count this one-row call's picks (host_ridx_) and plan its replacements
    void ne1_apply();                       // queue the planned uploads and table updates
  public:
    // CARTHAGE_MOE_PROF: ms in [routing sync wait, CPU experts, -, calls, batched GPU-layer experts, batched streamed
    // (CPU-layer) experts incl. PCIe, batched shared experts]; the batched entries are timed with CUDA events (profiling
    // only: each adds a sync)
    FILE* route_dump = nullptr;  // if set: decode/verify-path MoE routing (top-k expert ids) is appended here
    double moe_prof_[8] = {};
    bool moe_prof_on_ = false;
    cudaEvent_t copy_t0_ = nullptr, copy_t1_ = nullptr, pass_t0_ = nullptr;  // profiling: expert stream span
  private:
    const __half *rope_cos_l_ = nullptr, *rope_sin_l_ = nullptr;  // sliding-window layers' RoPE (Gemma 3)
    float* logits32_ = nullptr;         // fp32 logits after logits_scaling / final soft-capping
    cudaStream_t st_ = nullptr;
    cudaEvent_t staged_ = nullptr;  // the last host->device copy out of host_rows_ has finished (reuse guard)
    std::map<int, cudaGraphExec_t> graphs_;  // rows-per-pass -> captured decode/verify graph (logits for all rows)
    std::map<int, bool> graph_head_argmax_;  // graph key -> whether its captured head wrote argmax_ (fused head)
    // Opt-in forensic trace (CARTHAGE_STAGE_DEBUG=path.jsonl). It synchronizes and copies each logical stage, so it is
    // strictly a correctness tool and automatically disables CUDA graphs. Normal execution pays only a null check.
    FILE* stage_debug_ = nullptr;
    // Debug/calibration only: exact A8 codes, scales and sums at selected MLP boundaries.
    // It is opened only by CARTHAGE_QUANT_DUMP (normally through the qdump CLI).
    FILE* quant_dump_ = nullptr;
    uint64_t stage_debug_seq_ = 0;
    uint64_t quant_dump_seq_ = 0;
    unsigned long long* xdet_dev_ = nullptr;  // N5 E52: debug-only trace buffer, xdet_cap_ entries (8 B each)
    int xdet_cap_ = 0, xdet_dropped_ = 0;
    bool xdet_prefill_ = false;  // set by prefill_rows around its eager forward passes while a trace is on
    std::vector<std::pair<int, const char*>> xdet_marks_;  // (layer, stage) per recorded hash, in launch order
    void xdet_mark(const char* stage, int layer, const __half* x, size_t n);

    void forward(int S, bool last_only, bool produce_logits = true);  // rows already staged in ids_/slot_/pos_
    void debug_half(const char* stage, int layer, const __half* x, size_t n);
    void debug_quant(const char* stage, uint32_t dump_stage, int layer, const int32_t* a, const float* xs,
                     const int32_t* asum, int S, int K);
    void linear(const Linear& L, const __half* x, __half* y, int S, bool rot);  // quantize + GEMV/GEMM
    void linear_q(const Linear& L, __half* y, int S);                   // on the already-quantized qa_/qxs_/qasum_
    void linear_q(const Linear& L, __half* y, int S, const int32_t* a, const float* xs, const int32_t* asum);  // U06d-3
    void quantize(const __half* x, int S, int K, bool rot);
    void stage_rows(const std::vector<int32_t>& ids, const std::vector<int64_t>& slots, const std::vector<int64_t>& pos);
    void run_rows(int S, bool last_only);  // graph replay (S <= 8, logits for all rows) or eager forward
    bool graph_eligible(int S, bool last_only) const;
    cudaGraphExec_t graph_for(int S);  // the captured graph of S rows (captures on first use)
    void greedy_argmax(int R);  // R rows' greedy tokens into argmax_ (skipped when the fused head wrote them)
    std::vector<float> logits_to_host(int R);
    void logits_to_host(int R, std::vector<float>& out);
    // prefill / _greedy / _kv; stoppable: the G410 check before each group (prefill and _greedy only); returns stopped
    bool prefill_rows(int slot, const std::vector<int32_t>& ids, int chunk, bool final_head, bool align,
                      bool stoppable = false);
    const std::atomic<bool>* stop_ = nullptr;
    int stop_after_ = -1;
    bool prefill_stopped_ = false;
    // N35 stage 6 P4: the pass forward runs may stop after a MoE layer (cancel_pass_), after the layer count
    // stop_at_layer_ (the test knob; 0: none); stopped_layers_ > 0: it did, after that many layers
    bool cancel_pass_ = false;
    int stop_at_layer_ = 0, stopped_layers_ = 0, stop_layer_ = 0;
    char* cancel_ckpt_ = nullptr;  // pinned host, state_bytes(): the group-start state when no grid snapshot holds it
    const void* group_start_state(int slot, int pos) const;  // this call's grid snapshot at pos, staged or taken
    int32_t argmax_to_host();  // argmax of the last single-row pass (fused head result, else launch_argmax)
};

}  // namespace carthage
