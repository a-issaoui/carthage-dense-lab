# TTFT-7B: cutting the 7B BPTS prefill (plan, 2026-11-12)

Added to the plan by the user, 2026-11-12 ("add ttft to the plan", "check if there is something we can do to boost gpu").
Order: after G208 stage 1 (queue 63) and GATE #1; step 0 (the trace) runs in the first queue after queue 63.

## Problem, with numbers

- **KV8V, LO 0, 13,496 tokens:** TTFT 56.2 / 57.0 / 57.1 s, 236-240 tok/s [measured] (q63/q5/s_13696_{1,2,3}.json).
- **ppllong, fp16 KV vs KV8V, 11,776 tokens:** fp16 prefills in 87.5 s mean (87.0-88.0, 16 windows) and KV8V in 47.8 s
  (47.6-47.9, 16 windows) [measured] (q63/q7/{fp16,kv8v}_w12288_wt2.err). Both runs share the binary, LO 0 and the tokens.
- **Where the 13.5k prefill goes:** the nsys trace q63/q5/n_13696.sqlite was read with read-only sqlite. The GPU is busy for
  57.09 s of the 57.20 s prefill (99.8%). The host and PCIe are off the critical path. Kernel totals [measured]:

| kernel | s | share | rate vs ceiling |
|---|---|---|---|
| qgemm2 (dp4a W4 x A8 GEMM) | 26.71 | 46.7% | 1.761e14 int-ops: 6.6 TOPS = **52% of 12.8 TOPS** dp4a nominal [calc]; gate/up 6.65, q+o+down 6.73, k/v 3.9 TOPS |
| prefill_flash (PA2, fp32 FMA) | 23.04 | 40.3% | 3.66e13 FLOP (7168 T² per layer x 28): 1.59 TFLOP/s = **50% of 3.2 TFLOP/s** fp32 nominal [calc] |
| rebuild_w4 (hi plane + lo plane -> W4) | 5.84 | 10.2% | 53 rebuilds of 6.53e9 weights at 1 B/weight = 346 GB: **59 GB/s = 31% of 192 GB/s** [calc] |
| quantize, silu, rope_kv8, add, norm, head | 1.51 | 2.6% | |
| H2D low planes (stream 16, overlapped) | (7.37 busy) | 0 | 43.2 GB at 6.28 GB/s, 815 MB per chunk = 1 bit per weight [measured] |

- **The gap, explained:** fp16 KV prefill attention runs PA1 (engine_bpts.cu:1058-1066). KV8V runs PA2
  (`launch_prefill_attention_pa2_kv8`, engine_bpts.cu:1076-1079). Nothing else differs. Model check [calc]:
  - KV8V at 11,776 tokens: linear 33.5 s x 0.873 = 29.3 s, plus attention 23.0 s x 0.873² = 17.5 s, gives 46.8 s against
    47.8 s measured (-2%).
  - fp16: PA1 = 87.5 - 29.3 = 58.2 s, so PA1 is **3.3x slower than PA2**. It also matches x5's 3,900-token trace scaled
    by T² (6.3 s x 9.1 = 57.6 s).
- **What bounds prefill:** GPU arithmetic (dp4a GEMM plus fp32 attention), under the 50 W cap. Two other paths stay off the
  critical path:
  - PCIe: 7.4 s of 57 s is hidden by PF-OV.
  - CPU: no CPU residual runs in prefill, and none should. The 1-bit plane at 13.5k is 8.8e13 MACs. The i7-10750H
    (6C/12T, AVX2, no VNNI) peaks at about 1.5e12 int8 MAC/s [calc, spec], so the CPU alone would take at least 59 s.
- **The LO cache does nothing for TTFT:** the copies are already hidden. It only takes KV room (see F4).

## Power and clocks: the cap, not the settings [measured, nvidia-smi, 2026-11-12 during queue 63]

- P0, SM 1,785 MHz max, memory 6,001 MHz max, power limit 50 W = default = max (HP laptop GTX 1650, OEM-locked).
- 30 samples: GPU-heavy bursts draw 49.6-51.4 W at **1,590-1,620 MHz** (reason 0x4, SW power cap), 69 C; the
  CPU-heavy phases draw 30.5-35.5 W at 1,785 MHz. No thermal slowdown; the SW power cap counter totals ~113 h.
- So under prefill the ceilings are ~11.5 TOPS dp4a and ~2.9 TFLOP/s fp32, not the nominal 12.8 / 3.2 [calc]. The
  only power lever is useful work per watt (fewer instructions and bytes per token). Excluded: power-limit raises,
  VBIOS flashes, clock offsets (standing rule; on this OEM laptop the limit does not move and flashes risk the board).
- Persistence mode is off (nvidia-persistenced installed, disabled): a cold-start-only lever, not prefill. A/B first
  (cold start to READY and TTFT, persistence off vs on, A B B A), then `sudo systemctl enable --now
  nvidia-persistenced` if it helps; reversible with `disable --now`.

## The dense (small-model) engine vs the 7B: what the 7B does not apply

| prefill piece | dense engine | 7B BPTS | applied to the 7B? |
|---|---|---|---|
| GEMM | qgemm2 (dp4a) | qgemm2 | yes |
| attention, fp16 KV | PA2 default (`CARTHAGE_PA2`, native/engine.h:176; engine_forward.cu:390) | PA1 only (engine_bpts.cu:1063) | **no** (lever 1) |
| attention, KV8 | PA2 kv8 | PA2 kv8 (engine_bpts.cu:1078) | yes (G208) |
| chunk rows | caller-set, capped by max_rows_ (engine_forward.cu:916) | constexpr 256 (engine_bpts.h:83) | **no** (lever 6) |
| per-chunk weight rebuild | none (weights in VRAM) | rebuild_w4 x 53 at 13.5k | 7B-only cost (levers 2, 6) |
| prompt-prefix reuse | server `--reuse` (EC1, exact at 512) | server `--reuse` (CR1 class-preserving) | yes, but **off by default in both** (lever 4) |

## Prefill path (per 256-row chunk)

- **Chunking:** `prefill()` (engine_bpts.cu:1532-1553) cuts chunks at absolute multiples of
  `PREFILL_CHUNK = 256`, a constexpr at engine_bpts.h:83 (CR1 alignment).
- **Per layer, forward_prefill (engine_bpts.cu:1494-1530):** rms_norm -> quantize -> q/k/v `w4_linear` -> rope/write_kv ->
  attention -> quantize -> o -> add -> norm -> quantize -> gate, up -> silu_mul -> quantize -> down -> add.
- **`w4_linear` (engine_bpts.cu:1475-1492):** rebuild_w4 into `w4_stage_`, then `launch_qlinear`. For more than 16 rows
  that is qgemm2: a 128x64 tile, 8x4 outputs per thread, double-buffered, with a float epilogue per 64-k step
  (carthage_gemv_body.cuh:328-460). The 64-row PF-T64 tile takes a tail of 64 rows or fewer.
- **PF-OV (engine_bpts.cu:1466-1473, 1496-1502):** linear i+2's low plane is copied on `pst_` into one of two staging
  buffers. The copy waits on the rebuild of linear i, through events.
- **Attention:** PA2 runs on a grid of 4 KV heads x 29 row tiles (RB = 64 / G7 = 9). That is 116 blocks of 256 threads,
  255 registers and 64 KB smem: 1 block per SM, 9 waves, 92% wave efficiency [calc].
- **Measured cost per chunk:** about 640 ms of linears (2.5 ms per token) plus attention that grows linearly, 15 ms ->
  846 ms (+16.3 ms per chunk).

## Step 0: trace first (one queue after queue 63, each step < 10 min)

1. **nsys with clocks:** `nsys --gpu-metrics-device=0`, plus one `nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,
   clocks_throttle_reasons.active -lms 100` sampler inside the same run.
   - Inputs: a 4,096-token prompt, KV8V and fp16, one run each.
   - Output: SM and memory clock per kernel class, which gives the real dp4a and fp32 ceilings under the cap (E61 / E89 / C5).
2. **ncu, 3 launches each, from a late chunk:** qgemm2 (gate 296x2 and down 56x2), prefill_flash and rebuild_w4.
   - Run it twice: once with `--clock-control none` (the capped clocks) and once with the default lock. The two runs
     separate the clock from the kernel. They also test whether x5's 143-148 GB/s for rebuild was measured at locked
     clocks.
   - Metrics:
     - `sm__inst_executed_pipe_{alu,fma,fp16,lsu}`, `smsp__issue_active`;
     - stall reasons, occupancy;
     - `dram__throughput`, l1tex bank conflicts.
   - Questions it answers:
     - Does IDP4A share an issue pipe with the FP32 epilogue? The epilogue is about 6 instructions per 16 dp4a per output.
     - What bounds PA2 (A3)?
3. **A/B of the OMP wait policy, TTFT only (A B B A):** a 4,096-token prompt, OMP_WAIT_POLICY ACTIVE vs PASSIVE. This
   tests F5.

The trace is done when every row of the table above has a measured clock and a measured bound, and the prediction is
within 15%.

## Levers, ranked

| # | lever | prediction | tier | gates | size | evidence / prior |
|---|---|---|---|---|---|---|
| 1 | **A4: route fp16 KV prefill through PA2** (plain variant, `launch_prefill_attention_pa2`, already the dense default) | 11,776 tokens: 87.5 -> ~48 s (**-45%**) [measured proxy: the KV8V run]. At ~4k: -25-30% [calc] | reassociation (as KV8V's prefill already is) | 7B quality gate, K3 == K0, CR1 reuse (PA2 output is independent of the chunk), 7B suite | M | FIXES A4 predicted 0.45x attention. The proxy measures 0.30x. Moot if G208 makes KV8V the default |
| 2 | **Fused BPTS-planes codec in qgemm2:** a `CODEC` like `HighBit<HB>` (carthage_qlinear_hb.cu:123-133) that unpacks hi + lo into the shared B tile and retires rebuild_w4 and `w4_stage_` | -5.8 s rebuild, +0.5-1.1 s unpack (about 16 ops per uint4 on 128 threads per 64-k step against 512 dp4a per thread, so +2-4%), **net -4.7..-5.3 s (-8..-9%)** at 13.5k [calc] | byte_identical (the same integer weights) | qgemm_eq test, prefill logits + 16 tokens identical at 7 lengths, sanitizer | M | x5 PLAN:1434-1436 recorded it as "net ~0 to -18%, not pursued". That was a [C] estimate, never measured, so it is re-opened. Check first: is the hi-plane layout coalesced for the GEMM's word-row loads? Gate: a microbench on the gate matrix, fused vs rebuild + qgemm2 |
| 3 | **PA2 efficiency (A3 / G142):** fp32 K tile staged as fp16 (an exact conversion), less register pressure, waves balanced to a multiple of the SM count | from 50% to 65-70% of fp32 peak: 23.0 -> 16.5-17.7 s, **-5..-6.5 s (-9..-11%)** [estimate, pending step 0.2] | byte_identical if only staging and scheduling change; reassociation if the tile changes | PA2's gates (A3 row) | M | x5 PA-R16 / PA-R4 were killed, but those were PA1 tiles. The A3 hypotheses are still open |
| 4 | **P4 prefix cache for the 7B:** KV snapshots at 256-aligned (CR1-class) boundaries kept in pinned host RAM, LRU, restored by H2D; the last prompt token is always recomputed | on a hit: 13.5k restore = 580 MB (KV8V 43 KB per position) / 6.28 GB/s = **0.09 s**, plus the suffix. E.g. 500 new tokens at 13k cost ~1.2 s of linears + ~1.6 s of attention: **57 -> ~3 s**. A miss costs nothing [calc] | byte_identical (the same bytes CR1 keeps; rows past a CR1 boundary equal a fresh prefill's) | CR1 tests extended to a restored slot; tokens == fresh on hits at 7 lengths; RAM budget (18 GB available) | M | CR1 already covers the same-conversation case (agent loop 21.9 -> 18.3 s, x5). P4 adds cross-session and evicted prefixes (ROADMAP:654) and preemption as a byte copy |
| 5 | **qgemm2 core (G27):** only if step 0.2 finds pipe or issue headroom | ROADMAP L2 priced it at 8% or less, so **-1..-2.7 s** [estimate]. The per-64-k float epilogue is fixed by the byte_identical contract | byte_identical | PF2's tests | M | a third-party dp4a GEMM reports ~73% of peak on GV100 (fni8, unverified). Today it runs at 52% at nominal clock |
| 6 | **Chunk from the cost model, not the constexpr 256 (G21 / H3; the dense engine already takes it from the caller)** | after lever 2, only the per-chunk fixed costs (k/v waves, about 0.7 s) remain, which is small. +256 rows cost ~45 MB of activations = about 1,050 KV8V positions [calc] | byte_identical (rows are independent of M for M > 16; to be checked against CR1) | as PF-OV | S | do it after lever 2. Without lever 2, 512-row chunks save 2.9 s of rebuild |
| 7 | **OMP passive during a GPU-only prefill** (F5) | 0 to a few % via shared laptop thermals [estimate] | byte_identical | TTFT A/B | S | hypothesis only, from step 0.3 |

- **Predicted total at 13.5k on KV8V:** levers 2 + 3 take 57.2 -> ~46-47 s, and lever 5 -> ~44 s [calc]. For the
  fp16-KV served config, lever 1 dominates.
- **Not allowed here** (exact greedy rule): sparse or approximate attention, token dropping, dp4a Q·K^T with int8 Q / K,
  fp16 accumulation, and any power-limit or clock change.
  - dp4a Q·K^T is a precision tier. g190 measured 1.45-1.54x on scores. That is only about 1.2x on attention, because
    Q·K^T is half the FLOPs, so about -3.8 s [calc]. It is listed for completeness only.
- **Literature:**
  - llama.cpp "op offload" copies CPU-resident weights to the GPU for large prompt batches. That is Carthage's rebuild
    route, amortised by ubatch, the analogue of our chunk.
  - FlexGen (arXiv 2303.06865) overlaps weight I/O with compute and sizes blocks to amortise loads. That is PF-OV plus
    the chunk size.
  - Exact prefix reuse follows vLLM APC / SGLang RadixAttention (arXiv 2312.07104).
  - Chunked prefill (Sarathi-Serve) trades TTFT for decode smoothness. P3b already measured that trade-off; it is not a
    TTFT lever.

## Attention precision (user review question, 2026-11-12)
The projections already run dp4a int8 inside qgemm2; the 40% is the attention core (QK^T and p.v in fp32 FMA). No
Tensor Cores on the GTX 1650; half2 FMAs (2x fp32) accumulate in fp16 (a precision tier, risky at long context), and
fp16-multiply / fp32-accumulate costs a conversion per element. So: the precision lever is dp4a QK^T (int8 Q x int8 K,
1.45-1.54x on scores measured, G190), which needs G208 stage 2's per-channel int8 K; p.v stays fp32. Its gate is softmax-specific
(the one place a small error is exponentially amplified; the effect grows with score range, sequence length and head
dim): long-context NLL at 12,288 (not WikiText alone); the k_proj outlier distribution (bias outliers up to 414) in the
adversarial set; per-head top-1 agreement of the attention weights vs the fp32 path (a flipped argmax on adversarial
inputs fails that head's scale whatever NLL says), plus per head the max absolute weight perturbation and the KL between
the int8 and fp32 weight distributions as the continuous early-warning signal. Reference prerequisite: the production
cache keeps only int8 K, so the gate runs through G208's test-only kvtest hook capture_pre_rope (pre-RoPE fp16 K / V of
every row on the host, ~785 MB at 13,696, never shipped) with RoPE re-applied on the host from the same table (checked
first against the device writer on the fp16 path); the reference is fp16 K: this is the correct baseline, not a gap - the gate asks whether int8 deviates
from what the model actually computes (fp16); an fp32 reference would mix int8 error with the model's own fp16
rounding (do not add one). Host RoPE: the device reads a precomputed table (the CARTHAGE_ROPE_TABLE sidecar, G239), so the host
reference reads the same table and must be byte-identical (the 10x-below-int8 ratio is only a fallback if exactness
ever proves impossible). Capture runs in its own
process and config (785 MB of host memory never beside timed rows). KL / max-perturbation thresholds are derived from
the precision noise floor on the same inputs (the fp16 engine vs a higher-precision host computation, used only to
measure the floor, never as the gate reference); int8 above the floor is the finding, never a reason to relax.
Scale design (stage 2), outlier x RoPE: the 414 k_proj bias outlier is pre-RoPE; RoPE rotates pairs (i, i + 64 on
Qwen2.5) by a position-dependent angle, so a post-RoPE channel's magnitude varies with position. But a rotation
preserves the pair norm (x_i'^2 + x_j'^2 = x_i^2 + x_j^2), so |x_i'| <= sqrt(x_i^2 + x_j^2) at every position: a static
per-pair scale from the pre-RoPE pair norm is position-safe by construction (no position calibration, no running max;
cost: the pair shares a scale). The pair-norm bound is the exact maximum of |x_i'| over theta (equality when (cos, -sin) is parallel
to (x_i, x_j)): the tightest position-independent bound. Scale storage decides the byte budget [calc, head_dim 128]:
global calibrated per-pair (64 fp16 per KV head; the calibration set decides whether the outlier is in range or clipped:
not the default); per-token (128 B of scales vs 128 B of int8 K = 100% overhead: rejected); **per-token-group, the
default** (G tokens share each pair's scale from the group's pre-RoPE norms: G = 32 -> 4 B / token, ~3%; no calibration,
adaptive, position-safe). Decode uses the same scheme via a KIVI-style fp16 residual: the newest, still-open group stays
fp16; when G tokens accumulate they are quantised together and frozen; groups close at absolute multiples of G (as CR1
aligns prefill chunks to 256); every reader handles int8 groups + an fp16 tail (like the 7B's fp16 ring beside its cache). One scheme for
prefill and decode, decided explicitly. Bit-identity across arrival patterns: the open group stores post-RoPE fp16 rows
(the readers need them) plus, per pair, a running max of the pre-RoPE pair norm computed by the writer from the same
fp16 pre-RoPE row (max is order-independent and exact, so the scale is bit-identical however the tokens arrived; a norm
recomputed from post-RoPE fp16 could differ by ulps); quantisation at group close always uses the fp16-rounded post-RoPE
row, in prefill and decode alike, never an fp32 intermediate. The open group belongs to the sequence: prefill hands its
fp16 rows and running maxima to decode without quantising early (256-row chunks close whole groups since 256 = 8 x 32;
only the prompt's last partial chunk leaves a group open). Precondition (user review): K itself must be bit-identical across the paths that write it - and on the
7B today it is not across kernel classes: rows of > 16-row prefill chunks are GEMM class (qgemm2), rows of <= 16
(decode, verify passes, short tails) are GEMV class, and their bytes differ; that is why CR1 exists
(tests/test_bpts_reuse_cr1.py: only GEMM-class rows are reused, gate = bit-identical prefill logits + identical greedy
tokens at every reuse point). So the group scheme's byte identity is scoped: arrival-pattern independence holds within a
kernel class (the running max makes the scale order-independent), not across classes (a GEMV-class row's K and pre-RoPE
norm differ from the GEMM-class row of the same token, so the group scale can differ). A closed group is reusable only if
all its rows are GEMM class; any group with decode-written or tail rows is recomputed. Named case: a group straddling the
prefill -> decode transition (e.g. the 8 open rows of a 232-row tail + 24 decode rows at G 32) - the decode rows' norms
enter the shared scale, so even its GEMM rows' int8 bytes are not reproducible under another chunking; correct for the
current sequence, never a prefix-cache entry. Mechanism: the writer keeps a per-group kernel-class mask and checks it at
group close (one comparison); a mixed group is marked non-reusable. Nothing is frozen early: a group's rows stay in the
fp16 window until it closes. Test (one token, both classes):
assert byte equality within a class and record whether bytes differ across classes (expected: they do); if a future
GEMV ever matches the GEMM's arithmetic, the test shows it and reuse may widen.
Prefix reuse only at closed-group boundaries: CR1 aligns to
256 and the dense --reuse to 64 / 512, all multiples of 32, so no window state is ever cached (state the rule so it
survives a change of G). V is out of stage 2: stage 1's per-token int8 V (a scale per 32 channels, KV8_GROUP) passed the
long-NLL and ppl gates on 2026-11-12; no RoPE, no outlier partner; stage 2 changes K only. Window size [calc, the 7B]:
31 rows x 128 x 2 B x 4 KV heads x 28 layers = ~0.89 MB of K per sequence + running maxima 64 x 4 B x 4 x 28 = ~29 KB
(V not windowed). Not to be confused with the gate's capture_pre_rope hook: that keeps the whole sequence on the host
(~785 MB, test-only); the production window keeps <= 31 rows per layer and head on the device for the quantiser. The outlier
pair's partner channel is the structural weak point under any scheme (scale >= 414 -> int8 step ~3.3; a partner of ~10
loses ~16% [calc]; a constant bias does not vary across tokens, so grouping does not help it): the gate runs KL and max
perturbation separately on the heads containing that pair, reported on their own, not averaged. The gate checks the
worst position, not the average.
Check at design time: whether AG1-KVQ's 414 was measured pre- or post-RoPE. Per-channel, not per-tensor, int8 K because the outlier is a
per-channel shift: its channel gets its own scale and the others are not compressed. The byte_identical
lever is PA2 occupancy (lever 3). Blocked first by hardware, then by the tier.

## Findings to register (FIXES)

- **F1 (S):** rebuild_w4 runs at 59 GB/s in q63's nsys (110 ms per chunk). x5 measured 84 ms per chunk, and its ncu
  reported 143-148 GB/s. That is a >15% model miss and unexplained (hypotheses: clocks under the 50 W cap, ncu clock
  locking, DMA contention). Explained by step 0.1 / 0.2.
- **F2 (S):** x5's "fused rebuild net ~0" (PLAN:1434) is an unmeasured [C] estimate that the codec-cost calculation
  contradicts. Re-open it as lever 2 with its microbench.
- **F3 (update A4):** a measured proxy now exists (PA1 / PA2 = 3.3x at 11,776 tokens). The served default (fp16 KV)
  still prefills on PA1.
- **F4 (S):** the LO cache does not shorten prefill (copies are hidden) but takes KV room. LO 240 MB / 43 KB is about
  5,850 KV8V positions [calc], so the served LO 240 likely cannot admit the 13.5k prompt that Q5 certified at LO 0. Check
  it against the admission model.
- **F5 (S):** 10 OMP threads under OMP_WAIT_POLICY=ACTIVE may spin through a 57 s GPU-only prefill (loadavg 6.9 -> 9.5
  across s_13696). An A/B decides it.
- **F6:** the q63 nsys traces record no clocks (already E61 / E89 / C5: cite them, no new row).
- **F7 (S):** prompt-prefix reuse exists for both engines but is off by default (server `--reuse 0`); the served 7B
  config pays full prefill for every repeated system prompt. Measure an agent trace with reuse on (CR1) and decide the
  default by the numbers; P4 extends it across sessions.
- **F8 (S):** persistence mode off: the cold-start A/B above, then enable or leave with the evidence.
- **F9 (S):** the earlier estimate that prefill runs near the fp16 ceiling (and at ~30% of dp4a) was wrong: the trace
  measures qgemm2 at 52% of nominal dp4a (~58% of the capped ceiling) and attention as 40% of prefill.
