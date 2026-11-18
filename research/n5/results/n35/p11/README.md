# N35 P11 (first half): a qwen3_5_moe token through `Engine::forward`

Embedding, the layer pattern (Gated DeltaNet or gated attention, then the shared layer tail: norm, the MoE block
with its gated shared expert, residual), final norm, head, exact greedy argmax, behind `CARTHAGE_Q35_LAYOUT=1`.
Tests: `tests/test_native_q35_tiny.py` on the tiny model of `tests/q35_dn.py` (DeltaNet, attention, DeltaNet;
4 experts, top 2; a gated shared expert in every layer; max_len 64). The real file is not loaded here.

## Prediction [calc], written before the code

`q35_token_prediction.py` -> `q35_token_prediction.json`, from `tools/carthage_cost/moe.py` alone.

Launches of one layer, one row, no resident block: 24.

| part | launches | source |
|---|---|---|
| input norm (f32 gain, unfused) | 1 | `launch_rms_norm_w` |
| mixer, attention | 8 | `attention_launches(1)`: quantise, q \| k \| v, head norms + rotary + K / V, gate projection, attention, gate, quantise, o |
| mixer, DeltaNet | 8 | `deltanet_launches(1)`: quantise, qkv \| z, gates, conv, step, gated norm, quantise, out |
| residual add | 1 | `launch_add` |
| post norm | 1 | `launch_rms_norm_w` |
| MoE block with a gated shared expert | 12 | P9, measured (`../p9/README.md`) |
| residual add | 1 | `launch_add` |

P7's "10" for an attention layer is the input norm + 8 + the add. A token adds 5: embedding, final norm, the head's
quantiser, the head's GEMV, argmax. A resident block adds 6 launches and 1 event sync to its layer (P9).

The cost model had a whole-token function for the family (`decode_token`) but counted 23 per layer + 4: the mixer's
residual add and the head's quantiser were missing. Fixed with this prediction (`attention_launches`, the 3 per layer
and the 5 per token in `decode_token`, the mixers and the shared expert in `prefill_pass`'s sub-chunk path).

Syncs of a token: one HG1 event per layer (+ 1 per layer with a resident block), the staging event `stage_rows`
waits on, and the stream sync of the token's read-back.

| per pass | launches [calc] | event syncs [calc] | stream syncs [calc] |
|---|---|---|---|
| tiny (3 layers), one decoded token | 24 x 3 + 5 = 77 | 3 + 1 = 4 | 1 |
| tiny, a 20-row prefill pass (logits read back) | 110 | 1 | 2 x 3 + 1 = 7 |
| KAT-shaped (40 layers), one decoded token, no cache | 24 x 40 + 5 = 965 | 41 | 1 |
| KAT-shaped, every layer with a resident block | 965 + 240 = 1,205 | 81 | 1 |

The 20-row pass: per layer the norms and the adds (4), the mixer at 20 rows (attention 10, DeltaNet 9: each
projection its own launch above 16 rows) and the MoE block in two sub-chunks of 11 launches (route 2, the shared
expert 8, f32_to_f16) with one stream sync each; then embedding, final norm, quantiser, head (4).

KAT at 6 us per launch [estimate, `RATES`]: 965 launches = 5.8 ms per token, 1,205 = 7.2 ms; the earlier record
(`../decode_model/q35_decode_prediction_p1.json`, 814 launches) was computed with the 23 + 4 form and 7 for DeltaNet.

Bytes of a tiny token [calc]: 758,080 B of weights, state and K / V read on the device (`resident`), 313,344 B of
routed experts from host memory (`dram`), 12,288 B of routers, 1,584 B device to host and 3,072 B host to device.

VRAM [calc]: no new device allocation. `forward` runs the family on the buffers the load already makes (the
mixers' scratch of P7 / P8, the MoE block's of P9); `allocations` is unchanged and the load's own check of it
(`tests/test_q35_layout.py`) stays byte for byte.

Numerics tier per path:

| path | tier | reference |
|---|---|---|
| one-row decode | byte_identical | the same kernels through the torch extensions, composed in forward's order (`tests/q35_model_ref.py`) |
| a pass of 2..16 rows | byte_identical | the same reference fed the same pass |
| a pass above 16 rows (the GEMM) | byte_identical against the reference fed the same pass; reassociation against the one-row path | the bound of `tests/test_q35_attention.py` per linear |
| against the float oracle | precision | P11's second half (Level B on the real file) |
| shipped families | byte_identical | their digests and tokens unchanged (the tail is the same launches in the same order) |

## Measured

nsys (cuda trace) on the tiny model, GTX 1650, 2026-11-17: `q35_token_nsys_counts.json` (per kernel and per API call).

| per pass, tiny model | launches [calc] | [measured] | event syncs [calc] | [measured] | stream syncs [calc] | [measured] |
|---|---|---|---|---|---|---|
| one decoded token | 77 | 78 (+1.3%) | 4 | 4 | 1 | 1 |
| one decoded token, every block resident | 95 | 96 (+1.1%) | 7 | 7 | 1 | 1 |
| the 20-row prefill pass | 110 | 110 | 1 | 1 | 7 | 7 |

The one launch: argmax is two (`argmax_partial_kernel`, then `argmax_final_kernel`); the prediction counted one.
The cost model is corrected (`decode_token`: 24 per layer + 6), and `q35_token_prediction.json` is regenerated from
it: tiny 78 / 96, KAT-shaped 966 and 1,206 [calc]; at 6 us per launch [estimate] 5.8 ms and 7.2 ms, unchanged at
this precision. Per layer 24 [measured] as predicted: 8 per mixer (attention: q | k | v in one `qgemv2_tri_nc1`;
DeltaNet: the `qgemv2_pair`), 12 for the MoE block, the two norms and the two adds.

VRAM [measured]: no new device allocation; the load's check of `allocations` against the engine's own bytes
(`tests/test_q35_layout.py`) passes unchanged.

Numerics [measured], `tests/test_native_q35_tiny.py`:

- one row, a 5-row pass and a 20-row pass, each followed by 32 decoded tokens: tokens, the chained logits digest
  and the state digest equal the kernel reference (byte_identical), with the expert blocks on the host, resident,
  or placed adaptively;
- the 20-row pass against its rows one at a time (reassociation): the two paths part at the attention mixer of
  layer 1, on byte-equal inputs, by 4.6e-4 of the row's largest value (bound 4 x 2^-11 = 1.95e-3 [calc]: holds);
  every row routes to the same experts; all 33 tokens are equal.
- **A prediction that missed.** The logits were predicted within the sum of the mixers' bounds, 3 x 4 x 2^-11 =
  5.9e-3 of the largest logit. Measured: 1.47e-2 on the prompt's last row and 2.78e-2 at the worst of the 33 passes
  (`q35_wide_pass_reassociation.json`). The error is not additive: every linear after the mixer quantises its
  input, and a last-bit change that moves one code is a whole quantiser step. Stage by stage on the prompt pass:
  4.6e-4 after layer 1's mixer, 7.0e-3 after its expert block (the same experts), 1.6e-2 after layer 2. A first
  order bound in fp16 steps does not describe a quantised model. The test now holds the [calc] bound where it
  applies (the first mixer that differs) and the logits to the measured 2.779e-2 x 1.25 (the convention of
  `tests/test_q35_attention.py`); the token must be equal where the one-row margin exceeds twice that, which
  decides 19 of the 33 tokens of this model.

### A hang found on the way: a pending HG1 wait and a kernel's first launch

The first whole pass did not return. On a one-row pass a CPU-expert layer leaves `wait_flag_kernel` spinning on
the device until the host's next `hg1_flush`; layer 1's attention then blocked inside `cudaLaunchKernel` of
`launch_decode_attention_kv1` (the engine's first launch of that kernel), which the driver did not complete while
the device was busy, and the host never reached the flush [measured: the stack under gdb; `CARTHAGE_HG1=0` and a
20-row first pass run, a 1-row and a 2-row first pass hang]. Why that launch needs an idle device is not
established [estimate: the kernel's first use changes a context resource]. The shipped MoE families do not meet it:
every kernel between two MoE blocks has run once in layer 0, before any wait exists.

First fix (replaced, below): `forward` ran the pending expert job before a mixer type's first pass at a row count.
It did not cover a kernel first used later at an already-seen row count (a kernel chosen by context length on the
real file).

## Fix round: eager module loading (N5 G539)

The cause, measured with the flush in and out of the binary: the driver loads a kernel's module at its first launch
(`CUDA_MODULE_LOADING` unset = lazy), and that load waits for an idle device. With `CUDA_MODULE_LOADING=EAGER` the
binary without the flush runs the one-row first pass; without it, it hangs.

Decision: `CUDA_MODULE_LOADING=EAGER` is set before the first device call when the caller exported no value, and the
flush and its bookkeeping are removed. An exported value is kept. (First as a static initialiser of the engine; since
the second review by the launchers, below.)

### Prediction [calc], written before the change was measured

| quantity | prediction | from |
|---|---|---|
| load (process start to READY), tiny model | +45 ms | the probe: 0.163-0.178 s lazy, 0.207-0.224 s eager |
| device memory after load (nvidia-smi) | +10 MiB | the probe: 64 -> 74 MiB; the G213 plan measured the same +10 MiB on the served 7B |
| a fresh engine's first two tokens | 42 ms -> 18 ms | the probe: 42-43 ms lazy, 17-20 ms eager (the modules are loaded already) |
| launches and syncs per token | unchanged (78; 4 events, 1 stream) | the flush launched nothing; it moved one layer's join, once |
| bytes moved, FLOPs | unchanged | no kernel, buffer or copy changes |
| numerics | byte_identical | the same kernels in the same order; the probe's digests were equal lazy against eager |
| engine allocations (`allocations`) | unchanged | the +10 MiB is the driver's, outside the engine's buffers |

VRAM model: the MoE admission needs no new term. It measures the device after the context exists: the KV
admission (`cudaMemGetInfo` in `native/engine_load.cu`), `expert_fit` (in use = total - free, same file), the
expert budget against the free bytes (`native/engine_moe.cu`) and the server's post-load check
(`native/server_main.cpp`), so the driver's +10 MiB is already inside what they see. `tools/vram_model_bpts.py`
models the 7B BPTS engine, which does not link `engine_load.cu` in `carthage-bpts`; in `carthage-server` it does,
and its fixed term has no eager part: not measurable in this tree (no model files), reported for the register.

### Measured

`g539_eager_default.json`: the previous build (flush in, lazy loading) against this build with its own default, the
tiny model, 5 interleaved process starts each, GTX 1650, 2026-11-18, load average 0.65-0.68.

| quantity | [calc] | [measured] lazy, flush | [measured] eager default | delta | against [calc] |
|---|---|---|---|---|---|
| load, process start to READY (median of 5) | +45 ms | 0.186 s (0.175-0.190) | 0.224 s (0.219-0.235) | +38 ms | -16% |
| device memory after load (nvidia-smi) | +10 MiB | 64 MiB | 74 MiB | +10 MiB | 0% |
| a fresh engine's first two tokens | 42 -> 18 ms (-24 ms) | 28 ms | 1 ms | -27 ms | +12% on the delta; the absolute values were wrong |
| tokens, logits digests, state digests (3 prompts, 33 tokens each) | byte_identical | | | equal | holds |
| launches per token | unchanged | | | not re-traced: no launch site changed but the removed flush, which launched nothing | |

Two misses, explained. The first-token times of the probe included its own `nvidia-smi` query between READY and the
prompt (about 15 ms of host time, not the engine's): timed from the prompt, lazy is 28 ms and eager 1 ms; the
saving was predicted from a difference in which that constant cancels, and holds. The load delta is 38 ms against
45: the eager load is inside the probe's range (0.207-0.224 s then, 0.219-0.235 s now) and this run's lazy baseline
is 10-15 ms slower than the probe's (0.163-0.178 s); the spread of a 0.2 s process start is of the size of the miss,
so the term stays +40 ms +/- 10 [measured] for the tiny model. It is the load of the binary's kernel modules and
does not scale with the model file [estimate]; the real file's number is the main tree's to take.

Tests (`tests/test_native_q35_tiny.py`): a fresh engine's 1-row and 2-row first pass complete with the variable
unset and with EAGER, bytes as the reference; with `CUDA_MODULE_LOADING=LAZY` exported both hung (killed at 20 s).
That hang, and the one of a process that created its CUDA context before loading `libcarthage_dense.so` (the variable
is read at context creation), are refusals since the second review (below).

## Fix round: the review's findings

- **Torn state.** Every refusal the family's branch of `forward` could raise between two layers is asked at load
  (`native/engine_load.cu`: router, post norm, `attn_gate`, `f32_norms`, `q_gate`, the head norms, a window with
  local rotary tables; the head size was already there). A pass that still throws midway (a device error, the test
  fault) marks its slots torn: `stage_rows` refuses them by name until `reset()` or `rollback(slot, 0)` zeroes the
  state. Scope: throws inside `forward`; K / V need nothing (rows above the length are rewritten before they are
  read). Test: `CARTHAGE_TEST_FAULT=hg1_before_wait:2` in the layout driver, the digest after the reset equal to
  an engine that never failed.
- **Mutants.** A state advanced twice, a missing residual (layers 0 and 2), a wrong norm gain; each mutant is held
  to the stage where it first parts from the clean reference, and to what it leaves equal.
- **Paths.** `max_len` reached exactly and the row beyond refused before staging; a prompt in calls of 7, 16 and 5
  rows equal to 28 one-row calls (byte_identical); two slots decoded together, each equal to its prompt alone;
  two 20-row pieces on the batched expert pass (`CARTHAGE_MOE_BATCH_MIN=20`), grouped (P = 2) equal to ungrouped
  byte for byte, tokens equal to the row-wise expert path.
- **Cost model.** `attention_launches` states its conditions and counts q, k and v apart when q and k differ in
  bits or group; the attention is one launch at every context (the split-part entries exclude gated layers; the
  test reads that from `dispatch.json`).

## Second review: who sets the mode, and the refusal

- **The launchers set it, not the library.** A `setenv` in a static constructor of a library a threaded host loads
  races that host's `getenv`. `carthage::eager_modules()` (`native/engine.h`) is called first thing in `main` of
  `carthage-native` and `carthage-server`, and `runtime/native_dense.py` does `os.environ.setdefault` before it
  loads `libcarthage_dense.so`. `runtime/native_bpts.py` (the 7B's own library, no wait kernel) is left as it was.
- **A lazy process is refused.** After `cudaSetDevice`, a `qwen3_5_moe` load asks the driver
  (`cuModuleGetLoadingMode`, `cuda.h`; linked as `-lcuda` against the toolkit's stub, `DRIVER_API` in the Makefile)
  and throws by name when the mode is lazy: `CUDA_MODULE_LOADING=LAZY` exported, or a host that initialised CUDA
  with the variable unset. The other families load as before in either mode.

Prediction [calc]: against the first fix round nothing moves. The variable has the same value when the context is
created, so load (+38 ms against lazy), device memory (+10 MiB) and the first tokens are those of the table above;
the query is one host call into the driver at load, no launch and no device memory; tokens byte_identical.
[measured]: tokens, logits and state equal the reference on every row of `tests/test_native_q35_tiny.py` (36 tests), and the 1-row and 2-row first pass complete with the variable unset and with EAGER; LAZY exported is refused at load inside the 20 s guard, no pass run. Load time and device memory were not timed again: no input of theirs changed.

Also in this round: `dn_zero` clears a slot's torn mark only after every memset is issued; the grouped expert pass is
shown to form a group (the engine's exit line: 2 batched passes on 1 expert stream; 2 on 2 at a share of 1) and a
reference whose second piece reads the first piece's rows (`stale_group`) gives other tokens.

### Shipped families under the launchers' default (third review, G539)

The launchers switch every model to eager loading, so the shipped families were measured too:
`g539_shipped_ab.py` -> `g539_shipped_ab.json`, the same binary, `CUDA_MODULE_LOADING=LAZY` against the default,
three interleaved starts each, medians. Prediction [calc] from the tiny model above: +38 ms to READY, +10 MiB,
tokens identical, a faster first command.

| model | READY lazy -> eager [measured] | first command (16-token prompt, 8 tokens) | device memory (nvidia-smi) | tokens |
|---|---|---|---|---|
| qwen2.5-1.5b-m0 | 0.445 -> 0.490 s (+45 ms) | 76 -> 55 ms | 1,238 -> 1,248 MiB (+10) | equal |
| qwen2.5-3b-m0 | 0.652 -> 0.686 s (+34 ms) | 129 -> 106 ms | 2,174 -> 2,184 MiB (+10) | equal |
| qwen3-coder-30b-a3b-w4g128 | 52.8 -> 48.8 s (the file read dominates; the +40 ms is inside its spread) | 932 -> 874 ms | 1,236 -> 1,246 MiB (+10) | equal |

Memory matches the prediction exactly; the two dense loads are within 7 ms of it. Not measured here: the 7B GPU + CPU
engine inside `carthage-server` (its fixed term in `tools/vram_model_bpts.py` has no eager part) and the 30B's
resident-block count at the serving context; both stay open in G539 for the next timed queue.

## Real model

The second half: `kat-dev.cbin` (18,772,584,960 B; 40 layers, 30 Gated DeltaNet and 10 gated attention; 256 experts
a layer, top 8; slots of 1,671,168 B in the CPU layout) through `build/carthage-native`, against the kernel reference
(level A, bytes) and the float oracle over the file's own dequantised weights (level B). `q35_real.py`; scratch files
under `<scratch>`, the record in `q35_real.json`. One slot, max_len 24,576, exact greedy, 12 prompt rows (the first
rows of the `unique` task of `../route/seqs10.json`), 64 tokens. No timed row: P12 times.

### Prediction, written before the runs

| step | quantity | predicted | source |
|---|---|---|---|
| 0 | the float oracle on the mapped file, 12 rows: peak RSS | 6 to 9 GiB, of it at most 5.98 GiB file pages (96 routed slots a layer at most) | [calc]: the head as fp32 1.895 GiB kept, the embedding as fp32 1.895 GiB for one call, kept layers 3.9 GiB, one layer's routed experts 1.13 GiB at most |
| 0 | the kernel reference on the mapped file: holds | yes: host under 6 GiB anonymous, device about 1.5 GiB (1,088 MiB of weights, the context, no expert) | [estimate] |
| 1 | device memory, no resident block, the `session` driver (512 scratch rows) | 1,845.9 MiB + 10 MiB of eagerly loaded modules (G539) = 1,856 MiB above the idle 4 MiB | [calc] `tools/carthage_cost/moe.py`: weights 1,088.0, K/V 480.0, state 64.0, scratch 32.0, DeltaNet scratch 40.0, expert staging 88.0, context 53.9 |
| 1 | the same at 16 scratch rows (the plan's P1 table) | 1,753.9 MiB | [calc]; the drivers build 512 rows, so this row is not what loads |
| 1 | host RSS at READY | 16.9 to 17.5 GiB (pinned experts 15.94 GiB) | [calc] 40 x 256 x 1,671,168 B, plus the engine's tables and the CUDA runtime [estimate] |
| 1 | time to READY | about 50 s | [estimate] from the 30B's 48.8 to 52.8 s; not a timed row |
| 2 | first token, its logits digest, the state digest against the kernel reference | equal | [calc] tier byte_identical (12 rows: the row-wise kernels) |
| 2 | every layer's stream of the prompt pass (`dump`) against the reference | 40 of 40 bytes equal | [calc] |
| 2 | level B, local: each layer of the oracle on the engine's own input rows | relative error over the stream at most 0.106 on every layer | the bound of `../precision` (G529) |
| 2 | level B, first token | equal to the oracle's where the oracle's margin is above twice the largest logit difference of that row | the margin rule |
| 3 | 64 tokens and both digests against the kernel reference | equal | [calc] byte_identical |
| 3 | level B over the 64 rows (the oracle fed the engine's tokens) | delta-NLL on the oracle's tokens at most 0.05 nats (mean); top-1 equal on about 60 of 64 rows (94.5% on the five-task row of `../precision`), every differing row inside the margin rule | G1's bound; [estimate] |
| 3 | a 20-row pass against the same rows one at a time (G540 on the real file) | each byte equal to the reference fed the same pass; between the two, reassociation: tokens may differ where the margin is small | [calc] tier; the size is what is measured |
| 4 | the fitted cache, 1,690 MiB of room above the engine (cap 3,536 MiB): blocks | 1,060 by the fixed layout; the elastic K/V slab (1,024 positions held of 24,576) turns 460 MiB of K/V into 288 more: 1,348 resident blocks | [calc] floor(1,690 MiB / 1,671,168 B) = 1,060; floor((480 MiB + 1,060 slots - 20 MiB) / slot) = 1,348 |
| 4 | device memory with the cache | 1,845.9 + 1,689.4 + 10 = 3,545 MiB above idle | [calc] |
| 4 | tokens and digests against step 3 | equal | [calc] byte_identical (a resident block is the same expert kernel's bytes) |
| - | launches per token | 966 with no resident block, 1,206 with all eight routed blocks resident in every layer | [calc] 24 x 40 + 6; not traced here (nsys on the real file is P12's) |

### Measured

All [measured] on the GTX 1650 (4,096 MiB, 4 MiB idle), host load average 2 to 5.8 during the runs (another job on
the host): no figure here is a timed row.

| step | quantity | predicted | measured | verdict |
|---|---|---|---|---|
| 0 | float oracle, 12 rows: peak RSS | 6 to 9 GiB | 21.18 GiB first, 13.91 GiB after the fix below (8.95 anonymous + 4.72 file pages); 40.5 s; 1,802 experts routed, 70 a layer at most | miss, explained below |
| 0 | float oracle, 75 rows in one pass | not predicted | peak RSS 20.24 GiB (10.02 anonymous + 10.23 file pages), 96.5 s, 5,522 experts routed, 198 a layer at most | - |
| 0 | kernel reference on the mapped file: holds | yes, under 6 GiB anonymous, device about 1.5 GiB | yes: load 0.7 s, anonymous 1.21 GiB, file pages 11.65 GiB (reclaimable), peak RSS 12.99 GiB, torch device peak 1,086 MiB | level A is available |
| 1 | device memory, no resident block | 1,856 MiB above idle | 1,888 MiB (1,892 used) | +1.7% |
| 1 | host RSS at READY | 16.9 to 17.5 GiB | 16.04 GiB (anonymous 15.95) | -5% of the range's low end |
| 1 | host RSS, peak during the load | not predicted | 20.5 to 21.7 GiB (five loads): about 4.5 to 5.7 GiB above the steady figure, on a 30 GiB host | register candidate |
| 1 | time to READY | about 50 s | 53.9 s, 50.8 s (not timed rows) | - |
| 2 | first token and both digests against the kernel reference | equal | token 7141, logits digest 6653bc61b3d05874 over the 64 rows, state digest 16fbae9609683a28: equal | level A holds |
| 2 | each layer's stream of the prompt pass | 40 of 40 | 40 of 40 bytes equal, the logits' bytes equal | holds |
| 2 | level B, local, 12 rows | at most 0.106 | largest 0.0214 (layer 32), median 0.0033; the head on the engine's last row 0.0044 of the largest logit | holds |
| 2 | level B, first token | equal under the margin rule | equal: oracle 15.856 against the runner-up 11.474 (margin 4.38), largest logit difference 0.170 of the largest logit, KL 0.0079 nats, delta-NLL 0.0005 | holds |
| 3 | 64 tokens against the kernel reference | equal | 64 of 64, both digests equal; no divergence | level A holds |
| 3 | level B over 64 rows | delta-NLL at most 0.05, about 60 of 64 top-1 | delta-NLL on the oracle's tokens 1.024 nats, KL 0.912 mean and 3.94 at most, top-1 38 of 64, largest logit difference 0.29 (median) to 0.57 of the largest logit; no differing row breaks the margin rule | miss, explained below |
| 3 | the 20-row pass (G540 on the real file) | bytes equal to the reference fed the same pass | equal after two corrections of the reference (below): 8 tokens, logits digest 8185b2ad47384340, state digest 3a70808eaae684ec, 40 of 40 layers of the pass | holds; the reference was wrong, not the engine |
| 3 | the same rows one a pass | equal to the reference | equal: logits digest 9e88c5e15d7c01f9, state 91e911ca6371a0dd; the 8 tokens equal the 20-row pass's | holds |
| 4 | resident blocks, 1,690 MiB of room | 1,348 | 1,348 (2,148.4 MiB over 6 layers); 1,060 would fit at 24,576 positions | exact |
| 4 | device memory with the cache | 3,545 MiB above idle | 3,578 MiB (3,582 used) at READY and after the tokens | +0.9% |
| 4 | tokens and digests against step 3 | equal | every one of 22 commands equal (tokens, logits and state digests); 13,061 routed experts served from the cache, 1,635 uploads | holds |
| - | launches per token | 966 / 1,206 [calc] | not traced | P12 |

**The step 0 miss (peak RSS 21.18 against 6 to 9 GiB).** `tests/q35_tiny.py` `FileCheckpoint` dequantises the
248,320 x 2,048 head and the embedding in one piece each: about six temporaries of 1.9 GiB live at once. `q35_real.py`
dequantises the embedding only for the ids of the pass and the head in pieces of 8,192 columns (`Pieces`): 13.91 GiB,
the logits bit-identical to the first run. The remaining distance to the prediction is [estimate] the head kept as fp32 twice
over one call and the file pages of the routed slots; the helper itself is unchanged (register candidate).

**The 20-row pass.** The first comparison had the tokens equal and the digests unequal. Two differences, both in the
reference and both invisible on the tiny file (hidden 256):
1. A pass of 17 to 47 rows runs the expert block in the engine in sub-chunks of 16 rows, so the shared expert takes
   the row-wise kernels; the reference ran the 20 rows as one call (the GEMM). Layer 0 on the engine's own input rows
   (`moeblock`): 3 values of 20 x 2,048 differ against the reference in one call, 0 against the reference in
   sub-chunks. `tests/q35_moe_ref.py` now runs the sub-chunks; `tests/test_q35_moe.py` holds the structure.
2. The engine's prefill runs the head on the last row alone (one row: the GEMV); the reference ran it on all the
   rows of the pass. `tests/q35_model_ref.py` `forward(ids, last_only=True)`; `tests/test_native_q35_tiny.py` holds
   that the head sees one row a pass.
After both, the 40 layers, the logits digest and the state digest of the 20-row pass are equal.

**G540 on the real file** (the reference, the 20 rows in one pass against one a pass; tier reassociation): the
logits of the prompt's last row differ by 0.187 of the largest logit, of the 8 decoded rows by 0.088 to 0.266; 8 of 8
tokens equal (the one-row margins are 0.013 to 0.60 of the largest logit, so the smallest margin is below the
difference: equality here is not guaranteed by the bound); the first differing stage is layer 0's mixer (5.6e-5), the
largest is layer 36's (0.0915); the rows that route the same eight experts in both forms: 6 of 20 at the worst layer,
13 at the median. The tiny file's figure is 2.78e-2: the bound of G540 has to be the real file's.

**The step 3 level B miss (delta-NLL 1.02 against 0.05 nats).** Not a fault of one layer, and not the composition:
- the engine's bytes are the kernel reference's on all 64 rows, so the difference is the convention's (fp16 stream,
  INT8 into every quantised linear), not this engine's;
- the 75 rows through the engine as a prefill (`native --dump --ids`, chunks of 16), each layer of the oracle on the
  engine's own input rows: the stream's relative error is at most 0.0172 a layer and 0.0061 at the median layer; the
  largest single row of any layer is 0.097, inside the 0.106 bound;
- the oracle run on from the engine's embedding rows: the median row's distance grows smoothly from 0.0115 after
  layer 0 to 0.050 after layer 9, 0.119 after layer 19, 0.209 after layer 29 and 0.424 after layer 39 (largest row
  0.614), with no step at any layer: about 10% a layer on top of what each layer adds.
That is the amplification `../precision` section 2b measured (G529: any perturbation grows about tenfold per four
layers once routed sets change; prefix KL 0.32 to 0.36 with top-1 0.90 there). The prediction was wrong in applying
the output-token bound to a 12-row prefix whose continuation the model does not predict (24 of 64 oracle margins are
under 1.0): the 0.05 bound is defined on the five-task output tokens, which this run does not contain. The first
token, where the context is the prompt alone, is inside every bound. The five-task row in the native engine is what
gives the verdict, and is not run here (register candidate).

## Level B, five tasks, native (N5 G544)

The row the step 3 miss above left open: the five-task output tokens of `../precision` (G529: movefn, roman, undo,
unique, weekdays of `../route/seqs10.json`, 7,766 output tokens, the same mask), teacher-forced, with the native
engine's own logits. `q35_levelb_native.py` (`oracle`, `native`, `score`), record `q35_levelb_native.json`, test
`tests/test_q35_levelb.py`.

- **Reference:** the fp32 float oracle over this file's own dequantised weights (`q35_real.py make_oracle`), so the
  difference is the engine's convention and kernels, not the weight format. G529's row kept no per-token oracle
  figures and was made on the original fp32 weights, so the oracle side is recomputed (CPU, 16,955 rows, layer by
  layer over the tasks).
- **Engine:** a new diagnostic driver command, `carthage-native tfdump` (`R`, `P ids`: a prefill, the last row's
  logits; `S ids`: one-row passes, every row's logits). On the tiny model its rows are the kernel reference's bytes in
  both schedules and with a chunk of 4 (`tests/test_q35_levelb.py`).
- **serve** (the gated mode, what a served conversation runs): every prompt piece a prefill at the default chunk of
  512, every output token after a piece's first a one-row pass; the last output token of a turn is fed with the next
  prompt piece. 9,214 rows in 50 prefills (the largest 1,301 rows, none under 17) and 7,726 one-row passes [calc].
- **rows** (the mode of `tfscore`, one task: unique, 1,731 one-row passes): every position has logits, so the prefix
  and the prompt are scored too, and the pair with serve says whether the prefill's reassociation (G540: 0.19 of the
  largest logit on a 20-row pass) matters for the gate. In serve the prefix and the prompt cannot be scored: the head
  runs on a prefill's last row only.
- **Gate** (docs/GATES.md G1, fixed in G529): the upper 95% bound (t-interval over the five task means) of the mean
  delta-NLL on output tokens at most +0.05 nats. Prefix and prompt KL are reported, not gated.

### Prediction [calc], written before the run

| figure | predicted | from |
|---|---|---|
| output delta-NLL, pooled, serve | about +0.005 nats | G529's row: +0.0037 (two-task row: +0.0053) |
| its upper 95% bound | at most +0.05 (expected under +0.015) | G529: +0.0061 |
| output KL, pooled | about 0.003 | G529: 0.0029 |
| output top-1 agreement with the oracle | at least 98% | G529: 94.5% over all positions, the prefix's 90% included |
| prefix KL (rows, unique) | about 0.3, top-1 about 90%, not gated | G529: 0.32 to 0.36 |
| serve against rows, unique, output delta-NLL | differ by under 0.01 nats: the mode does not change the verdict | G529 section 2b: a 1e-6 perturbation gives output KL 0.0005 |
| engine: launches, device memory, bytes | unchanged (no engine code changes; the command drives `prefill` and `decode_logits`) | - |
| engine process | load about 52 s, peak RSS about 21 GiB, 9,457 one-row passes at about 44 ms = 7 min, prefills 2 to 4 min [estimate] | the step 3 runs above |
| oracle | 16,955 rows x 40 layers at about 1 ms a row-layer plus the dequantisation: 15 to 27 min, peak RSS under 20 GiB | the step 3 oracle runs |

Numerics tier: none changes (a diagnostic command; byte_identical for every shipped path). A figure off by more than
15% of the gate (0.0075 nats) from its prediction, or a failed gate, is drilled down (per task, by the oracle's margin
and entropy, by layer) before any claim. Nothing is tuned to pass.

### Measured (2026-11-18, `q35_levelb_native.json`)

**The gate passes: the upper 95% bound of the output-token delta-NLL is +0.0107 nats against +0.05** (serve mode,
7,766 output tokens, engine against the fp32 oracle over the same file's weights). G544's open question is settled:
the 1.02-nat miss of step 3 was the prefix-like row it was measured on, not the engine.

| task | output tokens | delta-NLL (nats) | KL | top-1 agreement | oracle NLL |
|---|---|---|---|---|---|
| movefn | 1,185 | +0.0067 | 0.0041 | 99.07% | 0.095 |
| roman | 968 | +0.0083 | 0.0052 | 99.48% | 0.119 |
| undo | 3,539 | +0.0016 | 0.0036 | 99.07% | 0.147 |
| unique | 286 | +0.0092 | 0.0093 | 98.95% | 0.035 |
| weekdays | 1,788 | -0.0022 | 0.0046 | 99.16% | 0.149 |
| pooled | 7,766 | +0.0026 | 0.0043 | 99.14% | 0.132 |

Mean of the task means +0.0047, sd 0.0048, t-interval [-0.0013, +0.0107]; cluster bootstrap of the pooled mean
[-0.0002, +0.0079]. The engine's top-1 is the gold token on 94.8% to 98.6% of a task's output tokens, the oracle's on
95.0% to 98.3%: within 0.4 points on every task.

| figure | predicted [calc] | measured | verdict |
|---|---|---|---|
| output delta-NLL, pooled, serve | about +0.005 | +0.0026 | held (off by 0.0024, the rule allows 0.0075) |
| upper 95% bound | at most +0.05, expected under +0.015 | +0.0107 | held |
| output KL, pooled | about 0.003 | 0.0043 | held (1.4 times, with the prefill's reassociation G529's emulation lacks) |
| output top-1 agreement | at least 98% | 99.14% | held |
| prefix KL (rows, unique; 1,237 tokens) | about 0.3, top-1 about 90% | 0.374, top-1 80.9% | KL held; **top-1 missed**, see below |
| serve against rows, unique, output delta-NLL | differ by under 0.01 | +0.0092 against +0.0009: 0.0082 | held, by one token, see below |
| engine process | load about 52 s, peak RSS about 21 GiB, 10 to 12 min | 53.6 s, 21.28 GiB, 9.7 min (584 s, 18,671 rows) | held |
| oracle | 15 to 27 min, peak RSS under 20 GiB | 12.7 min (762 s), 16.9 GiB | **time missed low**: the range added a dequantisation cost on top of the 1.05 ms a row-layer that already contained it (678,200 row-layers: 11.9 min [calc]) |

**Does the prefill mode matter for the gate? No.** On `unique`, run both ways, the 286 output tokens differ by
+0.0082 nats in the mean, and one token carries all of it: position 1436, +2.47 nats in serve against +0.02 in rows
(the oracle's margin there is 3.9). Without it the two modes differ by -0.0004; the median token differs by 0.00016.
The gold token keeps or loses the top place the same way in both modes on 99.3% of the tokens. So the prefill's
reassociation (G540) moves single low-margin tokens by nats and the mean by under 0.01: the same verdict, and the
serve figures above are the ones to quote. KL on `unique`: 0.0093 serve, 0.0015 rows.

**Where the difference sits** (serve, by the oracle's own margin and entropy):
- margin of 8 logits or more: 4,859 tokens, delta-NLL +0.0003, top-1 agreement 100%; margin under 0.5: 220 tokens,
  delta-NLL +0.0001, KL 0.038, agreement 75%. The 2,501 tokens with margins of 1 to 8 carry the whole summed
  delta-NLL (106%; the 186 tokens with margins of 0.5 to 1 net to -13%).
- entropy under 0.1 nats: 6,250 tokens, delta-NLL under +0.0011; over 2 nats: 51 tokens, +0.074, agreement 71%.
- the worst 1% of tokens (77) hold 43% of the summed absolute difference; the largest single token is 3.56 nats; the
  quartiles are -0.00015 and +0.00017: a symmetric, heavy-tailed difference with a small positive mean.
- the first output token of a turn (the row a prefill writes; 40 tokens) is not worse as a class in three tasks and
  is in two (weekdays +0.050 against -0.002 for the rest, undo +0.020 against +0.002): too few tokens to conclude.

**The prefix's top-1 miss** (80.9% against about 90%, not gated): G529's 90% was over a 12,003-token row of five
tasks whose prefix is one 1,237-token system text, scored once per task; here the prefix is scored alone, where the
oracle's entropy is 1.23 nats a token, and the weights are the file's W4 on both sides. The prefix delta-NLL is
+0.029 nats with KL 0.374: the distributions differ token by token without the gold token becoming less likely on
average, the amplification of `../precision` section 2b. The prompt tokens of `unique` (208): KL 0.096, top-1 88.5%,
delta-NLL -0.011. A row of all five prefixes was not run (the prefix is the same 1,237 tokens in every task).

Not measured here: the prefix and prompt positions in serve mode (the head runs on a prefill's last row only); the
other four tasks in rows mode; a layer-by-layer split of the 77 worst tokens (the gate holds with margin, so the
drill-down stops at the position classes). No timed row: the engine ran at nice 19 with a load average of 3 to 11.
