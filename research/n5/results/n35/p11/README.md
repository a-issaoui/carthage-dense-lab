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
