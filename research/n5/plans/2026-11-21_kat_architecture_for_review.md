# Carthage serving KAT-Coder-V2.5-Dev: architecture, speed and quality, for outside review

Written 2026-11-21 from the working tree of branch research/n35-kat-oracle (last commit f9600d4a), by reading the
source, the model file's header and the results files. Nothing was built or run for this document.

**Labels.** [code] read in a source or config file. [measured] from a results file, with its date. [calc] arithmetic
from stated inputs. [estimate] a figure with no measurement behind it yet. Only [measured] is fact.
Section 12 lists what a reviewer would expect and is not on record. Register rows (G742, D12 ...) are the project's
issue ids, kept so a finding can be traced.

## 1. The system in one page

| Item | Value |
|---|---|
| GPU | GTX 1650, 4 GB (3,723.5 MiB usable [measured]), memory-bandwidth ceiling 188.1 GB/s [measured] |
| CPU / RAM | i7-10750H, 6 cores / 12 threads, AVX2; 32 GB DDR4 single channel, 17.37 GB/s read by the expert kernel [measured on a sibling 30B model] |
| PCIe | 6.32 GB/s host to device [measured] |
| Model | KAT-Coder-V2.5-Dev, class `qwen3_5_moe`: 40 layers, 34.66 B parameters, 93% of them in experts |
| Model file | one 18.77 GB file, 4.33 bits per weight, plain 4-bit rounding (no calibration) |
| Engine | "Carthage": C++ / CUDA, native server, one request slot, exact greedy decoding |
| Client | an unmodified Claude Code, over an Anthropic-compatible `/v1/messages` |
| Served window | 24,576 tokens (the model's native 262,144 does not fit 4 GB) |

The design in one sentence: all 10,240 experts stay in page-locked host RAM and run on the CPU; everything read on
every token (DeltaNet and attention projections, routers, shared experts, output head, state, K/V) lives in VRAM; the
VRAM left over is a cache of individual experts, so a routed expert runs on the GPU when cached and on the CPU when
not, with the same output bits either way.

Headline numbers [measured, 2026-11-18 and 2026-11-19, details in sections 9 and 10]:
- Decode 32.0 tokens/s at a 4,096-token context, 21.8 at 24,576. llama.cpp on the same machine and model: 18.3 to 18.9.
- A decoded token at 4,096 costs 31.2 ms: CPU experts 17.9 ms (57%), GPU 8.0 ms, the rest 5.3 ms.
- Cold time to first token 16.4 s at 4,031 prompt tokens, 208 s at 24,447; median 3.2 to 3.4 s in served sessions
  with prefix reuse.
- Fidelity against the full-precision model: KL 0.0280 for the shipped file, 0.0076 for the GGUF Q4_K_M.
- Tasks: 26 and 25 of 32 on the development set (llama.cpp: mean 23.6 over eight rows); 5 of 34 on the held-out set.

## 2. The model

### 2.1 Structure [code: the checkpoint's config.json]
| Item | Value |
|---|---|
| Layers | 40. Pattern: three Gated DeltaNet layers (linear recurrent attention), then one full-attention layer, repeated. Layers 3, 7, ..., 39 are attention: 30 DeltaNet + 10 attention |
| Hidden size | 2,048 |
| Attention layers | 16 query heads, 2 key/value heads (grouped-query ratio 8), head dimension 256; an output gate (q projection carries query rows and gate rows) |
| DeltaNet layers | 16 key heads x 128, 32 value heads x 128, convolution kernel 4; recurrence in fp32 |
| MoE block | on every layer: 256 experts, 8 active per token, expert width 512, SiLU; plus one shared expert (width 512) gated by a sigmoid |
| Router | one fp32 matrix [256, 2048] per layer; top-8 with renormalised weights; ties go to the lowest expert index |
| Norm | RMSNorm, eps 1e-6, pre-norm; per-head q/k norms on attention layers; a gated norm inside DeltaNet |
| Positions | RoPE on the attention layers only, on 64 of the 256 head dimensions (partial rotary 0.25), theta 1e7. DeltaNet layers carry no positions |
| Vocabulary | 248,320 rows; embedding and output head are untied |
| Context | native 262,144; the file's RoPE tables stop at 32,768; served at 24,576 |
| Card sampling | temperature 1.0, top-k 20, top-p 0.95, thinking on. Carthage serves greedy with thinking off (section 8) |

### 2.2 Parameters by weight class [calc from the file header's shapes]
| Class | Shape (out x in) | Layers | Parameters |
|---|---|---|---|
| experts (gate, up, down) | 256 x 3 x 512 x 2,048 | 40 | 32,212 M |
| head | 248,320 x 2,048 | 1 | 509 M |
| embed | 248,320 x 2,048 | 1 | 509 M |
| dn_qkv (DeltaNet q, k, v) | 8,192 x 2,048 | 30 | 503 M |
| dn_z (DeltaNet gate) | 4,096 x 2,048 | 30 | 252 M |
| dn_out | 2,048 x 4,096 | 30 | 252 M |
| shared expert (gate, up, down) | 3 x 512 x 2,048 | 40 | 126 M |
| q, q_gate, o (attention) | 4,096 x 2,048 each | 10 | 84 M each |
| k, v (attention) | 512 x 2,048 each | 10 | 10 M each |
| router (fp32) | 256 x 2,048 | 40 | 21 M |
| Total | | | 34,655 M |

The eight "dense classes" used below are dn_qkv, dn_z, dn_out, q, q_gate, k, o and shared: 1.39 B parameters, 4% of
the model, but read in full on every token.

## 3. The model file

### 3.1 Container [code]
Magic `CBIN0001`, a JSON header, then 256-byte-aligned blobs. The header lists every tensor (offset, bytes, dtype,
shape), the quantisation per class, the features a reader must support, and sha256 hashes of the source shards,
tokenizer and chat template. The loader validates every dimension and the exact tensor set per layer. The file's own
hash is checked by a separate verify command and **not at server start** (G753).

### 3.2 Quantised linear [code]
`w[k, n] = scale[g, n] * code[k, n] + offset[g, n]`, with `g = k // group`; the group runs along the input dimension.
Scales and offsets are fp16, one pair per (group, output row). Activations into every quantised linear are INT8, one
scale per 64-wide chunk of the input vector; outputs are fp16.

| Width | Codes | Bytes per weight incl. scales at group 128 / group 64 [calc: bits / 8 + 4 / group; W8: 1 + 2 / group] | Kernel support |
|---|---|---|---|
| W4 | unsigned 4-bit, asymmetric (scale and offset) | 0.53125 / 0.5625 (the shipped file is group 128: an expert slot is 3,145,728 weights x 0.53125 = 1,671,168 B) | every path, all fused launches |
| W5 / W6 | the W4 nibble plus a separate plane of 1 or 2 high bits | W5 0.65625 / 0.6875; W6 0.78125 / 0.8125 | a separate kernel family; no fused pair or three-way launch, no load-time tuning; dense classes only |
| W8 | signed int8, symmetric (scale only) | 1.0156 / 1.031 | every dense path |

Experts are W4 only (group 64 to 256). The embedding must be W8. The converter today writes only W4 or W8.

### 3.3 What the shipped file uses [measured: header of the file]
Every class is **W4, group 128, asymmetric, plain min/max rounding**, except the embedding and attention v, which are
W8 symmetric. No importance weighting, no error-minimising search, no GPTQ. 4.33 bits per weight on average
(the GGUF Q4_K_M: 4.94, with an importance matrix and 6-bit / 8-bit on several classes).

| Tensor group | Bytes in the file | Where it lives at run time |
|---|---|---|
| experts, 40 x 256 slots of 1,671,168 B | 17,112.8 MB | page-locked host RAM; a cached subset also in VRAM |
| embedding (W8) | 516.5 MB | host RAM |
| output head (W4) | 270.2 MB | VRAM |
| dn_qkv / dn_z / dn_out | 267.4 / 133.7 / 133.7 MB | VRAM |
| q, q_gate, o | 44.6 MB each | VRAM |
| k (W4) / v (W8) | 5.6 / 10.6 MB | VRAM |
| shared experts | 66.8 MB | VRAM |
| routers (fp32) | 83.9 MB | VRAM |
| DeltaNet fp32 tensors, RoPE tables, norms | about 37 MB | VRAM |
| Total | 18,772.6 MB | |

**Expert slot.** Each expert is one contiguous slot: its three weight matrices as two 4-bit codes per byte, then their
scales and offsets, already in the layout the CPU kernel reads. The loader copies slots into host memory with no
conversion; the GPU cache and the prefill path read the same bytes.

### 3.4 Converter [code]
`tools/convert_q35.py` reads the original bf16 checkpoint, refuses anything it does not recognise, plans the whole
file layout, quantises class by class, writes, hashes and verifies. Options: per-class width and group; an
importance-weighted scale search (W4 only; weighted least squares over a grid, the method of llama.cpp's
`make_qkx2_quants`); GPTQ on the dense classes from Gram matrices; a named row from a plan file. The shipped file took
about 9 s per layer and 2.6 GiB peak RSS [measured]. Calibration text is general only (wikitext-2 train and the
engine's own source), 16,384 tokens; 10,235 of the 10,240 experts are reached by it.

## 4. Memory placement

### 4.1 VRAM budget at the served window [calc, checked against one measurement]
| Item | MiB | Depends on context |
|---|---|---|
| Resident weights (head, dense classes, shared experts, routers, fp32 tensors, RoPE rows) | 1,088 | no |
| K/V cache, fp16, the 10 attention layers only: 20,480 B per position | 480 at 24,576 (80 at 4,096) | linear |
| DeltaNet state, fp32: 32 x 128 x 128 per layer plus a convolution window | 62.8 | no |
| Expert cache, one block per expert (1.59 MiB) | 1,348 blocks = 2,148 at load; 1,060 blocks at a full window | shrinks as K/V grows |
| Scratch [calc, the VRAM model's own items]: common 32, DeltaNet rows 40, expert path 88 (of it the prefill ring of 32 blocks: 51), expert tables 2 | 162 | no |
| CUDA context | 53.9 [measured] | no |
| Peak | 3,578 [measured], 3,545.9 predicted (0.9% off): 1,088 + 480 + 64 + 162 + 53.9 + 1,060 x 1.594 = 3,537.5, plus 8 of allocator rounding | cap 3,600 |

K/V and the expert cache share one slab. K/V grows from the bottom in steps of 1,024 positions (a chosen value, not
measured: G394) and evicts the cache blocks above it, so a short conversation has more experts cached. Every 1,024
positions of K/V costs 20 MiB, about 12.5 expert blocks [calc]. About 1.7 GiB is left after the resident weights to
split between K/V and the cache.

### 4.2 Host RAM [measured]
16.04 GiB resident when ready (15.94 GiB of experts, page-locked, 2 MiB-aligned with a huge-page request, registered
with the driver so uploads read from it directly); 20.5 to 21.0 GiB peak during load. Prefix-reuse snapshots of the
DeltaNet state are 62.8 MiB each in pinned host RAM and use no VRAM.

### 4.3 Bytes read per decoded token [calc from the cost model and the header]
| Term | MB per token | Medium |
|---|---|---|
| Routed experts: 40 layers x 8 x 1.67 MB | 534.8 | host RAM for misses, VRAM for cache hits |
| at the measured hit share of 44.8% | about 295 host + 240 VRAM | |
| DeltaNet projections (dn_qkv, dn_z, dn_out) | 534.8 | VRAM |
| Output head | 270.2 | VRAM |
| Attention q, q_gate, k, v, o | 149.9 | VRAM |
| Routers | 83.9 | VRAM |
| Shared experts | 66.8 | VRAM |
| DeltaNet state, read and written | 131.7 | VRAM |
| K/V | 83.0 at position 4,051; 501.1 at 24,467 | VRAM |

Two checks of this model [measured]: with an empty cache, CPU experts take 31.5 ms against 30.79 predicted
(534.8 MB at 17.37 GB/s); decode at 4,096 is 32.04 tokens/s against 32.3 predicted.

## 5. Decode: one token, step by step [code]

The pass is always eager for this model: CUDA graph replay is off because routing synchronises with the host on every
layer.

1. **Embedding.** The token's W8 row is uploaded from host RAM.
2. **DeltaNet layer (30 of 40).** RMSNorm; quantise the hidden row to INT8 once; one fused launch computes dn_qkv and
   dn_z together; gates, convolution, the recurrent state step and the gated norm in fp32; quantise; dn_out; residual
   add. Eight launches per layer.
3. **Attention layer (10 of 40).** RMSNorm; quantise; one fused three-way launch for q, k and v; one launch does the
   per-head q/k norms, the partial RoPE and the K/V write; q_gate; the attention kernel; multiply by the sigmoid
   gate; quantise; o; residual add. The decode attention kernel uses 8 warps per head, each walking every eighth
   position with an online softmax; past position 1,024 a split-in-two variant is used.
4. **MoE tail (every layer).**
   - Router: two launches (logits, then softmax and top-8).
   - The 8 expert ids, their weights and the hidden row are copied to the host.
   - Routed experts that are in the VRAM cache run on the GPU: six launches per layer, for all of that layer's cached experts together (quantise, gate, up, SiLU-multiply,
     quantise, down). These kernels reproduce the CPU kernel's arithmetic bit for bit, including a port of glibc's
     `expf` checked on all 2^32 inputs.
   - The other routed experts run on the CPU: AVX2 integer accumulation under OpenMP, each output column summed by
     one thread in a fixed order, so the result does not depend on the thread count. Meanwhile a GPU kernel spins on
     a flag in pinned memory, which keeps the GPU stream ordered without a blocking synchronise. The CPU work of one
     layer is deferred and overlapped with the GPU work of the next.
   - The summed fp32 result is uploaded and rounded to fp16 once; the gated shared expert is added.
5. **Cache policy.** Per (layer, expert) use counts, halved every 128 tokens. A missed expert whose count exceeds the
   least-used cached block's by 3 replaces it: one 1.67 MB upload from pinned memory, queued behind the layer. Only
   one-token passes drive placement, and the policy is deterministic in the token sequence. The margin and half-life
   were tuned on a sibling 30B model; no sweep on this model. There is no look-ahead prediction.
6. **Final norm, output head (W4, 270 MB), argmax** on the device; four bytes come back with the one stream
   synchronise of the token.

Per token [measured with nsys, 2026-11-18]: **966 kernel launches, 41 event waits, 1 stream wait**, equal to the
prediction; 1,239 launches when every layer has cached experts (1,206 predicted).

**Threads.** The engine's default is half the logical CPUs (6 of 12). A source comment records 36.7 ms per token with
6 threads against 49.7 with 12 on an earlier build. The server binary does not call the per-machine thread tuner that
the command-line binary uses; the thread count of the served process is not verified (section 12).

## 6. Prompt processing (prefill) [code]

- The prompt is processed in passes of 512 rows, cut at absolute multiples of 512.
- Linears switch from the one-row (GEMV) family to a tiled GEMM above 16 rows (128 x 64 tiles).
- MoE: from 48 rows a pass is batched per expert; every expert that is not cached is streamed from host RAM to VRAM
  in execution order through a ring of 32 buffers on a second copy stream, ahead of the compute. Up to three
  consecutive passes share one expert stream per layer, so each streamed expert is copied once for the group.
- Attention: a tiled "flash" kernel for head dimension 256.
- DeltaNet: a chunked form of the delta rule (chunks of 16 or 32 rows) replaces the serial step.
- The head runs only for the last pass.
- A row's output depends on its row class (1 to 16, 17 to 47, 48 and more rows), which is why pieces are cut on a
  fixed grid: a reused prefix must give every row the class a fresh prefill gives it.

**Prefix reuse.** DeltaNet state cannot be rolled back by position the way a K/V cache can. The engine therefore keeps
whole-state snapshots at every multiple of 512 rows in pinned host RAM and restores the deepest one whose token ids
match the new prompt exactly; then it processes the rest. A restore costs 10.4 ms [measured]. In a served row, 87% of
prompt tokens were restored (1.65 M of 1.89 M) [measured]. Open defect: generated answer rows are not snapshotted and
are processed again on the next turn (G623).

**Compaction** is the client's. The server steers it by the declared window and by the exact "prompt is too long"
error text that Claude Code's reactive compaction reads. A compacted prompt is a new prefix, so reuse starts over.

Cold prefill at 24,447 rows takes 208.4 s [measured, 2026-11-18]: attention 99.4 s (48%), linears 43.8 s, MoE 27.4 s,
DeltaNet step 26.3 s, idle 5.8 s.

## 7. Kernel selection, numerics and determinism [code]

- **Selection.** One launcher picks the linear kernel by row count, by the GPU's multiprocessor count and by measured
  occupancy. For one-row launches a load-time tuner times the byte-identical candidates (7 rounds, rotated order; a
  candidate wins only by more than twice the round-to-round range) and caches the choice per GPU, driver and binary.
  As read, its shape list covers q, k, v, o, expert shapes and the head, and **omits dn_qkv, dn_z, dn_out, q_gate and
  the shared experts**, which would then run on the default rule (not confirmed: section 12).
- **Dispatch table.** `research/n5/dispatch.json` records every selection condition: 220 entries, each with its
  numerics class against a named reference: byte_identical 95, reference 93, reassociation 22, precision 10. A test
  fails when a condition in the source changes without the table; a second test runs models under nsys and checks
  which kernels actually launch.
- **Order of arithmetic is pinned** with explicit fused-multiply-add and multiply intrinsics in the GEMV, DeltaNet and
  gate kernels; the CPU expert object is built with floating-point contraction off.
- **The output does not depend on** thread count, on which experts are cached, or on the tuner's choice. The three
  places where a different row count gives different (reassociated) sums are recorded and are selected only by stable
  inputs.
- **Greedy rule.** First index of the largest logit, on device and on host alike.
- **Measured:** 222 requests with identical inputs gave 222 identical outputs across two rows. Engine against a float
  oracle over its own 4-bit weights: +0.0026 nats, so the fidelity loss is the quantisation, not the engine.
- **Workflow gate.** One tool runs build, lint, the affected tests, a compute-sanitizer smoke and an interleaved
  timed A/B, and gives one verdict.

## 8. Server layer [code]

- `carthage-server`, C++, one generation at a time, loopback by default, API key required. Endpoints include
  `/v1/messages` and `/v1/messages/count_tokens`.
- Served command: window 24,576, reuse grid 512, max output 4,096 tokens, greedy forced, thinking off, VRAM cap
  3,600 MiB.
- **Request to prompt.** The Anthropic request is mapped to messages and tools and rendered by a native renderer of
  the model's own chat template (a Jinja subset; unsupported constructs are refused). On 265 recorded requests the
  native rendering and tokenisation are identical to the reference [measured]. The client's per-version billing line
  is dropped from the system prompt because it would break prefix reuse. Forced tool choice is refused (there is no
  constrained decoding).
- **Tool calls.** The call syntax (`<tool_call>` with `<function=NAME>` and `<parameter=KEY>`) is detected from the
  template. Parsing is fail-closed: a call is never guessed or repaired. It must name a known tool with its required
  properties and top-level types, or it is rejected under one of nine counted reasons. A call is emitted only when
  the reply ends.
- **Truncated calls.** A reply cut by the token limit inside a call is replaced in later prompts by a short stable
  mark, and a note tells the model the call was cut (at most twice; that count is not measured).
- **Default-on rules, each with the measurement that put it there:**

| Rule | What it does | Evidence [measured] |
|---|---|---|
| Repeated turn | a turn identical to an earlier one: text kept, calls dropped, a notice added, the turn ends | on 7 looping tasks: 5 solved in 856 s, against 3 in 1,666 s and 4 in 1,454 s for two alternatives |
| Hold before any edit | if nothing was edited yet, the identical answer is served again with a reminder, up to 5 times | 18 turns ended before any edit in 344 task runs; 0 of 18 passed |
| Repeat inside a reply | stops a reply that repeats a block inside itself | 3,111 recorded replies |
| Duplicate calls | drops duplicate calls inside one reply | 62 copies in 58 of 1,666 replies |
| Stagnation note | same call, same result, no edit and no new command between: a note on the tool result says so | 26 and 25 of 32 with it, 24, 24, 23 without |

- **Off:** a pre-stop review that asks the model to check its work before ending (a check written by the same model
  repeats its blind spots: G738); sampling; thinking.
- **Known limits:** edits made through the shell are not seen by the rules that ask "was anything edited" (5.7% of
  runs, G735); one malformed call drops the valid earlier calls of the same reply (G673); the request's `max_tokens`
  is clamped silently to the room left.

## 9. Speed [measured unless marked]

Main trace: 2026-11-18, commit 0bec27ec, 128 timed tokens per row, window 24,576.

| Quantity | Context 4,096 | Context 24,576 |
|---|---|---|
| Decode tokens/s | 32.04 (predicted 32.3) | 21.76, one row only (predicted 29.2: a 25.5% miss) |
| Token time, median / p10 / p90 | 30.9 / 27.7 / 35.1 ms | 45.8 / 42.8 / 49.1 ms |
| GPU before the sync / CPU experts / rest | 8.0 / 17.9 / 5.3 ms | 17.5 / 22.7 / 5.7 ms |
| Cold time to first token | 21.3 s (16.4 s on 2026-11-19 after prefill work) | 208.4 s |

- Repeat spread at 4,096 is 13.8%; short-prompt rows range 29.5 to 37.0 tokens/s (coefficient of variation 9.2%).
- **The long-context miss is the decode attention kernel:** 11.7 ms against a K/V read model of 3.1 ms, an effective
  42 to 44 GB/s where the ceiling is 188 GB/s. The cause recorded is each warp's serial walk over positions. After
  recalibration the model gives 24.8 against 21.76 (+14%); a further 4.8 ms of CPU expert time at long context is
  unexplained (G615).
- **No expert cache at all:** 24.1 tokens/s. The cache is worth about 8 tokens/s at a 44.8% hit share.
- **Served sessions** (2026-11-19): median decode 32.3 to 32.5 tokens/s, median time to first token 3.2 to 3.4 s,
  peak VRAM 3,588 MiB. llama.cpp on the same machine: 18.3 tokens/s, 4.1 s, 3,136 MiB. Native decode is about 1.7 to
  1.8 times faster [calc].
- **Bandwidth floor.** The project's rule is that decode reaches 85 to 90% of the GPU's memory-bandwidth ceiling.
  **No such share is on record for this model.** At short context the binding term is not the GPU at all: 57% of the
  token is CPU expert time bound by single-channel RAM.
- **Largest speed lever in the plans** [calc]: with knowledge of each expert's next use, the hit share would be 67 to
  71% against 44 to 48% today, giving 38.5 to 46 tokens/s against 33. Prediction across layers and a least-stale
  eviction policy are planned in replay first; neither is in the engine.
- **A cost already measured for wider dense weights:** a candidate file with the eight dense classes at 8 bits took
  644 MiB more VRAM, cut the cache from 1,348 to 944 blocks and the hit share from 47.6% to 31.6%, and decode fell
  from 32.0 to 24.8 tokens/s. So on this machine, bytes added to resident weights cost speed mainly by shrinking the
  expert cache, more than by the extra bytes read.

## 10. Quality [measured unless marked]

### 10.1 Fidelity against the bf16 model (7,766 generated tokens, 5 agent tasks outside the fit set)
| File | Delta NLL (nats) | KL | Top-1 agreement |
|---|---|---|---|
| Shipped file (4.33 bits) | +0.0173 | 0.0280 | 97.48% |
| GGUF Q4_K_M (4.94 bits) | -0.0036 | 0.0076 | 98.78% |
| Candidate, dense classes at 8 bits + search on experts and head (not shipped: too slow) | +0.0017 | 0.0080 | 98.53% |

Caveat: the scored tokens were generated by the GGUF, which biases its delta NLL low; KL is not affected (G655).
The worst 1% of tokens carry 35% of the shipped file's loss.

### 10.2 Where the loss sits, by token type (KL)
| Span | Shipped | GGUF | Share of the shipped KL |
|---|---|---|---|
| Call tags | 0.0045 | 0.0036 | 3% |
| Tool name | 0.0266 | 0.0070 | |
| Parameter key | 0.0166 | 0.0075 | |
| Edit strings | 0.0264 | 0.0110 | 21% |
| Other parameter values | 0.0350 | 0.0072 | 61% |
| Prose | 0.0784 | 0.0156 | 12% |

The loss is in content (what goes inside a call and in prose), not in the call structure.

### 10.3 Conversion experiment in progress (G742)
Scored on the fit tasks (8,905 positions; a different sample from 10.1, so 0.0217 here against 0.0280 there for the
same shipped file). All rows change only the eight dense classes unless stated.

| Row | KL |
|---|---|
| Shipped | 0.0217 |
| Error-minimising search on every 4-bit class incl. experts and head | 0.0162 |
| GPTQ, group 128 | 0.0214 |
| GPTQ, group 64 | 0.0136 |
| GPTQ, group 64, activation-ordered | 0.0157 |
| the same, more damping | 0.0163 |
| the same, dn_qkv at 8 bits | 0.0151 |
| Eight dense classes at 8 bits | 0.0078 |

Readings so far: GPTQ at group 128 gives nothing; the gain at group 64 may come from the smaller group, not from
GPTQ; the rows differ by less than their task-to-task spread. With the dense classes at 8 bits the remaining 0.0078 is
the experts and the head, so that is the floor for any dense-only change. Round 2 (running) separates group 64 from
GPTQ and adds the search on experts and head to every row. Rule fixed before the run: convert at or under 0.0125;
cancel the group-64 work if no row is under 0.0150.

Known speed costs of the candidates [code]: group 64 adds 6% to the dense bytes (4.25 to 4.5 bits); mixing group 64
with a group-128 v loses the fused three-way launch on the 10 attention layers (G749). 5-bit and 6-bit dense classes
are to be scored next. Their costs [estimate, scaled from the 8-bit candidate above]: 5 bits adds about 160 MiB of
resident weights (about 95 cache blocks), 6 bits about 320 MiB (about 190 blocks); both lose the fused pair and
three-way launches as the kernels stand.

### 10.4 Agent tasks
Harness: one `claude -p --bare` per task with tools Bash, Read and Edit, in a bubblewrap box with no network except a
relay to the server; 375 s per task; scored by hidden tests the agent never sees. Development set "E2E-2": 32 Python
tasks, on which the server rules were tuned.

| Rows | Solved of 32 |
|---|---|
| Native, first served rows | 20, 20 |
| Native, with prompt variants | 22, 21, 22 |
| Native, no restrictions on the agent | 24, 24, 23 |
| Native, plus the stagnation note (current defaults) | 26, 25 |
| llama.cpp with the GGUF, eight rows | 26, 24, 23, 23, 26, 22, 23, 22 (mean 23.6, sd 1.6) |

With 32 tasks, a difference of one or two is inside the 95% interval. Five tasks fail in every native row.

**Held-out set** (34 Python exercises from the Aider polyglot benchmark, run once, never used for diagnosis): the
frozen current configuration scored **5 of 34 with 10 timeouts**, against a prediction of 9. Earlier rows: 8 of 34
with prompt variants, 5 of 34 baseline. The gain on the development set did not transfer (G744). A second development
set in other languages (Go, Rust, and in the working tree C++, Java and JavaScript) is being built so that mechanisms
can be diagnosed on tasks that are neither set; no row has run on it yet.

**Repeatability.** Two rows with the same binary and flags: 20 of 32 tasks are byte-identical. The other 12 diverge
through text the client produces (directory timestamps, the order of parallel tool results, test durations). No
identical request ever got a different answer (G740).

## 11. Open problems, by weight

| Area | Problem |
|---|---|
| Agent quality | Development-set gains do not transfer to held-out tasks (G744). |
| Agent quality | Greedy with thinking off is outside the vendor's intended regime of sampling with thinking; not yet measured on this engine (G748). |
| Fidelity | Shipped file KL 0.028 against 0.0076 for the GGUF; the loss is in content tokens (G742, G741). |
| Decode speed | 57% of a token is CPU experts bound by single-channel RAM; cache hit share 45% against a 67 to 71% ceiling with next-use knowledge. |
| Decode speed | Attention kernel at long context reads K/V at 42 GB/s of 188 (G604); decode falls from 32 to 22 tokens/s. |
| Decode speed | 966 launches and 41 event waits per token; graph replay is off for this model. |
| Prefill | Attention is 48% of a cold 24k prefill; generated rows are re-processed each turn (G623). |
| Context | 32k and 64k windows are estimates only; 64k needs an INT8 K/V cache this model family does not have (G626). |
| Server | Shell edits unseen by the edit-aware rules (G735); one malformed call drops its valid siblings (G673). |
| Integrity | The model file's hash is not checked at server start (G753). |
| Tuning | Cache margin 3 and half-life 128 come from another model; K/V step 1,024 is a chosen value (G394). |

## 12. Not on record (do not assume)

1. Decode as a share of the bandwidth ceiling for this model (the D12 rule has dense-model figures only).
2. A timed trace of the current binary (built 2026-11-21); the newest timed traces are from 2026-11-18 and -19.
3. Decode at 24,576 rests on one row, with no repeat spread. Nothing is measured above 24,576.
4. The thread count the served process actually runs with (default 6; the tuner is not called by the server binary).
5. Whether the load-time tuner covers the DeltaNet, q_gate and shared-expert shapes.
6. Whether the huge pages requested for the expert blocks are granted.
7. A perplexity or GSM8K gate for this model: none exists; the quality gates are the fidelity bound and the task rows.
8. The upstream revision of the checkpoint (not recorded in the file).
9. The llama.cpp decode figure appears as 18.9 and 18.3 tokens/s from two different measurements, not reconciled.
10. The 26 to 28 token difference between native and llama.cpp prompt lengths on the same request is unexplained.
