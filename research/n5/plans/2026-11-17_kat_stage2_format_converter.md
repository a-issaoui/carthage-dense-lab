# Plan: stage 2 of the KAT engine - `qwen3_5_moe` in the .cbin format and its converter

Status: design, 2026-11-17, reviewed once by an independent subagent the same night (the panel is unreachable and the
Codex quota returns 2026-11-18 08:24): its corrections are applied below and listed in the last section (G506). Register: G430 (master), G478-G480, G483, G487, G490-G498, and G499-G503
(this design's findings). Source: a read-only study of tools/convert.py, native/engine_load.cu, runtime/engine.py,
tools/carthage_cost/moe.py and docs/FORMAT.md, file:line below. Numbers are [calc] from the checkpoint's safetensors
headers unless marked.

## Three findings that change the outline of 2026-11-16
- **The converter cannot be extended in place.** tools/convert.py:49 dumps a loaded `CarthageEngine`, which refuses the
  family (runtime/engine.py:718) and needs CUDA; runtime/engine.py has no .cbin reader. Stage 2 is a direct
  checkpoint-to-file path.
- **A streaming writer makes the 20-21 GB peak unnecessary.** Every blob size follows from the config and the widths,
  so offsets are known before any weight is read. Predicted peak RSS: at most 3 GB.
- **The oracle is 40 times cheaper than the outline assumed.** research/n5/results/n35/route/run.json: 444.1 s for
  9,611 tokens through all 40 layers [measured], so 46 ms per token. End-to-end KL per tensor class is affordable.

## 1. Header and directory
Magic and `format: 1` stay; the layout is unchanged and `requires` is the documented mechanism (docs/FORMAT.md:42-45).

| Key | Value |
|---|---|
| `requires` | `["layer_types", "attn_gate", "partial_rotary", "moe_cpu_slots", "f32_norms"]` |
| `config.layer_types` | `"deltanet"` or `"attention"` per layer; `deltanet_layers` is popped like `raw` (convert.py:141) |
| `config.dn_*`, `attn_gate`, `rotary_dim`, `norm_offset` | `ModelConfig` field names, emitted by `asdict` (convert.py:140) |
| `config.eos_token_ids` | `[248046, 248044]` from generation_config.json (G478) |
| `config.moe` | the existing keys plus `"layout": "cpu"` and `"symmetric"`; `offs` are the nine offsets of `raw_off_` (engine_load.cu:548-553) |
| `tensors[name].sha256` | optional, ignored by old readers |
| `quant` (optional) | `{table_sha256, classes: {class: {bits, group, symmetric}}}` |
| `source` | `{shards: {file: sha256}, config_sha256, revision: null}` |

Old readers, verified in the code:
- The native loader checks `format` at native/engine_load.cu:45, then refuses every `requires` entry by name at :49-54,
  before `model_type` is read (:63). Without `requires` it would still refuse at :75-80. Unknown config keys are ignored.
- Refusals the new reader must lift: rotary outside NeoX (:124), W4-only experts (:153-154), fp16 norms.
- Every other reader ignores `requires`. tools/carthage_cost/moe.py:78-98 (`symmetric_experts`) would misread
  CPU-layout slots through `offs` without an error, so it changes in the same commit.
- The BPTS loader refuses for lack of `bpts` (engine_bpts.cu:479).

## 2. Tensor inventory
Default width: W4 asymmetric, group 128, unless stated.

| Source (count) | Stored name, shape | Transform | Default | Reader | Bytes |
|---|---|---|---|---|---|
| experts gate / up / down (10,240 x 3) | `layers.i.experts` [256, slot] u8 | quantise, CPU layout | W4 | CPU path, cache | 17,112,760,320 (slot 1,671,168) |
| shared expert (40 x 3) | `sh_gate`, `sh_up`, `sh_down` | none | W4 | GPU | 66,846,720 |
| `mlp.gate` (40) | `router` [256, 2048] f32 | bf16 to f32, exact | fixed | GPU | 83,886,080 |
| `shared_expert_gate` | `sh_router` f32 | flatten, exact | fixed | GPU | 327,680 |
| `q_proj` [8192, 2048] (10) | `q` and `q_gate`, each [4096, 2048] | split per head: rows [0, 256) query, [256, 512) gate | W4 | GPU | 89,128,960 |
| `k_proj`, `v_proj`, `o_proj` (10) | `k`, `v`, `o` | none | W4 | GPU | 55,705,600 |
| `in_proj_qkv`, `in_proj_z`, `out_proj` (30) | `dn_qkv`, `dn_z`, `dn_out` | none | W4 | GPU | 534,773,760 |
| `in_proj_a`, `in_proj_b` (30) | `dn_a`, `dn_b` [32, 2048] f32 | exact | fixed | GPU | 15,728,640 |
| `conv1d` [8192, 1, 4] | `dn_conv` [8192, 4] f32 | squeeze; tap 3 is the current token | fixed | GPU | 3,932,160 |
| `A_log`, `dt_bias`, DeltaNet `norm` | `dn_A_log`, `dn_dt_bias`, `dn_norm` f32 | raw; no `exp` at conversion; the gain is plain w | fixed | GPU | 23,040 |
| layer, final, q / k norms | existing names, f32 | 1 + w computed in fp32 | fixed | GPU | 684,032 |
| `lm_head` | `lm_head` | none | W4 | GPU | 270,172,160 |
| `embed_tokens` | `embed` | none | W8 g128 | host | 516,505,600 |
| RoPE | `rope_cos`, `rope_sin` [max_len, 64] f32 | theta 1e7 | fixed | GPU | 16,777,216 at 32,768 |

- The attention gate is not called `gate`: convert.py:117 uses that name for the dense MLP.
- Default set (measured, S3: every class W4 group 128, the embedding and attention v W8): resident 1,090.1 MiB; file
  18,772.3 MB (17.48 GiB), excluding the header and padding. All classes at W4 was 1,085.3 MiB and 18,767.3 MB.
  The review reproduced the f16 version of every figure (resident 1,079,626,240 B, file 18,708,892,160 B); the four
  f16 classes are now f32 (+58.4 MB, about 35 cache blocks) because f16 is not exact for them (see the review).
- `config.moe.offs` order: index 3 x part + field, part in (gate, up, down), field in (weights, scales, offsets), as
  native/engine_load.cu:164 and tools/carthage_cost/moe.py:95-96 read it (the loader's `raw_off_` uses another
  order: weights of the three parts first).

| Variant | Change against the default |
|---|---|
| Head W8 g128 | +234.9 MiB, 147 cache blocks |
| DeltaNet projections W8 | +465 MiB, 292 blocks |
| Attention W8 | +126 MiB |
| Shared expert W8 | +58 MiB |
| Experts symmetric g128 | 1,622,016 B per slot, 503 MB less host RAM |
| Experts asymmetric g64 | 1,769,472 B per slot, 1,007 MB more host RAM |

Symmetric g64 costs exactly the planning figure, 1,671,168 B.

## 3. The sensitivity protocol
Emulation: `FloatOracle` with a per-name weight transform that returns the dequantised fp32 weight, run with
`ram_budget_mb`. Sample: research/n5/results/n35/route/seqs10.json (10 tasks, 30,813 tokens): fitted on 5 tasks,
confirmed on the other 5; the shared 1,238-token prefix is scored once. S1 (2026-11-17) used the tasks `validate` and
`median`; S2's fit tasks are named in its script before it runs. S1's metric is the local one: the class's branch-output
error relative to the residual stream at that layer, root-sum-squared over layers (results: research/n5/results/n35/sens).

| Stage | Metric | Scope | Cost [calc] |
|---|---|---|---|
| S0 | relative Frobenius error per tensor | all resident tensors; 16 experts per layer; W4 symmetric / asymmetric at g64 / g128, W8 | minutes |
| S1 | relative branch-output error per layer and class, from captured layer inputs | 4,096 tokens; `dn_qkv` also as its q, k, v parts | about 1 h |
| S2 | paired delta-NLL and KL with only that class quantised | fit tasks, 12-14k tokens run for about 8k scored, the head included | 4.5-5.5 h for 26 runs [estimate], plus expert quantisation; the first run's wall time re-predicts the rest |
| S3 | the chosen set and its one-notch neighbours | held-out tasks; delta-NLL by position on `undo` (5,601 tokens) | about 1 h |

Rule:
- Superseded by S2's result (FIXES G516: class losses are not additive, ratio 0.46): whole sets are compared on the
  held-out tasks, paired against all classes at W4, and the default is the cheapest set under the gate, with a class
  raised to W8 only if the set with it is paired-better. S3 picked attention v at W8 (results/n35/sens). The first
  rule read: a resident class takes W8 only if W4's upper 95% CI of delta-NLL exceeds 0.01 nats and W8 removes more
  than half.
  The CI is clustered by task (tokens within a task are autocorrelated) and model-output tokens are scored apart from
  prompt tokens; if five clusters cannot resolve 0.01 nats, the rule's threshold is the resolvable effect, stated.
- Additivity check: the chosen set's delta-NLL is compared with the sum of its classes' (13 classes under 0.01 each
  could exceed the gate together).
- Experts choose among W4 variants only: W8 doubles the bytes of the path that is 57% of a token (G490).
- Gate for the final set: upper CI of delta-NLL at most +0.05 nats on the held-out tasks (docs/GATES.md:30), KL
  reported, plus an E2E-2 row under G473's rule.
- Routing agreement is never a gate (G491).

The table decides: head W4 / W8, embed W8 / f16, DeltaNet projections, attention q / gate / k / v / o, the shared
expert, expert symmetry and group. Fixed and exact in f32: router, `dn_a` / `dn_b`, conv, `A_log` / `dt_bias`, norms,
RoPE (about 115 MiB together; they feed the paths the reference forces to fp32, G480). Limit: this measures weight error
only; INT8 activations are gated at stage 4.

## 4. Pipeline and RAM
1. Plan every tensor's offset from the config and the widths.
2. Write the header with fixed-width hash placeholders.
3. Stream head, embed, then the layers in order: `FloatCheckpoint.get` reads one tensor; it is quantised on the CPU,
   packed to the CPU layout, written, hashed and freed. At most one 428 MB layer buffer is live.
4. Rewrite the header in place at the same length; check `blob_sha256` with `cbin_checksum.verify`.

"Shards one at a time" is moot: `FloatCheckpoint` uses plain reads and layers straddle the 13 shards.
Prediction: peak RSS at most 3 GB (head: 1.02 GB source, about 0.5 GB of chunk temporaries, 0.27 GB output). This
holds only with a row-chunked quantiser (groups run along a row, so chunking by rows is exact): the existing
`quantize_weight` on the whole head peaks near 9 GB [calc] (two fp32 copies and `pack_w4`'s int64). Chunk: 4,096 rows;
a test asserts the chunked result is byte-equal to `quantize_weight` on a small tensor.
First-layer check: `--layers 2`, recording `ru_maxrss` after the head, layer 0 and layer 1. The full run starts only
if RSS is flat between the two layers and within 1.25x of the prediction; the same run gives seconds per layer and the
disk read rate, from which the conversion time is predicted before the full run.

## 5. Tests written first
| Test | Asserts |
|---|---|
| `test_old_reader_refuses_q35_by_name` | the shipped native binary prints `unsupported required feature 'layer_types'` |
| `test_q35_tiny_roundtrip_every_class` | each class read back equals the independently transformed source: q split, f32 1 + w, plain `dn_norm`, conv squeeze, raw `A_log` |
| `test_expert_slot_is_cpu_layout` | slot bytes equal `cm_to_cpu_layout`'s output; the size equals `moe.expert_raw_bytes` |
| `test_q_split_matches_oracle` | `q` / `q_gate` reproduce `FloatOracle`'s query and gate on unquantised weights |
| `test_split_independence_fixture` | a recorded prefix's tokens and routing are equal fed in 1, 2 and 5 passes (row-exact norm, G491; consumed at stage 4) |
| `test_converter_is_deterministic` | two runs give identical bytes with a different `--out` and thread count |
| `test_fixed_classes_are_exact` | router, `dn_a`, `dn_b`, norms read back bit-equal to the source in f32 |
| `test_file_backed_logits_equal_oracle` | a tiny model converted at lossless widths gives the `FloatOracle`'s logits when read back from the file |
| `test_same_shape_tensors_not_swapped` | distinct random values per tensor: gate / up / down, `dn_a` / `dn_b` and the expert order land where named |
| `test_q_split_two_heads` | the split is per head on a fixture with more than one head |
| `test_each_requires_entry_refused` | the native reader refuses each `requires` entry alone |
| `test_per_tensor_sha256` | every recorded tensor hash matches its blob |
| `test_eos_from_generation_config` | the header carries both ids |
| `test_cost_model_reads_cpu_layout` | `moe.shape` is correct; the 30B's figures are unchanged |
| `test_30b_golden_bytes_unchanged` | tests/golden/v1 still rebuilds |

## 6. Predictions recorded before implementation
| Quantity | Prediction | Measured by |
|---|---|---|
| File size | 18,772.3 MB for the default set (blob bytes 18,772,338,688; measured equal, 2026-11-17) | `stat` |
| Expert slot | 1,671,168 B | header |
| Resident bytes | 1,090.1 MiB | sum over the directory |
| Converter peak RSS | at most 3 GB | `ru_maxrss` |
| Conversion time | head + 40 x layer-0 time + hashing 69.3 GB | filled in from the first-layer check |
| S2 run | 46 ms per token | wall clock |
| Native host RAM at load | 15.94 GiB experts + 0.48 GiB embed | RSS at stage 4 |

## 7. Open questions, each with its cheapest measurement
| Question | Measurement |
|---|---|
| Are head and embedding byte-equal (G439 a)? | compare the two 1.02 GB spans |
| Does DeltaNet state error grow past 5.6k tokens? | one synthetic 24k sequence at S3 |
| The CPU kernel's rate at symmetric g128 against g64? | G494's synthetic `cpuexp` run |
| Is `CLIP_SEARCH` worth its 6x quantisation time? | S0 on one layer |

## Changes to the outline, with reasons
- 16-byte expert alignment: parts are already multiples of 16,384 and the loader rounds slots to 256
  (engine_load.cu:554). 256 stays, so `expert_raw_bytes` remains the single definition.
- The reserved per-expert width table is dropped: non-uniform widths break `slot_bytes` and need a new `requires`
  entry anyway; an unread field buys nothing.
- No source revision exists (the shards carry no `__metadata__`, the directory no revision file): shard hashes are
  the provenance.
- Norms are stored f32: runtime/engine.py:893-894 rounds 1 + w to 2^-10 steps in fp16, against G480.
- "152 blocks" for the W4 head compared W8 g64 with W4 g128; at equal group it is 147 (g128) or 143 (g64).

## Second copies this change would touch twice (G502)
- Family lists: runtime/engine.py:31-36, native/engine_load.cu:75-77.
- CPU expert layout: kernels/cpu_moe.cpp:336, runtime/qlinear.py:156, runtime/moe.py:119-138,
  native/engine_load.cu:548-554, tools/carthage_cost/moe.py:70-75.
- Symmetric rule: kernels/cpu_moe.cpp:326, native/engine_load.cu:535-545, tools/carthage_cost/moe.py:78-98.
- Header parse: native/engine_load.cu:35-45, native/carthage_native.cpp:1657-1664, native/engine_bpts.cu:474-481,
  native/bpts_main.cpp:412, native/server_main.cpp:1964, tools/cbin_checksum.py:22-35, and about 14 tools that
  open-code the magic (tools/cost_model.py:38, tools/bpw.py:37, tools/serve_plan.py:54,
  runtime/production_config.py:85, ...).
- Writers: tools/convert.py:162-175, tools/make_hb_cbin.py:222, tools/make_symmetric_w4_head.py:230,
  tools/cbin_checksum.py:73.
- Norm fold: runtime/engine.py:892-894 (fp16) against :2012-2019 (fp32).
- q split: runtime/engine.py:2044-2048, tests/q35_blocks_ref.py:156.
- `ALIGN = 256`: tools/convert.py:32, tools/cbin_checksum.py:20, native/engine_load.cu:41.
- KV sized by every layer: the `kv` entry at the end of `allocations` in tools/carthage_cost/moe.py (G436).

## Surprises
- The header's `source` is the CLI argument (convert.py:162), so today's bytes depend on the path given; the
  determinism test pins it (G501).
- `seal()` copies the whole file (cbin_checksum.py:57-75): 18.7 GB of extra disk; the new writer hashes in-stream and
  verifies instead (G501).
- The checkpoint has no `mtp.*` or vision tensors: nothing to exclude (G439 f closes on the header read).

## Review of 2026-11-17 (independent subagent, read-only; G506)
Confirmed against the code and the safetensors headers: every file:line claim above, every byte figure of the first
version, the transforms (q / gate rows, tap 3, plain `dn_norm`, 1 + w elsewhere, raw `A_log`), plain reads in
`FloatCheckpoint.get`. Corrections applied above:
- f16 is not exact for the fixed classes [measured on the shards]: router 8,159 of 20,971,520 values inexact (46
  flushed to zero), `in_proj_a` 12,541 of 1,966,080 (6,837 flushed to zero), `in_proj_b` 809, `shared_expert_gate`
  120 of 81,920. They are stored f32; RoPE too, for the same 2^-11 error the norms avoid.
- S2's cost: the 46 ms per token excluded the head and counted the prefix three times; restated.
- The `offs` order is stated; the RAM claim is tied to a row-chunked quantiser; the statistics are clustered by task;
  six tests added (a file read back as a model, swaps of same-shape tensors, a two-head split, each `requires` entry).
Open after the review:
- The gate: docs/GATES.md:30 (G1) is written for prose against the shipped default; G4 (:33) is the long-context
  gate, and the sample's context stops at 5.6k tokens. The synthetic 24k sequence of section 7 is therefore part of
  S3, not optional.
- Qwen3.6-35B-A3B: runtime/engine.py:405 refuses `mtp` and the oracle refuses unknown tensors; the family's second
  model needs an exclusion list by name (not on disk, not checked).
- `source` gains the tokenizer's and the template's hashes; the DeltaNet state (62.9 MB per sequence) enters the VRAM
  model at stage 4.
