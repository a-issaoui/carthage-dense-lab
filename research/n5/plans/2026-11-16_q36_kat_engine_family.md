# Plan v2: the `qwen3_5_moe` family in Carthage, built for KAT-Coder-V2.5-Dev

Status: plan, 2026-11-16, after review round 1 (architect subagent: 2 blockers, 9 major, all folded in below). Replaces the draft of 2026-11-15. Register: G430 (master), G431-G441.
Start gate met: KAT passes 26 of 32 on E2E-2 through llama.cpp against the control's 20-21 [measured, queue n34a,
n32n, n32w], and the user settled on KAT (2026-11-16). Sources: the design inventory (the session scratchpad; its findings are rows G430-G441), the code map
of the 30B path (2026-11-16), the research read-out (2026-11-16_q36_research_readout.md, abstracts only). Numbers are [calc] unless marked.

## Target
KAT (config equal to Qwen3.6-35B-A3B, no MTP head, no vision tensors: 31,333 tensors, 69.32 GB). 40 layers: 30 Gated
DeltaNet + 10 gated full attention (layers 3, 7, ..., 39; head dim 256, partial RoPE 64), each followed by a MoE block
(256 experts, top 8 renormalised, inter 512, one sigmoid-gated shared expert). Vocabulary 248,320, untied head.
The same family loads Qwen3.6 (its `mtp.*` and vision tensors are left out by name).

## Design decisions (reason in one line each)
1. One recurrence rule (token by token) for prefill and decode: tokens never depend on how a prompt was split (G432).
   The chunkwise form (2406.06484) is a later A/B, reassociation tier, only if the mixer shows up in the prefill trace.
2. State snapshots replace rollback (G431): fp32, host ring, budget derived from free RAM; llama.cpp issue 22746 shows
   what the lack of them costs (a full re-process).
3. State fp32; DeltaNet projections and gates get their width from the sensitivity table (Quamba: the recurrence is
   the sensitive part). Conv weights, A/dt-like scalars, norms and routers stay fp16/fp32 as the oracle has them.
4. `q_proj` split at conversion into query and gate linears (G433).
5. The reference chain (review B1, B2): the DeltaNet step and the conv (an explicit fixed-order 4-term sum) are
   written once as CUDA kernels; the Python oracle calls them through the torch extension and the native engine calls
   them directly, so byte_identical between the two is possible. The independent checker is pure-torch code from the
   transformers reference run in fp32 and fp64 on one layer's real weights. Against the whole bf16 model only a
   precision-tier, statistical gate is honest (its prefill is chunked and its activations bf16).
   The recurrence is independent per value column (32 x 128 = 4,096 fixed-order column recurrences sharing k, q, g,
   beta): the kernel is laid out that way. Head counts, head dim and the 2:1 value-to-key ratio come from the config.
6. Routing is never altered for cache locality (2611.15842, 2608.18261). Expert skipping is a separate numerics lever.
7. The DeltaNet mixer slots in where the Mamba hybrid path already is: a per-layer type tuple, a per-layer tensor
   dict, per-slot state buffers, one forward branch (runtime/engine.py), and natively one shared mixer block.

## The format and the converter (what speed and quality need from the file)
| Need | Converter / format change | Why |
|---|---|---|
| Family detection | `layer_types` in the header config; `qwen3_5_moe` in both allow-lists; a `requires` list (`deltanet`, `gated_attn`, `partial_rope`) and a reader that implements `requires` | an old reader refuses the file by name |
| DeltaNet tensors | a new tensor-name block: in_proj_qkv, in_proj_z, gates a / b, conv, gated-norm weight, out_proj | the converter writes q/k/v/o or MLA only today |
| Norm folding | zero-centred norms stored as `1 + w`; the DeltaNet gated norm stored as plain `w` (G439) | one norm kernel, no per-family branch |
| Widths by measurement | a sensitivity table (review M7): per-tensor output error at layer level on the CPU shortlists the classes; paired perplexity only on the contested ones plus one long-context row; embed stays W8 (the lookup requires it); widths recorded in the header with the table's hash | no width is imposed; G436 (head), G439 d |
| Symmetric expert W4 | not a format change (review M3): one row of the sensitivity table; saving 2.94% of bytes per routed expert [calc], global flag, needs a symmetric quantiser | small, and it clashes with per-expert widths |
| Expert slot | unchanged: slot layout in the file (review M2: the whole-GPU-layer path and the Python store read it; the CPU layout is one ISA's packing; the re-lay costs time, not RAM). First measure the re-lay time on the 30B; `pread` per layer into the final buffer if load RAM is tight | portable format |
| Config + names | flatten `text_config` and `rope_parameters` explicitly (theta 1e7 would silently read as 1e4 today), refuse an unknown `rope_type`; map `model.language_model.*`; `UNREAD_OK` for `mtp.*` and `model.visual.*`; per-expert gate/up/down tensor names confirmed against the index; value heads in the reference's order (never compared with a GGUF, llama.cpp reorders them) | review M6: one silent failure, the rest loud |
| Converter mechanics | a layer-limit mode (a one-layer conversion under the lock, pinned bytes measured); `--max-len` >= the served window (RoPE table); the IR equivalence check learns the family; a test that the 30B re-converts byte-identical | review M5 |
| Precision details | `1 + w` norms stored fp32 or their fp16 error measured; in_proj a / b, router and shared-expert gate stay fp16 unmeasured (they feed exp / softplus / sigmoid, 256 KiB per layer); eps inside the rsqrt, softplus threshold 20, q scaled as the recurrent path does | review minors |
| Per-expert widths (G375) | not in v1: slots stay uniform W4. The header reserves a per-expert width table so a later file can carry hot 4-bit / cold 3-bit experts without a format break | uniform `slot_bytes` is assumed by the cache, the ring and the fit |
| Routing statistics | the converter does not order experts by heat (G359: placement does not transfer); the hot set stays a load-time, adaptive choice | measured negative result |
| Peak RAM | per-expert pop as on the 30B (19.3 GB peak [measured] for 15.4 GB of experts); predicted 20-21 GB [estimate]; shards read one at a time; checked on the first layer before the full run | 32 GB host |
| Integrity | blob sha256 per tensor (exists); the source revision and each shard's sha256 in the header | G216: a file is traceable to its source |

## Stages and gates
| # | Stage | Gate | Size |
|---|---|---|---|
| 1 | Oracle: the family in runtime/engine.py; transformers 5.x in its own virtualenv | (a) block parity: the oracle's unquantised fp32 mixer, gated attention and MoE block against the reference modules in fp32 on one real layer of each type, tolerance derived from an fp64 run; (b) layers 0-3 + head in fp32, teacher-forced logits on 3 prompts; (c) the full W4 oracle vs transformers bf16 (CPU, disk offload, one chunked forward per prompt, head in slices): KL and top-1 agreement, thresholds fixed before the run | M |
| 2 | Format + converter with the sensitivity table | every shortlisted class within its error threshold (fixed before the run); the 30B re-converts byte-identical; conversion peak RAM within 15% of prediction. The fp side of the 16k perplexity row runs once offline after a 512-token preflight (SDPA, head in slices); the quantised side moves to after stage 5 | M |
| 3 | Tokenizer + template (G435, G437, G438): KAT's template (no `generation` tag, a later system message rendered), thinking split, `preserve_thinking` | token-equal to HF on the fixture corpus; rendered prompts byte-equal to transformers' | S |
| 4 | Native decode: shared mixer block, gated attention on the generic D = 256 path, partial RoPE (G434), KV on 10 layers, 256-expert cache; cost model gets the recurrent-state term and the per-type KV count (G436) | byte_identical tokens and logits vs the oracle (shared kernels); VRAM model within 15%; then routing statistics from the native route dump on E2E transcripts (review M8) | L |
| 5 | Native prefill: same recurrence over rows; expert eviction by next use inside a group | prefill-then-decode equals decode-only for a 512-row pass and odd splits (1 / 2 / 5 passes); dispatch.json records which prefill kernels are row-invariant (review M1); expert copies per group vs LRU predicted from stage 4's traces within 15% | M |
| 6 | Snapshots + reuse + cancel (G410's rule carried over) | G431's tests a-f (deepest snapshot at or before the match; suffix-only prefill; restore + replay bit-equal to a straight prefill; no silent token-by-token fall; rejected rows do not commit state; finite read-out); the snapshot budget derived after the pinned experts are counted | M |
| 7 | E2E-2 on Carthage vs the llama.cpp row | same settings as the llama.cpp row (thinking, greedy); pass count within the repeat spread measured on the control (20-21: 1 task) of 26; tasks per hour predicted within 15% | S |
| 8 | Levers, one Tier 1 each, in measured order: D = 256 fast attention (G433); prompt-lookup speculative decoding (exact under greedy; state copy + replay); head width; hot/cold expert widths (G375); expert skipping (ACE) behind perplexity + E2E-2 gates | each through its tier's gates | M each |

## Predictions
- Routed bytes per token 534.8 MB vs the 30B's 962.6 MB (G430); llama.cpp decode 18.92 tok/s [measured]; Carthage's
  ratio on the 30B is 1.8x [measured], so 32-34 tok/s [estimate, a borrowed ratio]; the [calc] comes from
  tools/carthage_cost/moe.py once it has the DeltaNet terms (stage 4, review M9).
- VRAM at 24,576 with the converter's default W8 head: 1,263.8 MiB resident + 480 MiB KV + 63 MiB state, about 917
  expert blocks; with a W4 head (a stage 8 lever) 1,021 MiB and about 1,069 blocks (10.4%).
- Host RAM at serve time: 15.94 GiB experts (pinned) + 0.49 embedding + 2.0 snapshots + about 2 for CUDA and the
  client = about 20.4 GiB of 32.
- Snapshot: 62.8 MiB each; a ring of 32 is 2.0 GiB of host RAM.

## Risks
- Time: the subscription ends 2026-11-16/17. Stage 1 and the stage 2 design are what can be finished; every stage ends
  committed and registered so another agent resumes from the register.
- Quantisation error integrating in the state over long contexts (stage 2's 16k row is the guard).
- The oracle's speed: the 30B oracle did not finish a check in 1,500 s (G358); stage 1 checks short prompts, and the
  16k row runs on the CPU overnight or is cut to the layers' own outputs.
- Host RAM during conversion and at serve time (15.94 GiB experts + snapshots + embedding).
