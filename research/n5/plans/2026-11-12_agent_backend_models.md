# Carthage as a local agent backend: model targets per hardware and the architecture families they need (plan, 2026-11-12)

User, 2026-11-12: "can Carthage inference be used by Claude Code", "dont stick to dense, we will do moe after dense",
"is moe the best family for coding", "what about planning and reasoning", Qwen3.8-27B; the user's review (accepted
below) separates model quality, engine suitability, and fit on the current hardware. Order: after the dense stages
(families + formats), then MoE; the hybrid family is its own research stage.

## Targets [benchmarks: vendor-reported, not independently checked; speeds: calc / hypothesis]
| hardware | model | why | expected rate |
|---|---|---|---|
| GTX 1650 4 GB, 30 GB DDR4 (now) | to be chosen by the evaluation below: KAT-Coder / Qwen3.6-35B-A3B (MoE + hybrid) or North Mini Code (MoE only); Qwen3.6-35B-A3B figures shown | SWE-bench V 73.4, GPQA 86.0, tau2 95.3 (thinking); ~1.7 GB read per token | ~9-12 tok/s [calc, RAM-bound 14.5-21 GB/s]; RAM: ~19-21 GB at ~4.5 bits vs 18 GB free (3-bit experts ~14 GB: own quality gate) |
| same, fallback | gpt-oss-20b (MoE, ~3.6B active, MXFP4 ~13 GB) | fits RAM easily; reasoning-effort levels; tool calling | similar class [estimate] |
| 24 GB GPU (future) | Qwen3.8-27B (dense hybrid) | SWE-bench Pro 61.7, Terminal-Bench 2.1 73.0, LiveCodeBench v6 90.3, GPQA 89.2 (most agent evals in the Claude Code harness; Opus's comparison scores are its own, not the same conditions) | full model in VRAM; 16 GB is not a guaranteed target (weights 13.5 GB raw at 4-bit + metadata, vision, KV, buffers) |
| 48 GB+ GPU | Qwen3.8-27B at higher precision / more users | | |
On this GTX 1650 Qwen3.8-27B is RAM-bound: ~11 GB from RAM per token -> ~1.3-1.9 tok/s [calc]. Not a current target.

## More candidates (model cards + config.json read 2026-11-12; the user's review checked against them)
| model | total / active | experts | attention | SWE-bench V / Pro / Terminal-Bench (as reported) | Carthage families needed |
|---|---|---|---|---|---|
| KAT-Coder-V2.5-Dev (Kwaipilot) | 35B / 3B, post-trained from Qwen3.6-35B-A3B | 256, 8 routed (+ shared) | **hybrid**: 30 linear + 10 full (2 KV heads, head_dim 256) | 69.40 / 45.96 / 41.02 (TB 2.1, 49.44 in Claude Code); pass@1, one run each, claude_code harness | MoE + hybrid |
| North Mini Code 1.0 (Cohere) | 30B / 3B | 128, 8 routed, no shared | **standard**: 36 sliding (4,096) + 13 full (4 KV, head_dim 128; global layers NoPE per the card) | 67.6 / 40.2 / 36 (TB v2.0); 3-seed averages, SWE-agent harness | MoE only (sliding windows exist in the dense attention path) |
| Qwen3.6-35B-A3B | 35B / 3B | (as KAT's base) | **hybrid** (KAT's config: linear 3 of every 4 layers) | official 73.4 V; KAT's own run: 64.40 (its page notes ~10 pp below official: harness and test-set version) | MoE + hybrid |
| gpt-oss-20b | 21B / 3.6B | MoE | standard (sliding + full) | | MoE only |
Corrections to the review: North's card reports 67.6 / 40.2 / 36 (3-seed averages), not 80.2% / 55.1% pass@10 (not on the
card); the machine has 30 GB usable RAM (18 GB free at the time), not 32 GB. Harnesses differ across cards, so the
numbers are not comparable; KAT's lead over its base model is uncertain.
**Consequence:** the whole Qwen3.5 / 3.6 / 3.8 generation is hybrid linear attention, so a Qwen-based first target needs
both new families. North Mini Code (then gpt-oss-20b) is the cheapest to bring up: MoE only. KV [calc]: North's full
layers 13 x 4 x 128 x 2 x 2 B = ~26 KiB / token fp16, its sliding layers a fixed ~300 MB at the 4,096 window; KAT's full
layers ~20 KiB / token plus a ~63 MB fp32 linear state per sequence.
**Three separate rankings (user review, accepted):** engineering feasibility (North first: no new recurrent
attention), potential coding quality (KAT and Qwen first in evaluation), current-machine practicality (measured expert
movement and memory traffic, not active parameters). Sliding-window support in the dense path does not by itself make
North compatible: its NoPE global layers, sigmoid router, leading dense layer, 262k vocab head, norms and tensor layouts
are each validated in its own bring-up. RAM: North at ~4.5 bits is ~17 GB, tight against 18 GB free once runtime,
expert buffers, KV and the OS are counted [calc]. Disk: each candidate is ~15-20 GB at 4-bit and 32 GB is free, while the
standing rule stops GPU work below 20 GB free, so Stage A runs one model at a time (download, evaluate, delete) or from
external storage.
**Decision metric:** successful Claude Code tasks per hour on this machine, not the advertised benchmark.
**Evaluation (stage 2 below), in two stages:** Stage A (existing runtime, all four candidates, the same quantization
quality target, prompt, harness, tools and task suite): task completion, tool-call validity, test pass rate, tokens
generated, TTFT and end-to-end task time, peak RAM / VRAM, memory bandwidth and CPU use. Stage B (Carthage feasibility):
only the strongest candidates go to implementation, so Gated DeltaNet is built only if a hybrid model beats North by
enough to justify it. KAT vs Qwen3.6-35B-A3B vs North Mini Code, with gpt-oss-20b as the cheap baseline, in an
existing runtime (llama.cpp / KTransformers): tool-call validity, Claude Code multi-turn reliability, repo issue
resolution, test-and-debug, long-session retention, sustained tok/s and TTFT, RAM traffic, task completion rate. Weigh
the result against the engineering cost column; nothing in Carthage changes on benchmark claims alone.

## Qwen3.8-27B architecture (config.json, read 2026-11-12)
64 layers = 16 x (3 x (Gated DeltaNet -> FFN) + 1 x (Gated Attention -> FFN)); attention 24 Q / 4 KV heads, head_dim
256, partial rotary 0.25; DeltaNet 16 K / 48 V heads, dim 128, conv kernel 4; 1 MTP layer; vocab 248,320; native
262,144 context (YaRN to 1M); vision encoder (optional for text-only).
- Attention KV: 16 x 4 x 256 x 2 x 2 B = 64 KiB / token fp16 -> ~16 GiB at 262k: cheap per token, not free.
- DeltaNet recurrent state: 48 x 48 x 128 x 128 x 4 B = ~151 MB per sequence fp32 (~75 MB fp16), constant in context
  [calc]: counts per user in the VRAM model.

## Stages (each its own design -> tests first -> gates)
1. Agent-backend prerequisites (dense, now-hardware): tool calling in the server (P5), an Anthropic-compatible
   endpoint or a documented LiteLLM recipe, prefix reuse on by default for the repeated system prompt (TTFT plan F7).
2. Pre-check before any MoE code (CPU / existing runtime, no Carthage engine): a small local eval of Qwen3.6-35B-A3B and
   gpt-oss-20b: tool-call accuracy, a few real repo planning + coding tasks, time per agent step, greedy-thinking
   looping, RAM fit and 3- vs 4-bit expert quality. The evidence picks the first MoE target.
3. MoE engine (after dense): expert routing, experts in RAM with GPU streaming for prefill (reuses the 7B planes /
   rebuild / PF-OV machinery), a hot-expert VRAM cache sized by the size-aware planner; speculation only where the
   union of experts across draft rows still pays.
4. Hybrid DeltaNet + attention (new research family; currently frozen with Mamba / hybrids): recurrent-state
   management, DeltaNet kernels, hybrid scheduling, state in the VRAM model; then MTP as exact draft-and-verify
   (hypothesis: how many tokens it predicts, acceptance, net accepted tok/s - measured, not assumed); vision optional.

## Decoding contract
Exact greedy stays Carthage's contract. Every model is benchmarked under greedy and, separately, under the vendor's
recommended sampling (Qwen3.8 thinking: temperature 1.0, top_p 0.95, top_k 20), and both quality and speed are
recorded. Determinism is never relaxed to reproduce a published score; any sampling exception for thinking mode is
the user's decision, made with that data.

## Findings to register (FIXES) at commit
- B1 (M): the server refuses `tools` (P5): no agent backend without it.
- B2 (S): research/x5/PLAN.md:378's 14B note and the frozen-hybrid scope need the updates above (MoE after dense;
  DeltaNet as a research family).
