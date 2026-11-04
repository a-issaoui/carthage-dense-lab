# X5 plan (approved 2026-10-31)

Approved by the user with four refinements (below). Step 0 starts immediately; every later item stays gated by the
results before it. The main `docs/ROADMAP.md` is updated when this branch merges, not before. Evidence for every
statement here is in `research/x5/README.md` (measured results) and `research/x5/plan_evidence/` (the read-only
review of 2026-10-31: scripts, CPU measurements, replays, and the ten-agent investigation and hostile-review journal
`review_journal.jsonl`).

Labels used in every result: **measured** (reproduced end to end on this machine), **calculated** (derived from
measured components with stated assumptions), **hypothesis** (plausible, not yet benchmarked).

## Objective

Reduce the cost of each verification pass while increasing the useful output accepted per pass, and state the
competitive position only from fair, end-to-end measurements. The earlier goal "at least 5x on every axis at the same
quality" is replaced by: **demonstrated advantages on specific measured axes, with further advantages targeted where
the hardware and workload permit**; unmeasured axes are reported as unmeasured. 2-3x against a tuned llama.cpp on
single-stream code / agent decode is a working estimate from replays (calculated), not a demonstrated upper bound.

## What the review established (2026-10-31)

- Our P1 suffix proposer: measured x4.21 (code edit) / x2.31 (agent) over plain Carthage decode, outputs identical.
- llama.cpp `6050b46` has its own n-gram speculation (`--spec-type ngram-simple / ngram-map-k / ngram-map-k4v /
  ngram-mod`); a CPU replay of its drafting on our traces gave 3.60-3.70 tokens per pass on agent (ours 3.94) and
  13.9-19.8 on code edit (ours 14.4) (calculated). Tokens per pass is not throughput: Step 0 measures time.
- Rejected with evidence (do not reopen without new evidence): lossless entropy coding of the W4 weights (measured
  3.752 of 4 bits per weight; zero-cost-decoder ceiling +10%, decoder cost negative on this GPU), candidate trees /
  ValuSpec (oracle best-of-16 chain +0% code edit, +0.4% agent; neural scorer out of scope), AST / semantic execution
  inside the engine (not exact: agent-layer feature), certified vocabulary head (built as LH1b, ~1.00x), certified
  attention sparsity, activation sparsity, tile dedup, cross-layer basis, dot-product early exit, memoization,
  CPU+GPU co-execution for models that fit in VRAM, speculative prefill.
- Not yet: the cost-aware width rule (fails a shuffled request-order replay: below P1 on code edit in 13 / 13 orders);
  it returns only with an estimator that passes that gate (10th-percentile order >= +3% on json and rag, no class
  worse than -1%, per-request reset not below P1).

## Order and gates

| # | Item | Gate / decision criterion |
| --- | --- | --- |
| 0a | Fair single-stream benchmark: Carthage plain / S6 lookup / P1 suffix vs llama.cpp plain and its n-gram variants (`ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`), each tuned on trace set A and reported on a held-out set B; end-to-end decode tok/s, total generation time, equal output lengths (fixed token counts), repeated runs | establishes the single-stream position; no claim without it |
| 0b | Batched benchmark, both engines at the same concurrency (1 / 4 / 8 / 16 where they fit), llama.cpp tuned (flash attention on / off, micro-batch sweep) | establishes the throughput position |
| 0c | Turn-N TTFT: llama-server with its prompt cache vs Carthage's prompt-prefix reuse, multi-turn agent prompts | establishes the TTFT-on-later-turns position |
| 1 | Equal-speed quality view in `reports/baselines/RESULTS.md` (Carthage 3B vs llama.cpp 1.5B: speed, GSM8K set D, perplexity) with the full methodology | publish only with reproducible details |
| 2 | Predicted output: an external draft input (OpenAI `prediction` field) feeding the exact verify path; defined behaviour for tool-call requests (refused or ignored, documented) | exact (tokens = plain greedy) and measured faster on edit requests whose new text is not in the prompt |
| 3 | S5a multi-row weight kernels (8-16 rows), same per-column K order (byte-identical) | stop if the 16-row weight portion stays above 1.6x the 1-row portion |
| 4 | P3 continuous batching + P4 prefix cache; record real multi-session agent traces | ROADMAP phase 3 gates |
| 5 | L1 7B GPU+CPU engine | Track L gates |
| 6 | Collective continuation memory (cross-request proposer index) on the recorded real traces | build only with >= +10% measured over P1 |
| gated | row-count-invariant attention (numerics tier); P5 structured output + grammar drafts (CPU pre-screen: median pinned-whitespace gain >= +8%); best-of-n at equal wall time (GSM8K set D maj@8 >= +3 points, wall <= 1.5x greedy) | each its own numerical or quality threshold |

## Refinements adopted from the review (2026-10-31)

1. Step 0 tunes every relevant llama.cpp n-gram variant, measures time (not only tokens per pass), uses held-out
   traces, repeats runs, and measures both engines at the same concurrency.
2. No "physical ceiling" language for the 2-3x estimate; every claim labelled measured / calculated / hypothesis.
3. Predicted output moves to before collective continuation memory (smaller, directly testable); tool-call
   behaviour is explicit (OpenAI's predicted outputs do not support function calling).
4. The 3B vs 1.5B equal-speed quality result is published with its GSM8K and perplexity methodology.

## Prior work checked before each item (survey of 2026-10-31: this repository and the read-only `/home/anarchy/Dev/gpu`)

- **Item 3, S5a multi-row weight kernels:** not new ground. The old engine's 8-row GEMV is register bound (103
  registers). Kept: explicit shared loads +2.98%, compile-time full tiles +17.4% at 8 rows. Lost: 4 columns per thread,
  4 partial sums, NC=1, load hoisting (0.81-0.95x), register caps (0.67x), 3 blocks per SM, split GEMV GS1 (0.76-0.92x),
  split-K. Their 8 / 16 rows cost 1.90x / 2.96x one row; ours 1.79x / 3.04x (1.5B, ctx 512). S5a starts from the open
  item O19d (a structural redesign of the 8-row kernel with fewer registers), not from those variants.
- **Item 6, collective memory:** B1's P3 replay (history + trees) was already within +-0.08x of P1; the C1 replay
  (`c1_replay.py`, single chain, history as a competing or fallback source, set A as the memory for set B) gives
  -4% to +7% on 1.5B and +15% only on 3B json (calculated). Parked until real multi-session traces exist (item 4).
- **Draft models:** Qwen2.5-0.5B as a draft measured 1.18x on the 3B (K=2), 0.86-0.90x on the 1.5B, 0.50-0.55x on
  the 0.6B; scope now excludes pretrained draft models. Not a route for chat / math here.
- **Closed, do not reopen:** EAGLE-3-style heads (acceptance 0.56-0.58; Phase C 1.26-1.33 tokens per pass), trees
  (Phase D, old tree verify 10.5 vs 11.1 tok/s), MTP low-rank transitions, early exit / logit lens (agreement <= 61%
  at 3/4 depth), lookahead / Jacobi (< 1.6 tokens per step), global n-gram (1.01 tokens per pass), W3 / QTIP / vector
  PTQ / ADMM-Q, FFN group sparsity, layer removal, int8 K cache, host-RAM KV.
- **Best-of-n / self-consistency:** never tried in either repository; the GSM8K set D test (`bon_gsm8k.py`) is new.

## Review of 2026-10-31 (evening): reporting rules adopted

The remaining work is three distinct wins, reported separately: faster verification (S5a, single user), better GPU
use across users (P3 / P4 batching), access to a larger model (L1 7B, a quality tier). Quality methods (best-of-n)
are reported apart from every throughput claim.

1. The 0a headline (1.7-2.8x over tuned llama.cpp, exact greedy outputs) is stated with its models (Qwen2.5-1.5B /
   3B), traces (set B), llama.cpp revision and configurations; no generalisation beyond them.
2. S5a: the profile and the INT8-V cache curve choose the design; the +30-60% projection holds only if weight
   verification dominates the pass and the new kernel does not move the bottleneck (re-profile after the kernel).
3. Batching: Carthage vs llama.cpp at the same concurrency, model, prompt / output mix and cache policy; report
   aggregate tok/s with per-request completion latency (p50 / max per batch; percentiles across requests once P3 runs
   open-loop arrivals) and check fair scheduling (no request starved).
4. 7B: the old engine's 28.9 vs 10.6 tok/s is a porting target until reproduced on this branch under matched
   conditions; its claim is model quality on 4 GB.
5. Predicted output: the dedicated benchmark (edits whose new text is not in the prompt) runs before S5a kernel work.
6. Best-of-n is a quality / latency trade: report greedy, the single-sample accuracy, maj@k, the per-problem count of
   correct samples, and where the vote and greedy disagree (shared error modes).
7. Not revived without new evidence: entropy coding, trees, certified head / attention, activation sparsity,
   shared-history memory.

**Decision (user, 2026-10-31): no training of any kind**, including a separate track. The trained routes from the two
heretical reports (block flow / diffusion models, event clock, joint future-token heads, structured-matrix models) are
closed; the inference-only contract stands.

## Results of 2026-10-31 (night): heretical run and the same-weights screens

- PCI (delta prefix) rejected [M, HF fp32 1.5B, 24 traces]: the 20% prefix holds 44-72% of held-out dx energy at
  the MLP inputs (needed >= 90%), and the LM-head bound certifies a <= 50% prefix on 0% of tokens.
- MG-FAS (Galerkin coarse grid) rejected [M]: greedy agreement of the rank-r projected model 0.8% / 1.5% / 12.4%
  at r = 64 / 128 / 256 (needed >= 90% at 256; identity control 100%). Caveat: every position is projected,
  including the attention-sink token absent from the fit set; a sink-aware variant was not tested.
- Heretical run (heretic/REPORT.md): 33 hypotheses, 6 combinations. Kept for GPU gates, in order: H03 idle-time
  re-prefill, F1 row-count-invariant GQA attention, F3 batched independent jobs. All F1/H03 numbers calculated.
  Closed: H02, H04-H06, H08-H21, H23-H28, H30-H33, C2, C3, C4, RU1. No path to 5x for single-stream chat or
  math under the no-training rule.

## Order after the heretical run (2026-10-31, user + external review)

The 1.5B / 3B single-stream chat / math ceiling (~2x llama.cpp) is closed: suffix / corpus drafting, vocabulary-head
pruning, layer-skip / activation-sparsity self-draft and bit-plane self-draft were all measured before (records
above, ROADMAP section 3) and are not reopened. Queue, each with its gate from heretic/REPORT.md:
1. F1 GPU microbenchmark only (the compiled probe, R in {1, 16}, ctx 512 / 2048): a kill test of minutes. Integrating
   F1 into the engine waits until it passes.
2. H03 idle-time re-prefill (expected under a day), gate: byte-identical to a cold prefill, 1.5B TTFT <= 90 ms.
3. L1: port the 7B BPTS engine (the tier where llama.cpp must offload; old measurement 28.9 vs 10.6 tok/s).
4. F1 integration and F3 batched runner, if their gates allow.

## DeepSeek heretical report (2026-10-31, external review): no item enters the queue

25 hypotheses, 5 hybrids, 3 finalists. They need hardware this laptop does not have (optical, DNA, quantum,
memristor, p-bit, acoustic-wave, compute-SRAM, neuromorphic), need training (router, learned halting, cellular
automaton, Fourier operator, spiking conversion), or repeat closed items (entropy-gated precision: H28 / bit-plane
self-draft x1.0; basis reconstruction: MG-FAS 12.4% at rank 256; compressed / pruned attention: certified attention
sparsity; exact causal pruning: LH1b certified head, 1.8 us saved; network weight streaming: slower than the closed
PCIe streaming). Its first finalist (holographic attention in a pretrained model, no retraining) cannot pay even if
free: attention is 6.2% / 16.2% of a one-row decode step at ctx 512 / 2048 (nsys, kv0, prefill excluded) [M], so
the ceiling is 1.07x / 1.19x [C], and superposing 512-2048 key-value pairs into a 128-dim vector per head is not
quality-preserving without training [H, not run]. The review workflow was stopped after this number.

## Third external review (2026-10-31, night): "information-driven inference" — recorded, nothing enters the queue

Its frame (compute only the genuinely new information per useful output) is the x5 frame already, measured:
copyable output (P1: 3.8x code edit, 1.14-1.17x chat / math; hindsight copy oracle caps chat at 1.67-1.81 tokens
per unit cost), reusable prefixes (H03, queued), shared weight reads (batched independent jobs 3.2-3.6x llama.cpp
`-np 16`). Its three substrates against this laptop:
- associative memory (linear / BASED-style attention): needs a model trained for it; attention is 6.2-16.2% of a
  one-row decode step, ceiling 1.07-1.19x even if free [M / C].
- stochastic parallel generation (FS-DFM, diffusion LMs): needs a model trained for block generation; the
  training-free form (Jacobi / lookahead) is closed (< 1.6 tokens per step); parallel rows are not free here
  (c(16) = 3.04 at ctx 512) [M].
- analog in-memory compute (IBM AIMC, gain-cell attention): needs hardware this laptop does not have; the quoted
  attention-latency figures are simulated subsystems, not end-to-end measurements.
- compute allocated by uncertainty: entropy-gated precision and early exit (<= 61% agreement at 3/4 depth) closed.
Kept from it: (1) a new representation must remove the actual bottleneck (the O18 shared-K/V lesson: exact but
instruction-bound, not faster), which F1's gate already checks; (2) the obstacles are capacity, sequential
uncertainty, precision and integration, not inertia. Citations in it were not verified one by one.

**The one binding constraint, written down so it is not forgotten:** on 1.5B / 3B the only lever left that
could move single-stream chat / math past ~2x llama.cpp is a model that emits several tokens per pass
(multi-token prediction heads, a block / diffusion-style decoder), which requires training. Training is out by the
user's decision of 2026-10-31 ("No no no traing"). This is not a request to reopen it; if that decision ever
changes, this is where the next 2x would come from. Until then the ceiling stands and the queue is: best-of-8
result -> F1 GPU kill test -> H03 -> L1 7B port -> F1 integration / F3 batched runner (gates as above).

## Model-aware adaptive engine (user idea, 2026-10-31): first form = the 7B placement planner inside L1

The idea: Carthage studies each model on each machine (structure, per-tensor cost, behaviour) and builds its
execution plan from measurements, instead of one fixed strategy. Parts already exist: architecture discovery
(`tools/ir/discover.py`), per-model calibration (GPTQ tools), hardware facts (`tools/hwfacts.py`), compile-time tiles
tuned to this GPU, runtime-adaptive draft length (`native/carthage_native.cpp:544`). Boundaries: "learn" means
measure / calibrate / count, never a trained predictor (docs/INFERENCE_ONLY_SCOPE.md); "observe a pattern, then skip
work" is the closed family (activation sparsity, early exit, certified head, entropy-gated precision). Ceiling on
1.5B / 3B single stream: decode is at 74-79% of the bandwidth floor, so a perfect planner adds at most 1.27-1.35x
[C]; the real headroom is where placement is a choice, i.e. 7B on 4 GB.

**L1-P, after the L1 port reproduces the historical build** (28.86 tok/s vs llama.cpp 10.58, peak 3,318 MiB):
- Today's placement is fixed: 3 high bit-planes in VRAM, the low plane in pinned RAM with a 240 MB low-plane cache,
  KV in VRAM. The planner replaces the fixed choice per tensor (or per layer): full 4 planes in VRAM / 3+1 split /
  low-plane cache share, plus the KV budget, under the VRAM cap.
- Inputs, all measured on this machine at load (no learned model): per-tensor GPU time for each placement, CPU
  low-bit residual time (single-channel DDR4, 14.5-21 GB/s), PCIe transfer, KV bytes per position, the requested
  context. Solver: placements are NOT ranked independently (VRAM, PCIe, execution order, CPU bandwidth and
  GPU/CPU synchronisation interact): it scores complete schedules with a cost model of the pipelined step (GPU
  kernels, CPU residual overlapped with them, transfers, sync points), then measures the top few candidates and keeps
  the fastest that passes validation.
- Adapts with context: at short context the spare VRAM holds low planes (less CPU work); as KV grows, planes go
  back to RAM. Re-plan only at request boundaries.
- Gates: (1) every placement gives token-identical greedy output to the fixed-placement build (the residual must
  be summed in the same order on GPU and CPU; if it is not, the placement is a new numerics tier with the
  perplexity / GSM8K D gates); (2) decode tok/s >= +5% over the fixed placement at the same VRAM cap, paired runs,
  at ctx 512 and 4096; (3) peak VRAM <= 3,400 MiB; (4) the plan is reproducible from the same measurements.
- Risk stated up front: the fixed build peaks at 3,318 of ~3,400 MiB usable, so spare VRAM at ctx 512 may be small;
  the first step is a calculated ceiling from the per-tensor costs, and L1-P stops there if it is under +5%.

Later forms, each only behind its own gate: per-workload strategy selection (proposer, draft length, batching)
from measured acceptance — must pass the shuffled request-order replay that sank the cost-aware width rule; per-GPU
kernel / tile autotuning when other hardware is available (TVM / TensorRT / Triton-style autotuning is established,
not new); discovery-driven plans for the Track A dense families. Closest prior art for placement: FlexGen
(placement solved as an optimization for offloading), PowerInfer (hot / cold neurons split GPU / CPU, but with
trained activation predictors — only its placement part is in contract).

**Refinement (user + external review, 2026-10-31): a general model-specific execution optimizer, built through L1-P.**
Carthage does not change the LLM; it learns how to execute each LLM best on the hardware present. Five stages,
with interfaces written for any dense model and any GPU, implemented first only for the 7B case (no speculative
framework code beyond what L1-P uses):
1. Discovery: graph, tensor shapes, weight statistics, layer kinds (extends `tools/ir/discover.py`).
2. Measurement: per-kernel and per-transfer costs, CPU bandwidth, CPU / GPU contention, on this machine.
3. Optimization: search over complete schedules (placement first; later kernel choice, tiling, scheduling).
   Quantization configuration is a search axis only as a numerics tier with its own quality gates.
4. Validation: output equivalence (token-identical, or the tier gates) and measured end-to-end throughput; a plan
   that is not measured faster is not used.
5. Persistence: the plan is saved per (model hash, binary stamp, GPU, driver, RAM config) and is invalid when any
   of them changes; runtime adaptation only at request boundaries (e.g. context growth).
Objective for the first use: maximise 7B decode tok/s under the hard VRAM cap, gates as in L1-P above.

## Positioning (user + external review, 2026-10-31): local agents and harnesses first

Carthage's thesis is not "a faster llama.cpp" but an engine that finds the best way to run a given model, on a
given machine, for a given workload; agent / harness workloads first, general chat second. Agent traits it exploits:
shared prefixes across calls (prefix reuse, H03), copyable continuations in code edits / JSON / tool calls (P1:
2.6-2.8x llama.cpp on code edits, 2.2x on agent, measured), short frequent generations (TTFT), parallel independent
tasks (batching, 3.2-3.6x llama.cpp `-np 16`, measured), the VRAM limit (placement, L1-P), and exact,
batch-invariant output (llama.cpp is not batch-invariant, measured). Goal metric: useful work per unit time for
the whole agent loop, not tok/s alone.

Fair-comparison matrix (llama.cpp always tuned: its own speculation, prompt cache, continuous batching, offload
and thread sweep; flash attention on and off). Status:
| Axis | Status |
|---|---|
| Single-user decode, per workload class | done: step 0a (held-out set B, llama.cpp best spec config) |
| Multi-user aggregate + per-request latency | done: step 0b (N=4 / 8 / 16); analysis written 2026-11-04 (results/step0b_writeup.md: 2.7-3.9x llama.cpp's best setting, ungated rows) |
| Turn-N TTFT with each engine's cache | done: step 0c + fa on rerun (H03: 7.3x / 19.5x llama.cpp warm, tuned: fa on/off, -ub 512/1024/2048) |
| Long context (4k-32k) | missing |
| Quality / numerical equivalence | ppl + GSM8K D gates exist per build; batch invariance measured |
| Performance per watt | missing (nvidia-smi power sampling during the 0a / 0b runs) |
| End-to-end agent harness (real tool loop, wall time per task) | missing: the decisive one for the positioning |
A public claim needs the matching row done, labelled measured, with both sides tuned.

## Results, 2026-10-31 evening: best-of-8 (quality half) and the F1 kill test

**Best-of-8 GSM8K set D, Qwen2.5-3B, T 0.7 / top_p 0.95, 619 items, measured** (`results/bon/q3b_D.jsonl`):
greedy 69.1%; maj@1 67.9% (-1.3 [-4.5, +1.9]); maj@2 67.9%; maj@4 76.3% (+7.1 [+4.0, +10.2]); maj@8 77.7%
(+8.6 [+5.8, +11.5], paired bootstrap 95%). Quality gate (>= +3 points) **passes**. Vote wrong though some sample
right: 67 items; greedy right / vote wrong 16; greedy wrong / vote right 69. The cost half (wall <= 1.5x greedy)
is not measured: the run generated the 8 samples one after another; it needs a batched sampled path (F3 runner).
Not enabled anywhere; it stays a gated quality mode until the wall-time half is measured.

**F1 GPU kill test (canonical row-invariant attention, probe kernel cfa_probe.cu), measured**
(`results/f1_bench.txt`, gates fixed before the run):
| model / ctx | R1 (line) | R16 RB32 | R16 RB8 | bit mismatches | verdict |
|---|---|---|---|---|---|
| 1.5B L512 | 79.9 us (13.5) | 133.5 us | 452.6 us | 0 / 0 | KILL |
| 1.5B L2048 | 181.9 us (42.4) | 291.5 us (pass <= 168, kill > 269) | 1400.8 us | 0 / 0 | KILL |
| 3B L512 | 61.8 us (13.5) | 116.2 us | 434.2 us | 0 / 0 | KILL |
| 3B L2048 | 145.4 us (42.4) | 339.0 us | 1483.7 us | 0 / 0 | KILL |
Bitwise row-count invariance holds (R1 = row 0 of R16, RB32 = RB8), but the cost does not: R1 is 4.3-5.9x over the
decode line (too few blocks: KVH x nsplit x 1 on 14 SMs) and R16 at ctx 2048 is past the kill line on both models.
F1 (as specified in heretic/REPORT.md) is **rejected**; not enabled. Recorded so it is not retried in this form; a
different kernel would need its own pre-registered gate.

Queue after these: H03 (idle re-prefill, TTFT) -> L1 7B port -> L1-P placement planner -> F3 batched runner (now
also carries the best-of-8 cost half).

## H03 idle-time re-prefill (2026-10-31, night): built, exact, 1.5B TTFT gate passes

What it is: `cdense_warm(ids)` (ABI 10) re-prefills the last prompt + its answer into slot 0 exactly as a fresh
prefill of those ids would (pieces cut at absolute multiples of 512, rows [0, k) reused under the EC1 v1 kernel-class
rule), so the next turn reuses the answer's rows too and prefills only its new tail. Python `NativeDense.warm`;
`carthage-server --reuse 0|64|512 --warm` (both off by default; the server never enabled prompt reuse before). The
server warms after a single-choice request that ran to a stop id / length / context end, when no request is queued; a
request arriving meanwhile waits for that prefill (0.3-0.6 s, not measured yet).

Exactness, measured: tests/test_ec1v1_reuse.py (rebuilt here from the EC1 v1 suite, plus H03 cases: warm after a
decode left answer rows in the cache, then the next prompt; 36 conversation turns with warming) on Qwen2.5 1.5B and 3B:
identical tokens and bit-identical logits after the prefill and each of 64 decode steps vs a fresh prefill. Warming
raised reused rows on those turns 4800 -> 6592 (1.5B). The served path: a 3-turn greedy chat with `--reuse 64 --warm`
answers exactly as `--reuse 0` and reuses more rows than `--reuse 64` alone (tests/test_serve_gpu.py).
The 64-row server lock: `--reuse 64` only when results/step5/ec1v1/validated_identity.json holds the server's sha256
(tools/ec1v1_validate.py runs both suites first), else 512.
Final build: validator 19 / 19 passed and recorded (lib 954e22b6..., server 20950c44..., sm_75, 2026-10-31 23:45; the
record is per build, git-ignored); regression suites (lookup, serve, server_native, wrapper, serve_gpu) 158 / 158.

Speed, measured (results/h03/ttft_*.jsonl; the s0c agent turns, TTFT = engine prefill time of the next turn):
| model | h03 median (max) | today's reuse, 64 | no reuse | gate |
|---|---|---|---|---|
| 1.5B | 88.6 ms (107.6) | 466.1 ms | 1347.3 ms | <= 90 ms: **pass** (median) |
| 3B | 145.6 ms (282.8) | 678.5 ms | 2166.0 ms | no line set; the calculated 87-88 ms was not reached |
5.3x (1.5B) / 4.7x (3B) over today's reuse. The calculated 66-81 ms (1.5B) assumed 1.16 ms per tail row with no
intercept; measured, a 29-87 row tail at ctx 1.3-2.3k costs 72-108 ms: the fresh-class rule runs the tail as a GEMM
(qgemm2, about 1.8 ms per layer on 35 rows, profiled) and prefill attention over the whole context (0.78 ms per layer).
A faster small-tail path is a separate kernel question, gated on the same bitwise rule.

Findings on the way:
- The first H03 timing showed no gain (516 ms): `prefill_kv` only queues GPU work, so the timed next turn waited for the
  warm. `cdense_warm` now synchronizes before returning (and on failure).
- One run of the suite failed once on 3B with k = 0 (a cold prefill, no reuse or warming involved): same tokens,
  different logit hash vs an earlier cold run. Not reproduced: the 3B conversation test passed on 3 other full runs,
  and 576 cold repeats of the 36 conversation prompts (with and without a 1.5B engine used first in the process) gave
  0 mismatches. Open: a rare engine nondeterminism, cause unknown; the last-block reductions all fence correctly.
- Qwen3-style templates that rewrite earlier assistant turns (the think block) break the LCP at the answer, so H03
  adds nothing there (seen on Qwen3-0.6B in the server test: 64 rows either way; likely cause, not traced further).
- Codex review r1 (6 findings): fixed 5 (sync on failure, ids collected only with --warm, the server 64 lock, the
  server test now proves warming, warm after a context-end stop); not fixed: the validator's identity read in the
  parent vs the pytest child (needs a swap-and-restore of the library during the run).

Not done: H03 against llama.cpp (the 0c llama.cpp rerun with fa on comes first); the cost to a request that arrives
during a warm; agent-harness end-to-end.

H03 vs llama.cpp, measured (step 0c rerun with flash attention on, same traces, results/h03/llama_faon_*.jsonl;
llama.cpp b-new, -ngl 99, -ub 512, cache_prompt on; TTFT = its timings.prompt_ms; medians over the 6 turns):
| model | Carthage H03 | Carthage reuse (64) | llama.cpp warm fa on / off | llama.cpp cold fa on | Carthage cold |
|---|---|---|---|---|---|
| 1.5B | 88.6 ms | 466.1 ms | 650.8 / 672.5 ms | 4313.7 ms | 1347.3 ms |
| 3B | 145.6 ms | 678.5 ms | 2839.3 / 3093.5 ms | 9857.2 ms | 2166.0 ms |
H03 next-turn TTFT is 7.3x (1.5B) and 19.5x (3B) lower than llama.cpp's warm turn with fa on, and bit-identical to a
cold prefill (llama.cpp's cache reuse is not). -ub sweep, fa on (results/h03/llama_faon_ub*): warm 878.8 / 849.9 ms
(1.5B) and 2895.9 / 2895.9 ms (3B, the per-turn values differ; the tails are < 1024 tokens) at -ub 1024 / 2048, cold
4375.5 / 4381.3 and 9756.0 / 9485.8 ms: -ub 512 is llama.cpp's best here, so the table above is its tuned result.

## L1 7B port (2026-11-01): reproduces the historical build, exact

Ported from the read-only historical tree (copied, no dependency): native/{engine_bpts.cu,.h, bpts.cu, bpts_layout.h,
capi_bpts.cpp, bpts_main.cpp, test_bpts.cu, cpu_residual.cpp}, runtime/native_bpts.py, tools/vram_model_bpts.py,
bench/baselines/adapter_bpts.py; Makefile targets build/carthage-bpts and build/libcarthage_bpts.so build with this
repository's -Werror flags and today's shared kernels (ops.cu, MODEL_KERNELS) with no source change. The artifact
models/cbin/qwen2.5-7b-bpts-gptq-had.cbin is a byte copy (sha256 c1a1fc29...). Harness: engines carthage-bpts-q25-7b
(K3, low-plane cache 240 MB, tau 0.4, OpenMP 10 active: the historical config of record) and llamacpp-q4km-q25-7b (fa
on, -ngl 20, 6 threads: its historical frozen tuned config); cell qwen2.5-7b uses the 1.5B manifest's W1 prompts (the
same tokenizer; a speed-only manifest, no 7B reference perplexity).

Measured (research/x5/l1_repro.sh, W1 single-user greedy decode, A B B A, 2 x 3 runs x 3 passages, cap 3400 MiB):
| engine | decode median [min, max] (18) | TTFT median | peak |
|---|---|---|---|
| Carthage BPTS | 28.91 [26.62, 29.19] tok/s | 1.545 s | 3318 MiB |
| llama.cpp (-ngl 20, fa on) | 10.15 [10.11, 10.18] tok/s | 5.624 s | 3266 MiB |
Ratio 2.85x, ranges disjoint (historical RV1: 28.86 [26.15, 29.14] vs 10.58, 2.73x, peak 3318). Gate 1 (reproduce
the historical build): **pass**. Exactness: K3 speculative output == the plain verify model's on 11 prompts x 128
tokens (W1 passages, one trace per workload class, 2 GSM8K items; results/l1_specplain.log) and through the Python
binding (tests/test_bpts_native.py). Not re-done here: llama.cpp's -ngl / threads re-sweep on this build (its frozen
config came from the historical sweep; llama.cpp itself is a newer build now), quality of the 7B artifact (the
historical perplexity / GSM8K records stand for the byte-identical artifact). Codex was not run on the port: the code
is a verbatim copy of reviewed code plus pyright fixes in the binding.
Next: L1-P placement planner, starting with its calculated ceiling from per-tensor costs (stop if under +5%).

## Track L import queue (user, 2026-11-01): what the small-model engine has that the 7B (and larger) engine lacks

The ported 7B engine (BPTS) has: exact self-speculation (3-bit planes as the draft), multi-user batching inside the
engine (users x (K + 1) <= 16 rows per pass), basic sampling, a CLI session with opt-in 256-chunk prompt reuse
(AG1-PC, previous prompt rows only). It lacks: a server, a C API beyond create / stream / eos, idle-time re-prefill
(H03), copy drafts (P1) and predicted output, the batched runner, int8 KV, sampling options / logprobs.
The rule for what transfers: on 7B every verification pass also runs the CPU residual of the uncached layers, whose
cost grows with rows (the historical kernel falls off at about 7 rows); anything whose gain rests on wide verify
passes being nearly free (16-row GEMV, long 16-token drafts) does not transfer; anything that removes whole passes,
prompt rows or draft steps does.

Order (each with its own gate; all exact unless stated):
1. **7B serving surface**: chat templates, tokenizer, OpenAI endpoints, sampling options / logprobs through a 7B
   backend for carthage-server (or a second binary). Gate: the served greedy answer == the engine's own stream; the
   server test suite's parity cases pass on the 7B backend. Required for any agent use; no speed claim.
2. **H03 on 7B** (with 1): a warm entry point built from the 7B engine's own kernel classes (GPU high planes, CPU
   residual, 256-row prefill chunks), not the dense rule copied. Gate: warmed / reused turns bit-identical to a cold
   prefill (tokens and logits, the EC1-style suite on the 7B), then turn-N TTFT on the s0c agent turns vs llama.cpp
   (-ngl sweep, fa on / off, its prompt cache). Calculated only: today ~1-1.7 s per agent turn (300-550 re-prefilled
   rows at ~3 ms/row) -> a few hundred ms (25-90 rows); prefill is not linear on 7B (CPU residual fixed costs per
   chunk), so the gate is the measurement.
3. **Copy drafts + predicted output on 7B**: P1 longest-suffix drafts as a second draft source, used when a long
   match exists (a free draft that skips the 3-bit draft steps), capped at the rows the CPU residual handles well.
   First a CPU replay of the recorded code_edit / agent / json traces with the 7B per-pass cost model (draft steps,
   verify rows, CPU residual per row count). Gate: replayed tokens per unit cost >= 1.15x over self-draft alone on
   code_edit or agent, else stop; then measured decode and exactness (== plain).
4. **Batched independent jobs on 7B** (F3 runner; also the cost half of best-of-8): expose generate_multi through the
   API / runner. Gate: per-user tokens == solo generate(); aggregate tok/s vs llama.cpp -np N at the same cap. The
   CPU residual grows with rows, so the 1.5B multiple (3.2-3.6x llama.cpp -np 16) is not assumed.
5. **int8 KV with the placement planner (L1-P)**: KV at 2k context is ~117 MB fp16 (~3 low-plane layers); int8 frees
   cache room or context under the 3,400 MiB cap. int8 KV changes numerics: a tier with the perplexity / GSM8K D
   gates. Only if L1-P step 0 shows the low-plane cache lever is worth having (+5%).
6. **Long context (4k-32k) on 7B**: KV placement by the planner; the matrix row "long context" for both engines.
Not imported: F1 (rejected), 16-row verify / GEMV work, lm_head and attention micro-optimisations (a small share of a
7B pass dominated by CPU residual and PCIe).
Larger models (e.g. 14B): the same design with more planes in RAM; even the 3 high planes of a 14B exceed 4 GB, so RAM
bandwidth (14.5-21 GB/s here) sets the speed. Needs a converter for the artifact; a planner job after the 7B results.
Supersedes the order after L1: L1-P step 0 (running) -> 1 + 2 -> 3 (replay first) -> 4 -> 5 with L1-P -> 6.

**L1-P step 0 result (2026-11-01), measured: stop.** The spare VRAM at ctx 512 (3400 - 3318 MiB) holds 1-2 more
low-plane layers. W1 decode, paired 240 / 252 / 280 / 240 MB, 3 runs x 3 passages each (research/x5/l1p_lo.sh,
results/l1p_lo.log): 240a 29.04 [26.80, 29.27]; 252 (9 layers, peak 3352) 28.94 [27.14, 29.79]; 280 (10 layers, peak
3386) 29.31 [26.36, 31.28]; 240b 27.65 [25.71, 28.62]. Best +0.9% over 240a, inside the block-to-block spread (240a vs
240b: 5%); the bar was +5%. And it is not a free placement: tokens identical to 240a on 3 / 9 runs (252) and 0 / 9
(280) vs 9 / 9 for 240b, i.e. caching a layer's low plane on the GPU sums it in another order than the CPU residual,
so every placement is a numerics tier (gate 1 of L1-P fails as specified). L1-P as a placement planner is closed for
the 7B at this cap; the optimizer idea stays recorded, to be reopened only with a lever that removes whole passes or
CPU work (e.g. int8 KV freeing room for long context, item 5, which is a quality tier anyway).
Next: Track L items 1 + 2 (7B serving surface + H03 on 7B).

## 7B decode breakdown and the pipelined-speculation item (2026-11-01)

Measured (served config, 3 W1 passages x 256 tokens, Python binding stats; `carthage-bpts prof` for the CPU part):
a K3 pass = draft 36-41 ms (3 tokens on the 3 high planes, ~12 ms each, near the GPU bandwidth floor) + verify 66-68
ms, strictly sequential; 3.0-3.5 tokens per pass; 28.6-32.3 tok/s (K0 plain: 20 tok/s). CPU residual per verify pass by
rows: M1 35 ms, M4 43 ms, M5 53 ms, M8 82 ms; at M4 (today) it is at the single-channel RAM floor (0.82 GB / 19-21
GB/s = 39-44 ms); above 4 rows it is compute-bound (+~10 ms per row). The GPU is mostly idle during the CPU residual.
Items added to the Track L queue (after 1 + 2):
- **L-PS pipelined speculation**: while the CPU residual of pass n runs, the GPU drafts pass n+1 from the guess that
  pass n accepts all K drafts and the bonus token equals the draft's next guess; on a miss the pre-drafted tokens are
  dropped and drafting reruns. Exact (verification alone decides the output). Calculated: pass = max(GPU ~62, CPU ~43
  ms) ~ 62 vs 105 ms on a hit (1.7x upper bound); with a ~0.6-0.65 full-hit rate ~1.3-1.4x (38-42 tok/s). Prior art:
  PEARL / pipelined speculative decoding (not novel; fits the GPU / CPU split). Step 0: an nsys timeline of a pass to
  measure the real GPU idle time during verify; build only if the recalculated gain is >= 1.2x. Needs a second
  stream and the draft chain's KV handled for both outcomes. Gate: tokens == plain; decode >= +15% paired at W1.
- **L-CR CPU residual above 4 rows**: profile the AVX2 LUT kernel at M5-M8; worth it only together with L-PS or copy
  drafts (longer drafts). Gate: M8 <= 1.3x M4.
- **L-D2 2-plane draft**: half the draft bytes, lower acceptance; a measurement (acceptance and tok/s at K3-K5), exact.
- Hardware note (not a software item): a second DIMM (dual channel) halves the CPU residual (~43 -> ~22 ms): ~1.25x
  today [C], less once L-PS makes the GPU the bound.

## Qwen3-0.6B after this branch (2026-11-01)

No item of this branch made single-stream 0.6B decode faster (baseline: 333.1 tok/s at 512 tokens, 1.77-2.0x llama.cpp
Q4_K_M; 1,000 tok/s at 8 users, 3.42x). What applies: P1 copy drafts and predicted output (already in the dense
engine the 0.6B uses), batching (measured earlier), prompt reuse. H03 adds nothing on Qwen3 chat as built: its template
re-renders earlier assistant turns (the think block), so warmed answer ids never match the next prompt (server test:
64 reused rows with or without --warm). Items:
- **H03-T template re-render warm**: warm the ids the chat template will produce for the history including this answer
  (render the messages + the assistant reply, without the generation prompt) instead of prompt + generated ids. Exact
  by construction (warm prefills whatever ids it gets; reuse is LCP-checked); fixes Qwen3 and any template that
  rewrites history. Gate: the served 3-turn test on Qwen3-0.6B reuses more rows with --warm than without; answers
  == --reuse 0.
- **0.6B long context**: 0.6B is KV-heavy (8 KV heads, 112 KiB per token): decode falls 333 -> 246 -> 178 tok/s at
  512 / 2,048 / 4,096 (kv8v 260 / 203). Decode attention, not weights, is the 0.6B lever at long context; a separate
  item from the rejected F1 (multi-row verify): profile the decode attention share at 2k / 4k first.
- 0.6B single stream at 512 is at a lower share of its byte ceiling than 1.5B / 3B (small kernels, fixed per-step
  costs); check tools/roofline.py's figure and the per-step launch / sync overhead before proposing anything.

## Track S: Qwen3-0.6B (user, 2026-11-01), ordered, each with its gate

Baseline (reports/baselines/RESULTS.md, measured): decode 369.4 / 333.1 / 246.1 / 178.4 tok/s at 128 / 512 / 2,048 /
4,096 prompt tokens (kv8v 259.6 / 202.6 at 2k / 4k), sampled 250.6, 742 / 1,000 tok/s at 4 / 8 users, TTFT 114 ms at
512; llama.cpp Q4_K_M 152.1 at 512 (1.77-2.0x), 292 at 8 users.
- **S1 H03-T** (template re-render warm, half a day): after a single-choice request the server warms the ids the chat
  template produces for messages + the reply (no generation prompt), not prompt + generated ids. Gate: on Qwen3-0.6B
  the served 3-turn chat with --warm reuses more rows than --reuse 64 alone and answers == --reuse 0; the
  Qwen2.5 served test still passes; then turn-N TTFT on agent traces vs llama.cpp (fa on / off, its prompt cache).
- **S2 decode-attention profile at long context**: nsys shares of decode attention / weights / other at 2k and 4k
  (fp16 and kv8v). Decides S3: go only if attention is >= 30% of the step at 4k.
- **S3 long-context decode attention**: a decode-attention change for R = 1 (not the rejected multi-row F1), bit-exact
  to today's kernel or a declared numerics tier with the perplexity / GSM8K D gates. Gate: >= +15% decode at 4k,
  no loss (> -2%) at 128 / 512.
- **S4 short-context step overhead**: tools/roofline.py share at 128 / 512 and the per-step launch / sync / host time
  (nsys). Decides S5: go only if non-kernel time is >= 10% of the step.
- **S5 step-overhead reduction** (graph coverage, fused small kernels, fewer syncs), bit-exact. Gate: >= +5% decode
  at 128 / 512, tokens identical.
- Applies to 0.6B without new work: P1 copy drafts / predicted output, batching, --reuse in the server. The F3
  batched runner and the agent-harness benchmark include 0.6B rows.

## Queue, all tracks (2026-11-01, supersedes earlier orders; revised after the external review below)
1. S1 H03-T (small, also fixes any history-rewriting template).
2. Track L 1 + 2: 7B serving surface + H03 on 7B.
3. L-PS step 0 (7B timeline), then L-PS if >= 1.2x calculated.
4. **End-to-end agent harness benchmark** (moved up: no agents-first public claim before it): a real tool loop on
   matched tasks, wall time per completed task and tokens, Carthage vs tuned llama.cpp (its spec, prompt cache,
   fa on / off), 1.5B / 3B / 7B; plus the step 0b methodology write-up (16-user benchmark) and best-of-8's cost half
   (needs the batched sampled path of item 6, so its row lands with 6).
5. Track L 3: copy drafts on 7B (CPU replay first).
6. F3 batched runner for every model (also best-of-8's cost half and Track L 4).
7. S2 -> S3 (0.6B long context); S4 -> S5 (0.6B step overhead).
8. Remaining matrix gaps: long context, perf per watt.
9. Track L 5 / 6 (int8 KV, long context on 7B); L-CR, L-D2 as measurements.
Standing: X-DET (below) runs whenever the GPU is idle. Before merging research/x5: Codex review of the 7B port and of
H03; ROADMAP update at merge.

## External review (user, 2026-11-01): agents-first case; two additions adopted
The review agrees with the queue and the positioning ("a local-agent inference runtime, not merely a faster
decoder"; the remaining proof is a matched end-to-end task benchmark: item 4 above). Adopted:
- **X-DET, exactness anomaly reproducibility** (the one-off 3B cold-prefill logit difference, H03 section above):
  tests/test_ec1v1_reuse.py now captures forensics on any mismatch before failing (research/x5/results/forensics/:
  ids, tokens, both hashes, per-step logit hashes and the first diverging decode step, two immediate cold re-runs that
  name the outlier side, the library identity, OpenMP / CUDA environment, GPU temperature / clocks / power / pstate);
  the path is self-tested on the known tail-rule mutant (outlier = the reused run, divergence at step 0). Next: the
  full suite in a loop on an idle GPU (overnight, >= 20 runs) and the 576-prompt stress on 3B with forensics; the
  exactness claim stays scoped to "measured identical on the recorded suites" until X-DET closes. What the failing
  run left (results/h03/validate.log): align 512, h03 off, turn 4, k 0 (a cold prefill through the reuse-on path), 3B,
  the library build before the Codex r1 fixes; same tokens, different logit hash; no per-step data (captured from now).
- **L-PS state gate made explicit**: the pre-drafted chain is built on a copy of the draft state (KV ring position,
  token, split, step); on a miss it is discarded and the draft chain rolls back to the verified prefix exactly. Tests:
  forced-miss runs (a draft threshold that rejects often) and forced-hit runs both give tokens == plain, and the draft
  KV after a miss equals the KV of a run that never pre-drafted (bitwise, on the draft ring).

## The 5x / 10x target, stated so it is not read as dropped (user question, 2026-11-01)

Single-stream chat / math on 1.5B / 3B without training: ceiling ~2-2.6x a tuned llama.cpp [C]. Efficiency alone is
bounded by the byte floor (1.5B: 0.874 GB per token at 188.1 GB/s = ~215 tok/s; Carthage 166.9 = 79%, llama.cpp 98.6
= 52%, so at most ~2.2x), and exact drafting on novel text reaches <= 1.45 tokens per pass (hindsight-oracle cap
1.67-1.81 chat, 2.20-2.55 math; 5x needs 2.96-3.33). Measured today: 1.7-2.8x single stream by workload.
Where 5-10x exists and is pursued: turn-N TTFT (H03, measured 7.3x / 19.5x), code edit (2.8x measured, ~5.5x [C] with
longer copy drafts), concurrent agents / jobs (3.6x at 16 users measured; 9-11x Carthage's own single stream [C]), 7B
beyond VRAM (2.85x measured; L-PS ~3.5-4x [C]). Levers that would reopen single-stream 5x, each a user decision
(none taken): a trained draft head (excluded by "No no no training"), a lower-bit quality tier (W3: ~1.3x bytes, the
earlier W3 attempts failed the quality gates), other hardware (memory bandwidth, tensor cores).

Review notes adopted (2026-11-01): the L-PS state tests cover partial acceptance (accept 0..K-1 of K and the bonus
token), not only all-hit / all-miss, with the invariant "after any outcome the draft state equals the state from
consuming only the verified tokens"; X-DET classifies any logit-only difference by its effect: argmax at any step,
an acceptance decision (speculative paths), or later state (KV) - a hash difference with none of these is recorded as
floating-point variation, not a correctness failure, but it still breaks the bitwise claim and is investigated.

**Correction to the paragraph above (external review, 2026-11-01): one consistent derivation.** The byte floor (215
tok/s, 1.5B) bounds plain one-token decode only; exact speculation amortizes weight reads, so it is not a cap on
speculative throughput. Model: ratio vs llama.cpp plain = (Carthage plain / llama.cpp plain) x tau, where tau =
speedup of exact speculation over Carthage's own plain decode with the measured verify cost c(R) included (the
heretical report's "tokens per unit cost", the same quantity). 1.5B: plain ratio 166.9 / 98.6 = 1.69 measured; at the
byte floor 215 / 98.6 = 2.17 (1.29x headroom on plain decode).
| 1.5B vs llama.cpp plain | chat | math |
|---|---|---|
| measured, vs llama.cpp's best config incl. its speculation (step 0a) | 1.92x | 1.67x |
| achievable [C]: 1.69 x tau with today's proposers (chat 1.15-1.22, math 1.3-1.45) | ~1.9-2.1x | ~2.2-2.45x |
| loose upper bound [C]: 2.17 x hindsight copy oracle (chat 1.67-1.81, math 2.20-2.55) | ~3.6-3.9x | ~4.8-5.5x |
The loose bound needs 100% of the byte floor AND a hindsight-perfect copy proposer, neither achievable; and as plain
decode approaches the floor the relative verify cost c(R) rises, so multiplying the two maxima double-counts. Corrected
statement: the credible single-stream ceiling is ~2-2.5x; 5x on math appears only at the unattainable loose bound,
and what blocks it is proposer quality, not bandwidth. The open, in-contract lever is a better non-trained exact
proposer for math (the H13 calculator / closure family); not queued until a CPU replay shows tau > 1.6 on GSM8K
traces. The earlier "no 5x by measurement" overstated the math case.

## External research round (user, 2026-11-01): SSD branches, certified tokens, T-MAC; and the 7B schedule lever

Sources checked: Kumar, Dao, May, "Speculative Speculative Decoding" (SSD / Saguaro), arXiv 2603.03251, ICLR 2026;
El Arar, Filip, Mary et al., "Mixed precision accumulation for neural network inference guided by componentwise
forward error analysis", IMA J. Numer. Anal. 2026, doi 10.1093/imanum/drag054 (arXiv 2503.15568); T-MAC (CPU LUT
mixed-precision GEMM). Their reported speedups are on other hardware and are not transferred.

- **SSD -> folded into L-PS as outcome-conditioned branches (adopted, step 0 first).** Prepare continuations for the
  likeliest verify outcomes while the CPU residual runs; the verifier picks; a miss falls back to plain drafting.
  Carthage specifics: the branches run as extra ROWS of one draft step (the draft is GPU-bandwidth-bound, ~12 ms per
  step on the 3 high planes, so B rows cost little more than 1). Calculated with a ~0.89 per-token accept and K3: the
  all-accept branch hits ~0.70 x 0.89 = 0.63; 4 branches (draft top-2 for the bonus and for the likeliest partial
  outcomes, ~50% hit each, assumed) ~0.79; expected pass ~81 -> ~75 ms, i.e. +8% over single-branch L-PS (1.30x ->
  1.40x over today) [C].
- **The schedule lever (own analysis, the larger one):** once drafting overlaps verify, the pass is bounded by the GPU
  (draft ~38 + verify-GPU ~24 [estimate] ~ 62 ms) not the CPU (~43 ms). The lever becomes the draft cost and the
  balance: choose K, draft planes (3 or 2), branch budget so GPU time ~ CPU time. Example [C]: a 2-plane draft
  (~10 ms per step) at an assumed 0.80 accept -> ~2.95 tokens per ~50 ms pass ~ 59 tok/s, ~2x today's 7B and
  ~5.5-6x llama.cpp's 10.15 tok/s, single stream, exact. This is where a single-stream 5x vs llama.cpp is plausible,
  and the first real use of the execution-optimizer idea (schedule search, not placement).
  Step 0 (measurements only, then a calculated schedule model; build nothing before it):
  (a) the trace layer (external review, 2026-11-01), built before any pipelining code and reused by X-HGE:
      NVTX v3 ranges in the BPTS engine (draft step, verify GPU part, CPU residual per layer, sync waits; header-only,
      near-zero cost unprofiled) + a per-pass event log behind CARTHAGE_TRACE=path.jsonl (pass id, K, accepted,
      per-position draft vs target token, draft / GPU-verify / CPU-residual / sync ms; later branch, hit, rollback);
      an analysis script joins the nsys sqlite with the log: swimlanes, per-pass GPU busy, CPU busy, GPU idle during
      the CPU residual, CPU idle during drafting, acceptance by position, sync time, verified tokens / wall time, and
      overlap efficiency = (T_GPU + T_CPU - T_union) / min(T_GPU, T_CPU) over the same interval. Off by default; the
      tokens with tracing on == off (test);
  (b) a draft-vs-target trace on W1 + the agent / code traces: per position the draft's top-4 and the target's
      argmax, for the 3-plane draft and a 2-plane draft (emulated if the kernel lacks it) -> acceptance curves and
      the branch hit rates per budget;
  (c) draft step time at 1 / 2 / 4 / 8 rows.
  Go if the recalculated best schedule is >= 1.4x today's 28.9 tok/s; kill below 1.2x. Gates as L-PS (tokens ==
  plain; draft state after any outcome, including every partial acceptance, == the state from the verified tokens
  only, bitwise).
- **Componentwise error bounds / certified tokens (rejected for exact decode, recorded):** a certificate proves this
  step's argmax, but the next steps read this step's KV, which must still be computed exactly, so the work it would
  skip (the 7B CPU residual, i.e. the low plane) cannot be skipped; and decode is bandwidth-bound, so lower-precision
  accumulation does not cut bytes. The closed certified-head work (LH1b, 1.8 us) is the same family. Reopen only for
  compute-bound paths (prefill without tensor cores) as a declared numerics tier.
- **T-MAC (reference for L-CR):** helps only where the CPU kernel is compute-bound (M5-M8); at M <= 4 the residual is
  already at the RAM floor. Relevant only if the schedule model picks K >= 4 with a balanced pipeline.
Queue change: item 3 becomes "L-PS2 step 0 (a)-(c) + schedule model", then the build if it passes.

**L-PS2 schedule planner, formal spec (external review, 2026-11-01).** Decision theta = (K draft length, B branches,
P draft bit-planes); objective max E[verified tokens per pass | theta] / E[T_pass | theta], with T_pass the MEASURED
wall time of a pass (branch preparation, synchronisation, discarded work and rollback included; not the max(GPU,
CPU) idealisation). Constraints: exact greedy output; VRAM cap (draft states / branch KV); CPU RAM bandwidth; draft
state after any outcome == state from the verified tokens only. Calculation rules for step 0: per-position acceptance
measured against the target at every draft position INCLUDING the bonus token (the 0.80 for a 2-plane draft is an
assumption until measured); branch hit = sum over the disjoint verify outcomes of P(outcome) x P(that outcome's
branch matches) (the ~50% second-choice match is an assumption until measured). Schedule choices never change the
output (verification decides), so theta may adapt per pass or per request from measured counts (in contract: counts,
no trained predictor), as adaptive k does today; any adaptive rule must pass the shuffled request-order replay that
sank the cost-aware width rule. The planner's regimes (GPU-bound -> cheaper draft; CPU-bound -> verify side;
balanced -> acceptance; predictable outcomes -> more branches; low VRAM -> smaller draft state) are its search
space, not hand-set rules.
Additions (external review, 2026-11-01): the adaptive schedule is compared with the BEST FIXED theta on the same
shuffled request sequence (not only with today's K3 / B1 / P3), and the planner's own work (candidate evaluation,
per-pass statistics updates) is inside the measured pass time. The milestone is that shuffled-replay result with
bit-identical verification and rollback, not the calculated 59-60 tok/s.
Expectation bands for 7B single-stream decode, written BEFORE any L-PS / L-PS2 measurement (external review,
2026-11-01; baseline 28.9 tok/s measured): 35-40 tok/s plausible from pipelining + scheduling; 45-60 an ambitious but
credible research target (cheaper drafting + branches working together); 60+ possible, not expected. The result is
reported against these bands as written, whatever it is.

## X-HGE heterogeneous graph execution under bit-compatibility classes (user idea, 2026-11-01)

The idea: one execution architecture across model families; per operation / layer / phase the planner chooses the
implementation, placement and schedule; the model's function never changes, only how it is executed.
The constraint this branch measured three times: "same math" is not "same bits". Moving a 7B layer's low plane from CPU
to GPU changed tokens (L1-P step 0: 0 / 9 identical at 280 MB); a GEMM-class vs GEMV-class row gives different logits
(the EC1 kernel-class rule exists for it); a prefill bit-identical to decode needed a class-major reduction at 174
registers and half the occupancy (F2). A free per-op choice therefore breaks exact output; every cross-implementation
switch is a numerics tier.
Design: **bit-compatibility classes** = implementations of one op that provably give identical bits (same fixed
reduction tree / order). The planner picks freely inside a class (exact by construction) and crosses classes only as a
declared numerics tier with the perplexity / GSM8K D gates. The research question is how much choice exists inside
the classes and what a cheap canonical reduction order costs.
Where it pays: not 1.5B / 3B dense single stream (79% of the byte floor: <= ~1.27x for any per-op choice); yes where
real choices exist: 7B and larger beyond VRAM, MoE expert placement (historically 1.78x llama.cpp on dsv2-lite;
MoE / Mamba stay frozen by the dense-only scope unless the user reopens them), long-context KV placement, and the
speculative schedule (already exact by construction: verification decides).
Novelty, stated: per-op implementation choice from a cost model is established (TVM / Ansor, TensorRT tactics, XLA),
offload placement too (FlexGen, PowerInfer); new would be the combination: choice under a bitwise-exactness contract,
speculative scheduling, CPU / GPU placement on a 4 GB card.
Built out of L-PS2, no framework up front:
1. **X-HGE step 0** (cheap): classify today's kernel variants into bit-compatibility classes by GPU tests on shared
   inputs (qgemv2 / qgemm2 / pair GEMV, prefill vs decode attention, kv8 paths, BPTS GPU vs CPU residual); output a
   table op -> classes -> cost, i.e. how much exact choice exists today. No engine change.
2. An implementation registry tagging each kernel with its class and measured cost (extends the L-PS2 planner).
3. Planner selection within classes by default; cross-class only as a declared tier.
Queue: after L-PS2 (item 3) and the agent benchmark (item 4); step 0 may run earlier as a filler GPU job.
Formal form (external review, 2026-11-01): min over pi of T(pi) (measured latency of the whole path) subject to
F_pi(x) == F_ref(x) bitwise, plus memory, dependency and state constraints; the table records per op: the bit-identical
implementations, their traffic / compute / launch / sync / workspace, their constraints, and measured costs on
representative shapes. Composition: bit identity composes by induction for pure deterministic kernels, so validation
targets the three places it can fail: (1) fusion (a fused kernel is a new op with its own rounding points: its own
class entry, tested against the unfused path end to end); (2) nondeterminism (scheduling-dependent reductions are
excluded unless shown order-fixed under concurrency, repeated runs included; cf. the open X-DET anomaly); (3) state
(KV writes, scratch buffers, counters: compared on the state left behind, not only on outputs). Each candidate path is
also checked end to end (tokens + logits + KV) on a fixed suite before the planner may use it.
A class holds only implementations with the same input / output contract (layouts, dtypes, state touched) and
bit-identical behaviour; a kernel with another interface is not a member: "layout conversion + that kernel" is a
candidate path, validated end to end like any other. The planner searches only validated classes and paths, then
minimises measured cost: a constrained optimiser, not a fastest-kernel heuristic.

## Idea register: every optimisation discussed, one place (2026-11-01; the dated sections above hold the evidence)

Status: ACTIVE = in the queue; GATED = built only after its pre-check passes; DECISION = needs a user decision;
CLOSED = the tested implementation failed its acceptance criteria under the recorded conditions (not "mathematically
impossible"); reopening needs a written new hypothesis for a materially different implementation, with its own
pre-registered gate, never a rerun of the closed one. Exactness: every ACTIVE / GATED item keeps tokens ==
plain greedy unless marked "tier" (then the perplexity / GSM8K D gates apply).

**ACTIVE (queue order: section "Queue, all tracks")**
| Idea | Lever | Status / gate |
|---|---|---|
| H03 + H03-T template re-render warm | turn-N TTFT | H03 built (88.6 / 145.6 ms, 7.3x / 19.5x llama.cpp); H03-T test running |
| X-DET exactness forensics | trust | loop running (4 / 10 clean); forensics on any mismatch |
| 7B serving + H03 on 7B (Track L 1-2) | agent use of 7B | next after merge |
| L-PS2 schedule planner: SSD branches as rows, 2-plane draft (L-D2), K / B / P search (pipelined drafting at depth 2 EXISTS: +5%; a full chain slowed verify) | 7B decode (bands 35-40 / 45-60 / 60+; expect the low end) | step 0: trace layer measuring GPU contention, draft-vs-target traces, draft cost per rows; go >= 1.4x |
| L-CR CPU residual above 4 rows (T-MAC as reference) | 7B, longer drafts | only with L-PS2; gate M8 <= 1.3x M4 |
| Copy drafts + predicted output on 7B (Track L 3) | 7B code / agent | CPU replay >= 1.15x first |
| P3 continuous batching (= F3 batched runner; 7B batching; best-of-8 cost half) | throughput | ROADMAP phase 3 gates |
| P4 prefix cache (generalises H03) | TTFT | ROADMAP phase 3 |
| End-to-end agent benchmark (in P8) | the claim gate | before any agents-first claim |
| int8 V cache (KV8V, row-invariant, exists) on 7B + long context (Track L 5-6; corrected: int8 K stays CLOSED) | VRAM / context | tier gates if numerics change |
| 0.6B S2 -> S3 long-context decode attention; S4 -> S5 step overhead | 0.6B decode | S3 if attention >= 30% at 4k; S5 if overhead >= 10% |
| X-HGE bit-compatibility classes + per-op planner | cross-family execution | step 0: kernel class table |

**GATED (pre-check first)**
| Idea | Pre-check |
|---|---|
| Math exact proposer (H13 calculator / closure family) | CPU replay tau > 1.6 on GSM8K traces |
| Collective continuation memory (cross-request proposer index) | >= +10% over P1 on real multi-session traces (after P3 / P4 record them) |
| Grammar drafts / P5 structured output | CPU pre-screen median pinned-whitespace gain >= +8% |
| Cost-aware width rule (adaptive draft width) | shuffled request-order replay (10th-percentile order >= +3% json / rag, no class < -1%) |
| Row-count-invariant attention (a new kernel, not F1) | its own pre-registered kill test; numerics tier |
| Componentwise-error mixed precision (El Arar et al.) | compute-bound prefill only, as a tier; decode excluded |
| MG-FAS sink-aware variant | only if a cheap CPU screen at rank 256 reaches >= 90% agreement (the tested form gave 12.4%) |
| RU2 fp16 attention chains | only if HMMA / FP16 proves faster on TU117 (1 of 8 rows run, inconclusive) |

**DECISION (user)**
| Lever | Why it is not taken |
|---|---|
| Trained draft head / multi-token prediction (the only lever past ~2-2.5x single-stream chat / math) | training excluded ("No no no training") |
| Lower-bit tier (W3) | earlier W3 / QTIP / vector PTQ attempts failed the quality gates; ~1.3x bytes at best |
| MoE / MLA / Mamba-hybrid development | frozen until the dense family is done (then X-HGE + expert placement) |
| Hardware: second DIMM (~1.25x 7B today), another GPU (Track H) | not software |

**CLOSED (evidence in the sections above or in the historical records)**
Weights / numerics: lossless entropy coding of W4 (3.752 of 4 bits, decoder cost negative); W3 / QTIP / vector PTQ /
ADMM-Q; int8 K cache; certified vocabulary head (LH1b ~1.00x) and certified tokens by error bounds (KV must stay
exact); entropy-gated precision; PCI delta-prefix (0% certified); MG-FAS as tested (12.4% at rank 256).
Sparsity / skipping: certified attention sparsity, activation sparsity, FFN group sparsity, layer removal, early exit
/ logit lens (<= 61% at 3/4 depth), dot-product early exit, tile dedup, cross-layer basis, memoization.
Drafting: EAGLE-3-style heads (trained; 1.26-1.33 tokens per pass), pretrained draft models (0.5B: 0.50-1.18x),
candidate trees / ValuSpec (+0-0.4%), Phase D trees, MTP low-rank, lookahead / Jacobi (< 1.6 tokens per step),
global n-gram (1.01 tokens per pass), layer-skip / TEAL self-draft and bit-plane self-draft on models that fit (x1.0).
Kernels / placement: F1 row-invariant attention (R1 4-6x over its line), S5a 16-row weight GEMV (its stop rule:
the 16-row portion never reached the needed ~0.49 ms per row; 0.87 measured), L1-P placement planner (+0.9%, changes
tokens), CPU + GPU co-execution for models that fit, host-RAM KV, PCIe streaming, network weight streaming.
Prompt: speculative prefill / prompt-token dropping (not exact).
External ideas: Gemini's four (free 16-row verify: c(16) = 3.04; n-gram trees; lm_head pruning: 1.8 us; bit-plane
self-draft on fitting models), DeepSeek's 25 (absent hardware / training / repeats; holographic attention ceiling
1.07-1.19x), information-driven substrates (associative memory, diffusion / stochastic parallel generation, analog
compute: training or hardware), heretical-run closures H02, H04-H06, H08-H21, H23-H28, H30-H33, C2-C4, RU1.

## Correction (2026-11-01): pipelined drafting already exists on 7B; the 7B ratio was not against tuned llama.cpp

Found while placing the trace markers (the "prior work checked" rule should have caught it before L-PS was proposed):
the ported engine already drafts during verification (`CARTHAGE_PIPELINE`, default depth 2: before each verify a
chain starts from the last draft as if all K are accepted; step 1 predicts the verifier's next token, steps 2.. the
next pass's first drafts; `chain_hits` counts reuse). Historical record (gpu:docs/BPTS_NATIVE.md step 11): depth 0 /
2 / 3 = 24.4-24.6 / 25.8-25.9 / 25.6-25.7 tok/s (+5% at depth 2, drafted ahead in 67-68% of passes); **a full-length
chain (K + 1 steps) slowed verification 79 -> 90 ms and gained nothing**: the GPU is not idle during the CPU residual
(the draft GEMVs compete with the verify pass's own high-plane GEMVs and combine for GPU memory bandwidth / SMs).
Consequences:
- L-PS as written (1.3-1.4x [C]) is mostly already taken (+5%) and its premise ("GPU mostly idle during the CPU
  residual") is wrong. The 36-41 ms "draft" in the breakdown above includes waiting for the pipelined chain.
- L-PS2 step 0 becomes the decisive measurement: the trace layer must show the real contention (per layer: verify
  GEMV / combine vs draft kernels, bandwidth while both run). Branches-as-rows stays a candidate only where the trace
  shows real slack; its +8% [C] assumed slack that may not exist. The expectation bands stay as written; expect the
  low end.
- 7B ratio: the 2.85x (28.91 vs 10.15) is against llama.cpp WITHOUT speculation (its frozen tuned config, -ngl 20).
  The historical llama.cpp sweep found 14.1 (sustained) - 14.6 tok/s with a Qwen2.5-0.5B draft model, 17 GPU layers,
  -c 1024, 4 draft tokens (older llama.cpp build; the 1.5B-draft config in the frozen sweep gave only 7.2). Under the
  "tuned, including its own speculation" rule the honest 7B figure is ~2.0x until llama.cpp + a 0.5B draft is rerun on
  today's build (the Qwen2.5-0.5B-Instruct GGUF is not on this machine any more: download, then a W1 row; queued with
  the agent benchmark). Every 7B claim above is restated as "2.85x vs llama.cpp without speculation; ~2.0x vs its
  best historical speculative config (older build)".

**Trace layer, generalised (external review, 2026-11-01): one Carthage tracer for every execution path.**
- Separates three things for every range: kernel execution (the work itself), contention (how much concurrent work
  stretches a range vs its solo duration, measured by solo vs concurrent runs of the same pass), and dependency
  waiting (event / stream waits, host syncs, a CPU thread blocked on a GPU event, and the reverse). A GPU range that
  includes waiting is never read as compute.
- One clock domain: all durations, overlaps and waits come from the nsys timeline (NVTX ranges, CUDA kernels, CPU
  threads, correlated by nsys); the CARTHAGE_TRACE JSON log carries semantics only (pass id, K, accepted, draft vs
  target per position, branch / rollback, KV length), keyed to the NVTX pass ranges, never its own durations mixed
  with GPU timestamps.
- Shared schema, optional event types: the dense engine (GPU-only: launches outside the CUDA graphs, syncs, gaps
  between kernels, attention share by context, prefill vs decode separately) and BPTS (adds the CPU residual,
  zero-copy combine, draft / verify / branch events). Tracks S2 / S4 (0.6B attention share, step overhead) and
  L-PS2 step 0 use the same tool; X-HGE reads it for reordering, sync reduction and per-layer placement candidates.
- Branch admission (L-PS2): a branch or extra draft depth is scheduled only if its marginal verified tokens per
  marginal wall time is positive after its extra GPU traffic, the verify slowdown it causes, preparation, sync and
  expected discarded work; acceptance alone never admits it.
  Its marginal efficiency is measured against a no-branch baseline under the same conditions: paired, interleaved
  A B B A blocks in one session (thermal state, clocks and power recorded per block; the 240a / 240b blocks of L1-P
  step 0 differed by 5% on identical configs), contention on existing work counted in the denominator.
Order: the tracer is built first (dense + BPTS), before S2 / S4 and L-PS2's other steps; zero cost off, tokens with
tracing on == off.

**Pipeline decision rules and run discipline (external review, 2026-11-01).**
- Net pipeline gain = tok/s(depth 2) / tok/s(depth 0) - 1, paired by (run, passage) within adjacent blocks, bootstrap
  95% interval (research/x5/lps_pipe_ab.sh / .py; orders 2 0 0 2 then 0 2 2 0). Decision: interval above 0 -> keep
  depth 2; interval containing 0 -> gain unproven, prefer the simpler configuration (depth 0); interval below 0 ->
  disable or revise early drafting. Read with it: verification latency per pass and GPU DRAM throughput at each
  depth (tracer; nsys GPU-metrics sampling where the driver allows it on TU117), and the per-block spread, so a
  positive aggregate cannot hide a configuration that is unstable across temperatures / workloads.
- One GPU benchmark owns the GPU at a time, in an explicit order (research/x5/gpu_queue.sh), not competing retry
  loops; every step logs git commit, build hashes and configuration (results/gpu_queue.log).
- X-DET: run 6 was lost unrecorded (the loop was paused mid-run; no forensics record was written, so no mismatch
  was captured, but the run is not counted). Five recorded clean runs so far; the protocol replaces a lost
  observation with a new run (runs are independent repetitions), so 5 new runs complete the 10 recorded.
- (review, 2026-11-01) The A/B interval is a cluster bootstrap over the 4 block pairs (each pair's gain = median of
  its 9 (run, passage) ratios); the 9 values inside a block are not independent hardware sessions, so the interval is
  wide and each pair's gain is reported. Queue stamps also record driver / CUDA versions, GPU temperature / clocks /
  power / pstate at each step, the 7B artifact and the W1 manifest hash; the harness's gpu.csv keeps the per-run
  history and its warm-up protocol (A11) defines warm vs cold. The lost run 6 stays in results/xdet.log as a row.
- A positive depth-2 result does not by itself justify adaptive scheduling. Order: (1) depth 2 reliably beats depth 0
  (the A/B above); (2) a sweep showing the best depth CHANGES across workload classes, context lengths and thermal
  state (paired, same protocol); only (2) is a reason for an adaptive policy, and the policy then still faces the
  shuffled-replay check against the best fixed schedule.

## Overnight results 1 (2026-11-01, autonomous)

- **Pipeline A/B, first run (pipe_*): INCONCLUSIVE, contaminated.** Pair gains b1/b2 +3.1%, b4/b3 -2.8%, b6/b5 +2.2%,
  b7/b8 +0.7%; median +1.4%, cluster interval [-2.8, +3.1]. The outlier pair comes from block b4 (runs 0-1 at 23.8-26.3
  tok/s vs ~29 later), and the pre-commit hooks of three commits (ruff / pyright / fast tests) and two nvcc builds
  overlapped blocks b1, b3, b4 and probably b8: on 7B the CPU residual is the CPU-bound half of every pass, so the
  session's own CPU work perturbs it, in no consistent direction. Not used for the depth decision (neither for depth 2
  nor for the "prefer depth 0" fallback). New rule: performance steps write results/BENCH_ACTIVE and no CPU-heavy work
  (builds, commits with hooks, tests) runs in the session while it exists; correctness steps may overlap. The quiet
  rerun (pipe2_*) is queued (research/x5/gpu_queue2.sh).
- **S1 H03-T: PASS.** With a conversation long enough to cross 64-row boundaries (system prompt + 80-token answers), the
  served 3-turn greedy chat with --reuse 64 --warm reuses more prompt rows than --reuse 64 alone on BOTH Qwen2.5-1.5B and
  Qwen3-0.6B, answers == --reuse 0 (tests/test_serve_gpu.py, 2 passed, 03:12). The earlier Qwen3 64 / 64 tie was the
  test's length (a CPU render check showed the sentinel-cut history equals the next prompt's prefix token for token).
- **Tracer accounting correction:** nsys records a CUDA graph launch as one unit unless run with
  --cuda-graph-trace=node; the 7B draft steps and the dense decode path run as graphs, so the first traces undercounted
  GPU busy time (trace_d2 / trace_d0: GPU 43 / 36 ms per pass, not usable). Every trace from now on uses node tracing.
  The first traces also overlapped a build. One structural signal survives: the host's wait for each layer's quantized
  input (bpts.wait_quant) is 17.1 ms per pass at depth 2 vs 11.6 at depth 0, i.e. the draft chain delays the verify
  pass's own GPU work: the contention the historical notes reported, now located.
- **X-DET:** the 03:14 batch of 5 runs did not run (the library-stamp guard refused a library older than the edited
  tracer sources); recorded as not run. 5 recorded clean runs; 5 replacement runs queued after the rebuild.
- Tracer extended to the dense engine (dense.prefill_chunk, dense.graph_replay / dense.forward_eager, dense.host_sync;
  capi.prepare / capi.warm with reuse events; server.enqueue mark, server.job, server.warm) and its on / off test
  (tests/test_trace.py) written; running with the regression suites and the validator.
- **Track L 1 + 2 (7B serving + H03 on 7B), implemented, not yet tested** (compile-checked; rebuild and tests wait for
  a window with no performance step): capi_bpts gains a handle struct with the AG1-PC "prompt" reuse rule
  (cbpts_set_reuse: reuse = LCP with the last prefilled ids, below the KV length and the new prompt, rounded down to
  whole 256-row chunks; PREREG_AG1PC 36 / 36 bit-exact) and cbpts_warm (rollback to that boundary, prefill the rest:
  the answer's decode-written rows are re-prefilled, which the failed AG1-PC "full" mode did not do); stats[7] = rows
  reused; cbpts_last_prefill_logits / cbpts_vocab. carthage-server --bpts [--bpts-k K] [--lo-cache-mb MB] serves it
  with --reuse / --warm; options it cannot apply exactly (top_k / min_p / penalties / bias / logprobs / prediction)
  are refused with 400 at validation. Gates: tests/test_bpts_reuse.py (3 turns, plain reuse and warmed, tokens AND
  prefill logits bit-identical to fresh, reused rows == the independent rule, warmed > plain; guards and
  invalidation), tests/test_serve_gpu.py::test_native_server_7b_reuse_and_warm_keep_greedy_answers (answers == no
  reuse, warmed rows > plain, top_k refused); then the regression suites and the EC1 validator (server hash changes).

## Overnight results 2 (2026-11-01, autonomous): the pipeline decision

**Quiet paired A/B (pipe2_*, research/x5/results/lps_pipe_ab2.log), MEASURED:** depth 2 vs depth 0 pair gains b1/b2
-1.5%, b4/b3 -2.2%, b6/b5 -1.4%, b7/b8 -1.7%; median -1.6%, cluster-bootstrap interval [-2.2, -1.4] (4 clusters:
coarse, but all four pairs agree in sign and size). Decision by the pre-set rule (interval below 0): **disable early
drafting**: the engine default is now CARTHAGE_PIPELINE=0 (env still overrides). Exactness is unaffected by the depth
(verification decides; checked again at depth 0: specplain 11 prompts x 128 and the 7B binding test, queue 3).
**Why, from the tracer (graph-node accounting, one traced run per depth):** per pass, depth 2 vs 0: GPU busy 112.9 of
113.8 ms wall (~100%) vs 94.5 of 122.3; GPU idle during the CPU residual 0.18 vs 23.9 ms; the host's wait for each
layer's quantized input 19.1 vs 11.7 ms; CPU residual 42.7 vs 43.1 ms (unchanged). The chain fills all of the GPU's
idle time and pushes the verify pass's own kernels back; acceptance by position is the same (0.87 / 0.90 / 0.91).
Inside the traced runs depth 2 was +2.2% (29.85 vs 29.21 tok/s), against the A/B's -1.6%: one run each, under nsys
(node tracing adds per-kernel cost and depth 2 launches more kernels); the paired A/B is the decision instrument and
the trace is read for the mechanism only.
Consequences for L-PS2: the premise of free GPU time during the CPU residual is measured false at depth 2 (0.2 ms
left), and at depth 0 the ~24 ms of idle GPU per pass is real but every kernel put there competes with the verify
pass for the same GPU. Branches-as-rows and deeper drafting are therefore not admitted under the marginal-efficiency
rule; the remaining 7B lever the trace points at is the verify pass's own GPU path (19 ms of quant-input waits at
depth 2, 11.7 ms at depth 0: the CPU waits on GPU work per layer), recorded as a new hypothesis below.
- **New hypothesis L-QW (7B, quant-input wait):** at depth 0 the CPU waits 11.7 ms per pass for the GPU's per-layer
  quantized input (28 layers x 4 linear groups) while the GPU is idle 23.9 ms during the CPU residual: the GPU / CPU
  hand-off per linear group serialises. Next step: a per-layer timeline (which kernels precede each wait) before any
  change; a reordering that issues the quantize + D2H earlier is exact only if every kernel's inputs are unchanged
  (same ops, same order per stream); gate: >= +3% paired W1, tokens == plain, bit-identical verify logits.
- Process findings (recorded, not experimental failures): the first trace and both X-DET batches were invalidated by my
  own actions (concurrent CPU work; editing the Makefile, a stamped source, during a queue; a waiter whose pgrep
  pattern matched its own command line); rules adopted: quiet-bench marker, no source / build-file edits while a queue
  using build/ runs, file-marker waits only.
- **7B pass breakdown at depth 0 (quiet trace, graph nodes, 200 passes), MEASURED; corrects the earlier estimate:**
  draft range 59.3 ms wall / 58.6 GPU (3 steps, ~19.8 ms each, not ~12 as estimated before: the 3 high planes are
  ~2.45 GB = ~13 ms at 188 GB/s per 1-row step + head / attention, so ~75-80% efficient, near the practical ceiling);
  verify range 62.8 ms wall / 35.8 GPU, of which the 4-row 3-plane GEMV (gemv3) is 26.8 ms (~49% of bandwidth),
  bpts_combine 2.6, decode attention 1.8, head 1.6; the CPU residual (43 ms) overlaps gemv3, so a faster gemv3 alone
  barely shortens the verify wall. GTX 1650 = 14 SMs (build/cudaprops).
- **New hypothesis L-SMP (replaces L-QW as the lead):** early drafting lost because its kernels occupy every SM and
  each small verify kernel (quantize, combine, norm, attention) waits for draft blocks to drain (+~65 us per GPU / CPU
  hand-off, 112 per pass). Drafts need no exact numerics (verification decides every token; a different draft only
  changes acceptance), so the pipelined chain can run on a capped SM footprint (grid capped so some SMs stay free for
  the verify stream; draft kernels with a grid-stride form). Calculated ceiling: if ~12 ms of the 59 ms draft work
  moves into the ~24 ms of GPU idle during the CPU residual without delaying the verify path, ~-10% pass time
  (~1.1x) [C]. Step 0 (no engine change): check the draft kernels' launch geometry and whether a capped grid is
  possible without changing the verify kernels; then a microbenchmark of verify kernels' latency with a capped
  draft chain running. Gate: >= +3% paired W1 (quiet A/B, 4 block pairs, interval above 0), tokens == plain.
- Served 7B: the server applies generation_config defaults to every request (as serving/app.py); Qwen2.5's sets
  repetition_penalty 1.1, which the 7B engine cannot apply exactly, so a default request is refused (400), by design
  ("never approximated"); clients send repetition_penalty 1 (and no top_k / min_p when sampling). To do (a server
  source edit, after queue 3): the error names the offending field and the fix. The regression run caught it
  (tests/test_serve_gpu.py 7B case: 1 failed, 160 passed); the test now sends repetition_penalty 1.
- **L-SMP implemented (not yet built or measured):** native/bpts.cu: the gemv3 body moved into an inlined device
  function; gemv3_kernel calls it for blockIdx.x (all 27 instantiations' SASS identical to the committed version,
  cuobjdump diff), and a separate gemv3_draft_strided_kernel<1> loops over column blocks with a capped grid; 1-row
  draft launches use it only when CARTHAGE_DRAFT_GRID > 0 (default 0: unchanged path, unchanged machine code).
  Pre-registered: (1) screen, quiet, 1 block of 3 runs x 3 passages each: depth 0 (baseline) vs depth 2 with
  CARTHAGE_DRAFT_GRID 14 / 28 / 56 (1 / 2 / 4 blocks per SM; uncapped launches use 112-592 blocks); (2) if a capped
  config's screen median is >= +3% over depth 0, a paired A B B A / B A A B confirmation (4 block pairs) against depth
  0; keep only if the cluster interval is above 0 and >= +3% median; tokens == plain (specplain) in any case.

## Overnight results 3 (2026-11-01, autonomous): dense traces decide S2-S5, and two discoveries

Dense decode traces (graph nodes, 64 steps after a 128 / 512 / 2048 / 4096-token prompt, research/x5/results/
gpu_queue.log 04:3x), MEASURED, per step (median):
| model | ctx 128 | 512 | 2048 | 4096 | GEMV | context-dependent attention at 4k | GPU idle / step |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B (prod, KV8V) | 2.82 ms | 3.11 | 3.93 | 5.00 | 2.44 (constant) | decode_tiled_quant 2.47 (49%) | 0.09 ms |
| Qwen2.5-1.5B (M0, fp16 KV) | 5.85 ms | 6.04 | 6.83 | 7.85 | 5.17 (constant) | decode_attention_as1_quant 2.16 (28%) | 0.12 ms |
- **S4 decided: S5 NO-GO.** GPU idle between graph replays is 0.09 ms of a 2.82 ms 0.6B step (3.3%, the bar was
  10%): decode is GPU-bound under CUDA graphs; launch / sync overhead is not the lever.
- **S2 decided: attention is 49% of the 0.6B step at 4k (bar 30%) -> S3 was eligible, but its exact ceiling fails its
  gate by calculation:** KV8V reads ~352 MB per step at 4k (28 layers x 8 KV heads x 128 x (2 B K + 1 B V) x 4096);
  2.47 ms = ~141 GB/s = 75% of 188.1 GB/s. Even at 100% the step would go 5.00 -> 4.37 ms (+14%), ~+6% at a realistic
  85%; the gate is +15%. The byte-cutting route (int8 K) is CLOSED. S3: NO-GO [C].
- 1.5B GEMV runs at ~90% of the byte floor (0.874 GB in 5.17 ms = 169 GB/s); 0.6B's at ~73% (smaller matrices).
- **Discovery D1 (decision item, numerics): 1.5B prefill attention runs PA1, not PA2.** At 4k the last 512-row prefill
  chunk spends 526 ms in prefill_attention_kv1_kernel vs 197 in qgemm2 (1.5B), while the 0.6B's PA2 (prefill_flash)
  spends 199 ms with more query heads (16 vs 12). PA2's launcher declines the 1.5B because PA2_VEC (64 query vectors
  per block) is not a multiple of its GQA group (12 / 2 = 6); the 3B (group 8) and 0.6B (group 2) get PA2. PA2 is NOT
  bit-identical to PA1 (both 9.74e-4 vs fp64; PA2 passed its own quality gate on 0.6B: reports/
  CLAUDE_PREFILL_TTFT_PROFILE.md), so a group-6 PA2 variant would change the 1.5B's prefill numerics versus the PA1
  reference its M0 rows were measured with: incompatible with tonight's exact mandate; recorded for a user decision.
  Calculated value: the 1.5B 4k cold prefill is 4.77 s with attention ~73% of the last chunk; PA2-class attention
  (~2.6x per head, from the 0.6B comparison) would bring it to ~2.5 s [C, rough]; gate if taken: the PA2 quality-gate
  protocol on 1.5B (perplexity + GSM8K D non-inferiority), TTFT measured.
- **Discovery D2: 7B drafting is ~half the pass (59 of 122 ms at depth 0)** and near its bandwidth floor; the
  verify-side gemv3 runs at ~49% but overlaps the CPU residual (see results 2). Recorded with L-SMP.
- Exact prefill-attention options stay as ROADMAP S4 recorded them ("a few %"): PA1's per-(row, key) shuffle-tree dot
  product and serial online softmax ARE its summation order (~1% of FP32 peak at 4k: ~12 GFLOP in 526 ms), so a faster
  formulation changes the order.
- **Agent benchmark (queue item 4) built:** research/x5/agent_bench.py (a real tool loop: 6 repository tasks with
  checkable answers; text protocol ACTION / FINAL so any OpenAI-compatible server is driven identically; tools run
  locally, read-only; per task: wall = model + tool + harness time, turns, tokens, success; live mode and a replay mode
  that sends one engine's recorded requests to the other) and research/x5/agent_run.py (carthage-server --reuse 64
  --warm --lookup -16 --lookup-ngram 0 vs llama-server --spec-type ngram-simple, its best agent-class step-0a config,
  fa off / on, prompt cache on). Mechanics tested on the fake engine (FINAL, ACTION -> grep -> observation, replay).
  carthage-server gains --lookup K --lookup-ngram N (P1 in the server; served test added). Queued as queue 5 (1.5B,
  3B). Limits: replay matches prompts and max_tokens, not stopping points (an engine may stop earlier at EOS); 6 tasks
  is a first set, the success column is model quality and is reported, not used as speed.

**Register updates (2026-11-01 night, supersede the rows above):** S1 H03-T: DONE (pass). L-PS (pipelined drafting
as written) and early drafting at depth 2: CLOSED on this build (-1.6%, quiet A/B; default now depth 0).
Branches-as-rows (SSD): CLOSED under branch admission (the GPU is saturated by a depth-2 chain: 0.2 ms idle per
pass). L-SMP (capped draft grid): ACTIVE, screen queued (queue 4). L-QW: superseded by L-SMP. S3: NO-GO [C, exact
ceiling +14% < +15% gate]. S5: NO-GO (overhead 3.3% < 10%). D1 (1.5B PA2 for group-6 GQA, numerics tier, ~2x cold
long-context prefill [C]): DECISION. Track L 1 + 2 (7B reuse / warm + server backend): built, gates queued (queue 4).
Agent benchmark: built, queued (queue 5). Tracer: DONE (dense + BPTS + server; on / off test passed).
- **X-DET: 10 recorded clean runs, gate met.** Runs 1-5 (01:51-02:40, build 954e22b6 era) and replacement runs 1-5
  (04:55-05:44, tracer build abc80d6b) of tests/test_ec1v1_reuse.py, each 18 / 18, no forensics record written; run 6
  is recorded as lost (not counted); two batches recorded as not run (refused by the library-stamp guard). The one-off
  3B cold-prefill logit difference was not reproduced in 576 cold repeats and 10 + 3 full suite runs; it stays an open,
  unexplained observation (the forensics capture remains on), and exactness claims stay scoped to the recorded
  suites.

## Decode-first round (user, 2026-11-01 ~06:00: "always look to uplift decode speed, that's the main goal")

Ranking of exact decode levers by the traces (constraints unchanged: exact output, no training):
- **L-D2 2-plane draft (7B), built, queued (queue 6):** drafting is ~half the 7B pass (59 of 122 ms at depth 0) and
  bandwidth-bound; the draft's v plane is dropped (midpoint), so a draft step reads 2 of the 3 plane words (~2/3 of
  the bytes: ~14 vs 19.8 ms per step [C]); acceptance will fall (measured, not assumed); exact by construction
  (verification decides). native/bpts.cu: P2 template flag on the shared body; CARTHAGE_DRAFT_PLANES=2 routes 1-row
  draft launches to gemv3_draft_strided_kernel<1, true>; all 27 gemv3_kernel instantiations SASS-identical to the
  committed version. Pre-registered: specplain (K3, K5) tokens == plain; quiet screen d0a / p2k3 / p2k4 / p2k5 / d0b
  (>= +3% paired and above drift screens in), then a 4-pair A/B (interval above 0 to keep).
- **X-MK persistent megakernel (dense 0.6B / 1.5B / 3B), step 0 queued:** per 0.6B token the kernels stream ~335 MB
  (~1.76 ms at ~190 GB/s) but take 2.73 ms GPU: ~0.97 ms (35%) is ramp-up, tail and dependency bubbles over 113
  launches; per-kernel work is exhausted (reports/CLAUDE_DECODE_PROFILE.md 4.8-4.9: a byte-identical o/down split was
  slower; the plain GEMV is ~1.2 us above the stream floor; the fused tails were tuned). Weights do not depend on the
  activations, so a persistent kernel can load the next op's weights before the previous op's result is ready
  (prior art: Hazy Research "No Bubbles" Llama-1B megakernel 2025; Mirage MPK 2025), each output keeping its
  summation order (exact). Ceiling [C]: 0.6B step 2.73 -> ~1.85 ms at the byte floor (1.5x); realistic recovery of
  half the bubble ~+20-30%; 1.5B ~+10-15% (its GEMV is already at 90%). Step 0 (research/x5/mk/mk_bench.cu, a
  synthetic dependent int8 GEMV chain at o/down and q/k/v sizes): A one kernel per op in a graph vs B a persistent
  cooperative kernel with grid.sync vs C B + next-op weight prefetch across the barrier, against the streaming floor,
  outputs bit-identical. Kill: if C's per-op bubble is not >= 40% below A's, X-MK stops (no engine work).
- L-SMP capped draft grid: exactness verified at depth 2 + grid 28 (specplain 11 / 11); screen in queue 4.
- Not decode levers on this card (recorded): 0.6B per-kernel GEMV variants (closed by the CLAUDE profile), S3 / S5
  (gates fail by calculation), D1 (prefill, a numerics decision).
- **L-SMP: REJECTED (pre-registered screen, quiet, queue 4):** depth 0 29.07 / 28.73 tok/s (drift -0.6%); depth 2 with
  the draft grid capped at 14 / 28 / 56 blocks: 19.76 / 24.30 / 26.04 tok/s = -32.7% / -17.1% / -11.5% paired vs
  depth 0. As implemented the cap applied to every 1-row draft launch (also the drafting inside each pass), and a
  capped grid-stride GEMV loses memory parallelism even at 4 blocks per SM; a chain-only cap would be a materially
  different variant (not pursued: at -11.5% with the mildest cap there is no margin to recover). Exactness held
  (specplain depth 2 + grid 28: 11 / 11). The smp_c28 block was invalidated by the watchdog (OOM_OVER_CAP: total GPU
  memory 3690 MiB while the engine held 3308; the user's own cron job seo/scripts/weekly_refresh.sh started at 06:17
  and briefly used the GPU; not touched); the c14 / c56 trend decides regardless.

## Overnight results 4 (2026-11-01 ~06:50, autonomous): the decode-first round, measured

- **Track L 1 + 2 served gate: PASS** (queue 6): carthage-server --bpts 3-turn greedy chat with --reuse --warm ==
  without reuse, warmed reuse > plain reuse, top_k refused (400); with tests/test_bpts_reuse.py (3 / 3: tokens and
  prefill logits bit-identical to fresh) earlier. The server's --lookup -16 --lookup-ngram 0 (P1) answers == no
  lookup (served test). The first served 7B run failed (500) on a real bug: the backend refused generation_config's
  top_k 20 on greedy requests; fixed (the same rule as request validation).
- **L-D2 2-plane draft: REJECTED.** Exact (specplain K3 / K5: 11 / 11), but slower: K3 / K4 / K5 = -6.7% / -7.2% /
  -8.2% paired vs the 3-plane draft (baseline drift -0.2%; 28.70 / 28.69 tok/s): the cheaper draft loses more
  acceptance than it saves bytes.
- **X-MK step 0: REJECTED by its kill rule.** Synthetic dependent int8 GEMV chains, outputs bit-identical across
  variants: bubble per op over the streaming floor, graph / persistent / persistent + next-op prefetch = 1.40 / 1.29 /
  1.89 us (1.05 MB ops) and 1.60 / 1.49 / 1.78 us (4.19 MB ops); the rule needed >= 40% less bubble (got 8%, and
  prefetch made it worse). Correction to the diagnosis above: kernel boundaries cost ~1.4 us each (~6% of a 0.6B
  token over 113 launches, matching the CLAUDE profile's ~1.7 us fixed cost); the larger gap to the byte floor is
  inside the quantized GEMVs and their fused tails (already tuned per reports/CLAUDE_DECODE_PROFILE.md 4.8-4.9).
- **7B verify critical path:** over 19,040 residual groups (80 per pass), the GPU's 4-row gemv3 never runs past the
  end of the CPU residual it overlaps (median and p90 0.0 us): a faster verify GEMV gains nothing. The 7B pass is
  bounded by the CPU residual at the single-channel RAM floor (43 ms) plus short serial GPU segments, and the draft at
  its GPU bandwidth floor (59 ms).
- **Where exact single-stream decode stands on this card (measured tonight):** 0.6B / 1.5B / 3B within ~6-10% of what
  exact kernel changes can reach (1.5B GEMV at 90% of the byte floor; 0.6B boundaries ~6%, in-kernel losses already
  tuned); 7B at its two floors (RAM for the CPU residual, GPU bandwidth for the draft); the only 7B win tonight was the
  depth-0 default (+1.6%). Decode levers left, each a decision or a workload choice: hardware (a second DIMM: the CPU
  residual 43 -> ~22 ms, ~+20% 7B decode [C]); numerics tiers (W3 weights, int8 K cache, D1 for prefill: each needs
  quality gates); training (draft heads: excluded); workload levers already built (P1 copy drafts 2.2-2.8x llama.cpp
  on agent / code, batching 3.2-3.6x at 16 users) and the serving work that delivers them (P3).
- Clean-up planned (KISS, after queue 7): the rejected L-SMP / L-D2 paths are removed from native/bpts.cu (it returns
  to the committed file); the depth-0 default, the tracer, the 7B reuse / warm C API and the server's --bpts /
  --reuse / --warm / --lookup are kept and committed after a final rebuild and the full gate set.

## H03 warm scheduling (2026-11-01, pre-registered before queue 9's ablation is read)

Finding (queue 8, agent loop, measured): an immediate warm made 1.5B / 3B task time +46% / +55% vs no warm (the next
tool-loop request arrives within milliseconds and waited behind the warm). Policy built: warm only after
--warm-delay-ms (default 200) with no request; a request arriving in the window skips the warm (it covers only "the
request arrives before the warm starts", not "during an active warm").
Decision rule for queue 9 (full = delay policy, warm_now = immediate, no_warm, plain; 2 reps each, 1.5B / 3B):
keep the delay policy only if `full` is not slower than `no_warm` beyond the rep-to-rep spread on both models (it
then also keeps the idle-path TTFT gain the s0c turns measured); if `full` is slower than `no_warm`, the default
for agent serving is --reuse without --warm and the warm stays opt-in for human-paced chat; exactness (identical
answers across the four server runs + the suites + the validator) in every case. No claim from queue 9 on queue wait,
wasted warm work or the active-warm collision tail: the harness does not trace them.
Next step only if collisions are material (measured, not assumed): **H03-P preemptible warm**: cdense_warm stops
between its 512-row pieces when a request is pending, keeps the completed prefix as the valid cached prefix (pieces
end on FRESH_CHUNK boundaries, so the EC1 rule holds for the shorter prefix), discards nothing already prefilled,
and the request runs next. Gates: (1) exactness: the EC1 / H03 suite extended with an interruption at each piece
boundary (the next request == fresh: tokens + logits; the cached prefix == the completed pieces; nothing consumed by
decoding changes except valid reusable rows); (2) tracer: server.enqueue -> server.job queue wait, server.warm work
done before interruption, abandoned work, end-to-end latency, on the matched agent traces plus a deliberately timed
request that arrives mid-warm; (3) keep only if the collision tail shrinks without a loss elsewhere.
- Wording corrections (external review, 2026-11-01): (1) "1.5B / 3B within ~10%" means the GEMV kernel's roofline
  weighted by its share of the step: at ctx 128 the 1.5B GEMV is 5.17 of 5.85 ms (88%), so closing it from ~90% to 100%
  of its byte floor saves ~0.5 ms = ~+9% end-to-end [C], less at longer contexts where attention's share grows; not a
  total-decode bound. (2) The 7B "two floors" add only because the trace shows them serialized at the default depth 0
  (draft range 59.3 ms then verify 62.8 ms, wall = their sum); overlapping them (depth 2) is what contention defeated
  (-1.6%, GPU ~99% busy). (3) The second-DIMM ~+20% is a calculation, not a measured upgrade. (4) The depth-0 default
  rests on 4 block pairs (-1.5 / -2.2 / -1.4 / -1.7% for depth 2; cluster interval [-2.2, -1.4]): directionally
  consistent, not broad statistical certainty; the raw paired observations are in results/lps_pipe_ab2.log.
  Direction after tonight: no further decode micro-optimisation unless a new trace shows a bottleneck with end-to-end
  leverage; H03 and server-side copy drafts kept; the warm policy unresolved until queue 9.

## L1-D05: Qwen2.5-0.5B as the 7B's draft (user-approved 2026-11-01 as a bounded experiment, not a default change)

HBL (heterogeneous bit-plane lockstep, external proposal) is retired as a new idea: the 7B verify pass already IS it
(native/engine_bpts.cu split_linears: one quantised input; the GPU's gemv3 on the 3 high planes and the CPU residual
on the low plane run concurrently; bpts_combine merges y_hi + y_lo + bias with one fp16 rounding), and the trace shows
the GPU half never outlasts the CPU half (0.0 us over 19,040 groups). The serialisation left is draft -> verify, a
data dependency (verify consumes the drafts).
Reconciled model (untraced scope; the traced 122.3 ms pass is ~9% slower under nsys): today ~111.8 ms per pass =
~54 draft + ~57 verify at 3.23 tokens per pass = 28.9 tok/s. A 0.5B draft fits only if the 240 MB low-plane cache is
given up (VRAM 3318 / 3400 MiB), which moves 8 layers' low planes to the CPU: residual ~43 -> ~60 ms [C], verify
~74 ms; with a ~3 ms per token draft [C, to measure] the pass is ~84 ms; break-even 2.43 tokens per pass.
**Step 0, MEASURED (CPU replay, research/x5/l1_draft05_replay.py):** HF fp32 Qwen2.5-0.5B-Instruct teacher-forced
along the 7B's greedy W1 outputs (3 x 128 tokens): per-position agreement 0.789 (0.703 / 0.797 / 0.867); greedy
speculation tokens per pass K1 1.78, K2 2.37, K3 2.91, K4 3.19, K5 3.43, K7 3.87 (the 3-plane self-draft: 3.23).
Projected [C]: K3 2.91 / 0.084 s ~ 34.6 tok/s ~ +20% over 28.9; K4 ~31.6 (the 5-row CPU residual eats the gain).
Pre-registered experiment (three configurations, two references kept distinct):
- A: today's reference R1 (LO 240 + 3-plane self-draft) - the product baseline, untouched;
- B: reference R2 (LO 0 + 3-plane self-draft) - a control that separates the low-plane-cache change from the draft;
- C: reference R2 (LO 0 + Qwen2.5-0.5B W4 draft, K3).
Exactness: C's tokens == B's tokens on every prompt (same reference R2), both == R2's plain verify model (specplain);
A is not compared token-wise with B / C (different references). Quality: R2 vs R1 reported as a reference difference
(perplexity on the W1 / WikiText chunks via the ppl mode, GSM8K D non-inferiority), not as an optimisation.
Measured: draft model load and VRAM (peak <= 3400 MiB), draft ms per token, acceptance by position including the
bonus token, tokens per pass, W1 decode, CPU / GPU contention (tracer), paired A B B A blocks: C vs B (the draft
effect) and C vs A (the product trade-off). Gate to continue past a working prototype: C >= +10% over A paired
(cluster interval above 0) with R2's quality within the GATES non-inferiority bounds; else closed.
Work items (multi-day): a 0.5B W4 artifact (tools/convert.py; its quality matters only for acceptance); an external
draft path in the BPTS engine (today's draft is the internal plane chain; the dense engine's DD1P draft support is
the model to follow); VRAM fit check first (a cheap go / no-go: if the 0.5B does not fit at LO 0, stop).
Priority: after copy drafts on 7B (Track L 3, which needs no second model and keeps reference R1).
- L1-D05 additions (external review, 2026-11-01): (1) the replay is exact for greedy target + greedy draft (an
  accepted draft IS the target's token, so the draft's context along an accepted chain is the true prefix; a rejection
  ends the pass and the next one restarts from the target's token, teacher-forced again; rejected drafts never enter
  the context); not modelled: the tau confidence gate (the served config stops drafting early) and the W4 draft.
  Conditional acceptance at K3, P(draft j accepted | 1..j-1 accepted), MEASURED (replay): pos1 0.767, pos2 0.840, pos3
  0.810 (the first draft after a pass boundary is the weakest). (2) Projection check: 2.91 / 0.084 s = 34.6 tok/s =
  +19.7% over 28.9 [C], valid only if the 10 ms draft and 74 ms verify are measured on one timing scope with sync,
  transfers and model switching included. (3) New gate, CPU bandwidth stability: configuration C moves the residual
  from 20 to 28 layers; the CPU residual time per pass and the RAM bandwidth are measured under the real concurrent
  execution (tracer + a bandwidth counter), not extrapolated from 43 ms. (4) C vs A and C vs B also reported over
  matched workload repetitions (the same W1 passages and runs) with uncertainty, alongside the A B B A drift control.
  (5) A default replacement is not authorised by this experiment.
- L1-D05 tau gate, MEASURED in the replay (the engine's rule, engine_bpts.cu:659-661: append the draft, stop if its
  probability < tau; exact for accepted lengths, since drafts up to the first mismatch see the true prefix): K3 tokens
  per pass / verify rows per pass at tau 0 / 0.2 / 0.4 / 0.6 = 2.91 / 3.97, 2.91 / 3.80, 2.53 / 3.07, 2.37 / 2.78. The
  served tau 0.4 (tuned for the 3-plane draft) cuts the 0.5B's yield to 2.53, just above the 2.43 break-even; at 0.2
  it keeps 2.91. Re-costed [C]: ~35 tok/s at tau 0.2 (+21%), ~32.8 at 0.4 (+13%; fewer rows make verify cheaper).
  tau is therefore a per-draft parameter of the experiment, tuned on a held-out split (not the W1 passages it is
  reported on). The fp32 replay validates the fp32 draft path only; the W4 draft's acceptance is measured on the
  real engine.
- Open question recorded: the first draft position is the weakest (0.767 vs 0.840 / 0.810); check whether misses
  cluster right after a pass boundary (the target's corrected token) as a context / boundary effect, by binning
  pos-1 acceptance by whether the pass started after a rejection or after a full acceptance.
- L1-D05 pass-boundary check, MEASURED (replay, K3, no gate): first-draft acceptance after a rejection 45 / 63 =
  0.714; after a full K3 acceptance 54 / 67 = 0.806; first passes 3 / 3. The direction fits a boundary effect (the
  draft continues from the target's corrected token), but ~65 passes per bin give a difference SE of ~0.076, so 0.09
  is ~1.2 sigma: suggestive, not established; the W4 engine run (many more passes) decides it.
- Evidence hierarchy for L1-D05 (external review): fp32 replay = the fp32 draft's greedy acceptance and tau
  sensitivity; W4 engine run = served-draft acceptance and exactness; concurrent CPU / GPU run = the real verify
  cost; held-out end-to-end benchmark = whether the chosen tau gives a real gain. tau is chosen by measured end-to-end
  decode throughput on held-out workloads (exact output preserved), never by tokens per pass. The replay keeps
  accepted-token counting and verify-row accounting separate (rows after a mismatch cost compute, add no tokens).
  The +13% to +21% range stays a calculated projection.
- (review) The 130 boundary observations come from 3 W1 passages, so they are ~3 clusters, not 130 independent
  passes: the ~1.2 sigma is optimistic even directionally. The W4 analysis uses more prompts (the 11 specplain prompts
  + held-out ones) and prompt-clustered intervals for every acceptance statistic.

## Overnight results 5 (2026-11-01 07:32): final gates and the warm-delay decision

Final build (bpts.cu back to the committed file; tracer, depth-0 default, 7B reuse / warm C API, server --bpts /
--lookup / --warm-delay-ms / H03-T): 0 compiler diagnostics; tracer on / off 2 / 2; 7B binding + reuse / warm 4 / 4;
regressions + served 161 / 161 (incl. the tight-loop test: back-to-back turns with --warm reuse exactly what
--reuse alone does, i.e. every warm skipped; the 7B served test; the served lookup test); 7B specplain at depth 0
11 / 11; EC1 validator VALIDATED.
**Warm-delay ablation, MEASURED (agent loop, same trajectories, 2 reps each), task wall s, 1.5B / 3B:** full (warm
after 200 ms idle) 2.39 / 2.39 and 3.61 / 3.61; no_warm 2.39 / 2.40 and 3.62 / 3.61; warm_now (the old immediate
warm) 2.91 / 2.85 and 5.01 / 5.02; plain 3.23 / 3.23 and 5.63 / 5.63. **Decision by the pre-registered rule: keep the
delay policy** (full == no_warm within the rep spread on both models; the idle-path TTFT gain of H03 is kept for
human-paced turns). The served agent configuration is 1.35x (1.5B) / 1.56x (3B) faster than plain serving on this
loop. Not measured: queue wait, wasted warm work and the active-warm collision tail (tracer ranges exist, not yet
captured): H03-P stays conditional on them.

## Two more external ideas screened on the CPU (2026-11-01 ~07:45): both killed

- **HC-0 vocabulary-cluster branch-and-bound (exact greedy head; materially different from the closed LH1 / LH1b,
  which bounded by a prefix of the hidden dimensions): KILLED.** Qwen3-0.6B (tied head 151,936 x 1,024), 768 real final
  states (teacher-forced repository text): rows prunable at the ORACLE threshold (the exact top logit) with
  bound h.c + ||h|| r, median: 0.06% / 0.41% / 1.21% at 256 / 1,024 / 4,096 k-means clusters (bar: 50%); the same
  for the 423 positions with top-1 - top-2 margin < 1 and the 59 with < 0.1. Cause, geometric: ||h|| ~ 109 and cluster
  radii 0.50-0.60 give ~54-65 logits of slack per bound against a median margin of 0.87: ~60x too loose; no clustering
  of a 1,024-dim head closes that (research/x5/results/head_cluster_screen.json). The oracle is the bounds' best case,
  so the real search was not needed.
- **TD-0 temporal delta-GEMV (a_t = a_{t-1} + W dq_t, exact per 64-chunk): KILLED.** Qwen3-0.6B, consecutive
  decode-like positions, the engine's per-64-chunk int8 activation quantisation: unchanged int8 elements 1.5% (q/k/v)
  / 4.0% (o) / 1.9% (gate/up) / 2.9% (down); entirely unchanged 64-chunks (weight sectors a delta pass could skip)
  0.0% for every group; deltas span the full +-254 (beyond one DP4A operand) (research/x5/results/
  delta_gemv_screen.json). Consistent with the closed PCI screen: each token's activations are a fresh vector.
- Register: HC-0 and TD-0 CLOSED with these numbers.

## Direction after the overnight checkpoint (external review, 2026-11-01)

No further search for ways to skip individual GEMV elements: research targets whole operations, whole memory
transactions or whole sequential phases. Prior record on the avenues proposed: exact structured sparsity is covered
by closed items (activation sparsity, FFN group sparsity, certified attention sparsity, tile dedup; W4 is asymmetric,
so a zero code is not a zero weight: exact zero tiles essentially do not occur), and reopening needs a materially
different mechanism; cross-layer reuse is covered by the closed cross-layer basis and MG-FAS (exact sharing needs
identical weights / operations across layers, none here); prefill / decode specialisation is where tonight's gains
came from (H03, the warm policy, reuse), with D1 (PA2 for the 1.5B) its open lever pending the numerics decision.
Whole-phase items, in order: copy drafts on 7B (skip the 59 ms draft phase on a match), L1-D05 (make the draft phase
~5x cheaper; VRAM fit first), batching (one weight read for many users, P3). The agent-loop result (1.5B 3.23 ->
2.39 s, -26%; 3B 5.63 -> 3.61 s, -36% vs plain serving) is the strongest system-level outcome; the six-task llama.cpp
comparison stays preliminary.

## Track L 3: copy drafts on the 7B (2026-11-01 morning): replay + one measured calibration

Data: the 7B's greedy outputs on the b1 trace prompts (28 requests x 128 tokens, all classes;
research/x5/l1_copy_gen.py), with the engine's own self-draft stats. **The 3-plane self-draft already saturates on
code edits** (128 tokens in 32 passes = 4.0 tokens per pass, the K3 maximum); rag / json / math / chat / agent 3.35 /
3.82 / 3.82 / 3.12 / 3.48. So on the 7B a copy draft can win only by being free (no ~54 ms draft phase) and longer
(> 3 drafts), not more accurate.
**CPU replay (research/x5/l1_copy_replay.py; P1 longest-suffix proposer; hybrid = a copy pass when P1 has a draft
from a suffix match >= L tokens, else a self-draft pass at the class's measured rate; time model calibrated within
4-7% to the measured self-only decode):** speedup over self-draft only, coverage c:
| class | KC3 L2 | KC7 L2 | KC15 L2 | KC15 L8 |
|---|---|---|---|---|
| code edit | 1.90 (c 0.97) | 2.17 | 2.38 | 2.22 |
| agent | 1.28 (c 0.46) | 1.25 | 1.12 | 1.32 |
| rag | 1.23 (c 0.47) | 1.14 | 0.96 | 1.00 |
| json | 1.00 (c 0.41) | 0.90 | 0.77 | 0.96 |
| math | 1.03 (c 0.38) | 0.93 | 0.77 | 0.97 |
| chat | 1.00 (c 0.10) | 0.97 | 0.91 | 1.00 |
Coverage and acceptance differ by class: code edit c 0.97 with acceptance ~1.0; json / math have frequent matches
whose continuations are usually wrong (acceptance 0.32 / 0.41 at KC3), so long caps lose there. KC3 L2 is the one
policy no class loses with. (A first version of the model had a +-5% rounding artifact in the self passes; fixed:
the zero-coverage columns now read exactly 1.00.)
**MEASURED calibration (GPU, `carthage-bpts lookupcmp`, one prompt per class, 128 tokens; the mode's lookup is
3-gram, adaptive 4 -> 15, and plain 1-row steps when there is no match, no self-draft fallback):** decode tok/s
plain / BPTS self K3 / lookup: code edit 19.7 / 33.0 / **47.6** (6.68 tokens per pass; lookup x1.44 over self);
rag 20.3 / 31.3 / 26.9; json 20.3 / 31.9 / 24.2; math 20.8 / 32.9 / 25.4; chat 21.0 / 29.4 / 21.5; agent 20.0 /
28.7 / 20.7; lookup == plain and BPTS == plain on every prompt. Calibration: a code-edit copy pass costs ~141 ms
measured (19 passes, 2.69 s, ~7-8 verify rows) vs ~96 ms in the replay's model: the model underestimates wide verify
passes by ~45%; self passes ~121 ms measured vs 111.8 modelled (+8%). Recalibrated [C]: code-edit hybrid ~x1.6 over
self (not x2.4), agent / rag ~x1.1-1.2, other classes ~x1.0 with KC3 L2 (lookup-only loses there: x0.72-0.86, so
the self-draft fallback is required).
Next (implementation gate): a hybrid in the BPTS engine (P1 copy pass when a suffix match exists, else the plane
draft; adaptive length capped by the measured wide-pass cost); gates: tokens == plain on all classes; measured paired
A B B A per class vs self-only; keep if code edit >= +25% and no class below -2%.

## Track L 3 built and kept: hybrid exact copy drafts on the 7B (2026-11-01 ~09:15)

native/engine_bpts.cu speculate(): when the context (prompt + emitted tokens) has an earlier repeat of its suffix
(>= CARTHAGE_COPY_MIN = 2 tokens, longest first, at most 32), the pass verifies the <= CARTHAGE_COPY_DRAFT tokens that
followed it (P1) instead of drafting on the planes; else the usual plane-draft pass. Verified by the same rule as
every draft, so the tokens are plain greedy's. Stats: copy_passes / copy_accepted (C API stats[8..9]).
**Exactness, MEASURED:** specplain 4 / 4 PASS (KC3 and adaptive-15, on the 11 standard prompts and the 28 class
prompts); 336 / 336 benchmark requests token-identical to the recorded greedy outputs; default-path 7B tests 4 / 4.
**Screen (quiet):** KC3 vs adaptive-15 per class (code / agent / rag / math / chat / json): KC3 1.946 / 1.249 /
1.148 / 1.045 / 1.022 / 0.991; adaptive-15 1.898 / 1.215 / 1.097 / 1.003 / 1.008 / 0.975: KC3 wins.
**Confirmation, paired A B B A / B A A B (4 block pairs x 28 prompts x 128 tokens), MEASURED speedup over self-draft:
code edit x1.916 (pairs 1.915 / 1.917 / 1.959 / 1.912), agent x1.246, rag x1.135, math x1.035, chat x1.017, json
x0.992; GATE PASS** (code >= +25%, no class < -2%). Copy passes: 0.98 of all passes on code (2.97 accepted per copy
pass), 0.43 agent, 0.45 rag, 0.39-0.41 math / json, 0.08 chat. The replay's KC3 prediction (code x1.90) held; the
later "recalibration" to ~x1.6 was too pessimistic (KC3 copy passes stay at 4 verify rows, where the wide-pass penalty
measured with lookupcmp does not apply). Decision: default on at KC3 (CARTHAGE_COPY_DRAFT=0 turns it off); the 7B
served path inherits it. Gates for the default: queue 12 (7B tests, specplain at the defaults, regressions + served,
validator).
Queue 12 result: 7B tests 4 / 4, specplain at the defaults PASS on both prompt sets, validator VALIDATED; one
regression FAILED: tests/test_trace.py::test_bpts_trace_on_equals_off (17 log lines vs 39 passes): copy passes counted
in S.passes but wrote no CARTHAGE_TRACE line. Fixed: a copy pass writes the plane pass's fields plus "copy": true
(draft = the copied tokens, target = the verifier's argmaxes); copy_draft fills a caller vector (GCC 14 raised a false
-Wfree-nonheap-object on the returned temporary in the -fPIC build only). Rerun (results/q13_gates.log): trace + 7B
native + reuse tests 6 / 6, specplain at the defaults PASS on the class prompts and on the standard prompts (results/q13_specplain_7_12_* and q13_specplain_15_16_*: 28 / 28 copy cases and 11 / 11 standard prompts, speculative K = 3 == plain in each; recorded 2026-11-04, N5 G48).

## L1-D05 step 1, VRAM go / no-go: NO-GO (2026-11-01, results/l1_d05_vram.json, research/x5/l1_d05_vram.py)

MEASURED (nvidia-smi, the real engines loaded together): 7B at LO 0 (no low-plane cache) 3090 MiB; + the 0.5B W4
draft engine 3476 MiB; 3480 after runs; cap 3400 MiB -> does not fit (~80 MiB over). The 0.5B's own decode cost,
MEASURED: 2.91 ms per token (the ~3 ms assumed [C] held). Per the pre-registered rule ("VRAM fit check first: if the
0.5B does not fit at LO 0, stop") L1-D05 is stopped; the replay results above stay as measured facts, the +13..21%
stays an unrealised projection. Reopen only with a materially different fit (each needs its own gate): the 7B at
max_len 1024 (~ -60 MiB [E]) or a W4 embedding / tied head for the 0.5B (~ -70 MiB [E]); copy drafts (kept, above)
already take the cheapest share of the draft-phase saving on the repetitive classes.
Codex review of the copy-draft diff (2026-11-01 ~10:30, 4 findings, all rejected with evidence): (P0) "stats ABI
writes [8..9] into legacy 8-double buffers": every caller is in-repo and sized 10 (runtime/native_bpts.py,
server_main.cpp Bpts; the 7-double buffer at server_main.cpp:194 is the dense backend's); (P1 x2) "KV rows past an
EOS / a stopped callback": the copy path mirrors the committed plane path's stop handling, and reuse keys only on
prefilled prompt rows (capi_bpts.cpp: prev = the prompt, valid = no decode-written row), so decode rows past the
emitted prefix are never read; (P2) "COPY_MIN=1 allowed": a 1-token match is verified like any draft (exact); the
2..32 range was the spec's default, not a correctness bound. Committed 8e5c0eb.

## TL4: length-tiered copy drafts (pre-registered 2026-11-01 10:45; research knobs, default off)

Hypothesis: long suffix matches (>= 12-16 tokens) accept far more of a long continuation than short ones, so
drafting more tokens only on long matches buys the wide-pass gain on code without the short-match losses that made
adaptive-15 lose to KC3 (measured 1.898 vs 1.946 on code). Replay [C, research cost model, which underprices wide
passes by ~45% at 7-8 rows (lookupcmp)]: S3 L16 K15 code x2.39 vs KC3 x1.90, other classes within 0.01 of KC3;
S3 L12 K7 code x2.15. Engine: CARTHAGE_COPY_LONG_K (0 = off) / CARTHAGE_COPY_LONG_MIN; same acceptance rule.
Gates (queue 13, results/tl4_bench.jsonl, tl4_ab.log): specplain PASS for both configs on both prompt sets; screen
KC3 / L12K7 / L16K15 / KC3; paired A B B A / B A A B (4 block pairs) of the winner vs KC3: keep (default on) only if
code edit >= x1.05 and no class < x0.99 (median over pairs) with every request's tokens == the recorded greedy
output; else the knob stays off and TL4 is closed.
**TL4 result, MEASURED (queue 13): GATE FAIL, closed (knob stays off).** specplain 4 / 4 PASS (both configs, both
prompt sets); 336 / 336 requests token-identical. Screen vs KC3: L12K7 code x1.034 (others 0.988-1.013), L16K15 code
x1.023 (others 0.988-0.998). Paired A B B A (4 pairs) L12K7 vs KC3: code x1.032 (1.035 / 1.002 / 1.043 / 1.029),
agent x1.009, chat x0.999, json x1.000, math x1.000, rag x0.985: below the x1.05 code bar and the x0.99 floor.
Why: accepted tokens per code copy pass doubled (2.97 -> 6.14) but a wide pass costs ~2x (the CPU residual is
compute-bound above 4 rows, +~10 ms per row), so tokens per second barely moved. The replay's +25% was its
known wide-pass underpricing. Consequence: longer exact drafts pay only if the CPU residual per extra row gets
cheaper -> L-CR (queue 14: kernel variants and thread sweep) is now the gating item for every wide-pass idea.

## L-CR, L-QW step 0 and the L1-D05 host-embedding probe (2026-11-01 ~11:40-12:10)

**L-CR (queue 14, research/x5/lcr_bench.cpp, CPU only, synthetic plane bits, 20 layers with the 7B shapes),
MEASURED, ms per verify pass, 10 threads:** production M1 37-39, M4 45-46, M5 55-56, M8 87-90, M12 152-153, M16
205-207 (~+13 ms per row above 4, matching the engine's +~10). Row-chunked variants (rows in register-sized chunks of
2 / 3 / 4 inside each weight block; bit-identical): no gain (M5 62-64 vs 55; M16 193-207 vs 205), so register spills
are not the cost; the per-row cost is the lookup op count (32 port-5 shuffles per 2,048 weight bits per row).
Threads, production kernel: 6 threads M4 41.8-42.2 / M8 78.8-83.3 / M16 185-193 vs 10 threads 43.6 / 87-99 / 211
(12: 44.7-59.6 / 84-116 / 202): one thread per physical core is ~5-12% faster when compute-bound (10 threads on 6
cores leave the threads sharing a core with double work under a static split). Not adopted: PREREG_OMP1R chose 10
end-to-end with the engine's own 2 spinning host threads present (absent here), and at the default M4 the difference is
~2 ms per pass (~1.6% [C]); a per-M thread count (HWT1b plumbing exists) would only matter for wide passes, which TL4
showed do not pay. Conclusion: ~10-13 ms per extra verify row is this machine's floor for the exact LUT residual;
wide-draft ideas are closed on this hardware.
**L-QW step 0 (the quiet depth-0 nsys trace, research/x5/lqw_step0.py), MEASURED per pass (238 passes, 80 hand-offs
each):** waits 10.94 ms = GPU kernels 10.19 + copies 0.28 + GPU idle 0.47: the host waits on real GPU work, not on
latency. By stage: qkv 8.41 ms (median 3.7 us, mean 420 us: the first uncached layer after the run of 8 cached,
all-GPU layers), o 0.99, gate / up 0.06, down 1.48. Host gap from each residual's end to the next wait: 61.5 us median,
5.09 ms per pass = 6.24 kernel launches (39.6 us) + 2 D2H memcpy calls (11.6) + an event record (2.0), traced costs.
Ceiling of hiding the launches (graph segments between hand-offs, or a chain pre-enqueued behind a GPU-side flag
wait): ~3-4 ms untraced [E] = ~2.7-4.5% [C], at the pre-registered +3% gate: not admitted now (large change, gain at
the gate); recorded with the numbers.
**L1-D05 fit with the 0.5B embedding on the host (CARTHAGE_EMBED_HOST=1, results/l1_d05_vram_embed_host.json),
MEASURED: no change** (3476 MiB): the 0.5B's embedding is tied to its LM head, which needs the table on the GPU (E2
applies to untied tables). L1-D05 stays stopped. Recorded (not pursued): a draft-only vocabulary-pruned head (exact,
since verification decides; saves ~50 MB and speeds the draft) plus shorter max_len would fit, but the external draft
path is multi-day and the LO 0 verify penalty leaves ~+0-13% [C].

## Served-7B OpenMP bug found and fixed; 7B agent benchmark (2026-11-01 12:00-12:25)

**First 7B agent run (queue 15, results/agent7b), MEASURED:** Carthage --bpts 33.7-36.9 s (copy drafts on) vs 32.1
(off) vs llama.cpp tuned 7B (fa on, -ngl 20, 6 threads, ngram-simple) 43.2 s; same 240 tokens, 4 / 6 tasks each.
Copy drafts were SLOWER served while faster in the engine. Diagnosis: (1) research/x5/agent7b_probe.py (the same
requests straight through the engine): prefill 14.8-15.1 s either way, decode 6.17-6.23 s copy on vs 7.48-7.52 off
(x1.21); (2) research/x5/agent7b_server_probe.py (client timing on the server): TTFT equal (~14.2-14.5 s), decode
~20-22 s (3x the engine's), warm on / off no difference; (3) threads of a live server: TWO OpenMP teams: the load ran
on main() thread, whose team (9 workers) stayed spinning at ~102% CPU each under OMP_WAIT_POLICY=ACTIVE, while the
engine thread's own team ran the CPU residual at ~15% CPU per thread. Every served 7B decode since Track L 2 ran ~3x
slow (the dense backend has no CPU residual on these models, but the fix covers every backend).
**Fix:** native/server_main.cpp builds the backend on a short-lived thread joined at once (libgomp releases a thread's
pool at its exit): one team after the fix (6 threads idle; 9 workers + the engine thread at ~104% during decode).
**After the fix, MEASURED (queue 16):** server probe total 21.4-21.6 s copy on vs 22.1-22.4 off (TTFT 14.1-14.4);
server tests 136 / 136; **7B agent benchmark: Carthage 21.70 / 21.87 s (copy on) vs 22.48 / 22.55 (off) vs llama.cpp
43.23 s live; replays on identical request sequences: Carthage 19.77 s on llama's requests, llama 43.32 s on
Carthage's: x2.19.** The served 7B agent loop went 33.7-36.9 -> 21.7-21.9 s (-37..-41%). Prefill is now ~65% of the
loop (14 of 22 s): the next 7B agent lever is prefill / reuse, not decode. Codex review: 2 P2 findings rejected
(thread-creation failure at start-up: the existing engine thread has the same exposure; a stale .jsonl in a fresh run
directory would appear under its own name, not merge).

## CR1: class-preserving prompt reuse on the 7B (2026-11-01 12:30-12:55): KEPT (server --bpts --reuse 64)

Why it is materially different from AG1-PC's failed unaligned reuse (which re-prefilled short tails on GEMV where a
fresh prefill ran GEMM): every 7B prefill op is per row except qlinear's kernel class (<= 16 rows GEMV kernels whose
results depend on M; > 16 rows one GEMM kernel, qgemm2, no split-K, row results independent of the other rows; PA1
attention for > 16 rows is byte-identical to decode attention's M > 1 path). So a keep is exact wherever every row
meets a fresh prefill's class: prefill() now chunks on absolute 256-row boundaries (unchanged from an aligned start);
mode 2 keeps the longest common prefix unless the first re-prefilled chunk would have <= 16 rows (then it backs off to
end - 17, or to the boundary), and only rows computed by GEMM-class chunks are reused (gemm_rows).
**Gate (pre-stated with the build; tests/test_bpts_reuse_cr1.py), MEASURED: 24 / 24** - 23 reuse points across the
chunk phases (1, 16, 17, 40, 130, 239-257, 300, 495-513, 590; tails 2-300 rows; unaligned keeps; a cached prefix
whose last chunk ran on GEMV, whose rows must not be reused) and a warmed 3-turn conversation: greedy tokens identical
to fresh and prefill logits bit-identical every time; reused rows match the independent statement of the rule;
existing 7B reuse / native tests pass; regressions + served 163 / 163 (the 7B served chat with --reuse 64 --warm equals
no reuse and reuses more rows than --reuse 512 --warm). Codex review: no P0 / P1.
**7B agent benchmark (queue 17, results/agent7b_cr1), MEASURED:** CR1 18.25 / 18.30 s vs whole-chunk reuse 21.83 /
21.90 s (-16.5%), llama.cpp tuned 7B + ngram 43.26 s: x2.37 live; on identical request sequences 16.48 vs 43.42 s:
x2.63. Same 240 tokens, 4 / 6 tasks. The served 7B agent loop today: 33.7-36.9 s (morning) -> 18.3 s.

## PF-OV: overlapped prefill plane copies on the 7B (2026-11-01 13:00-13:45): KEPT (default on)

Step 0, MEASURED (nsys, 7B prefill at 144 / 256 / 893 tokens): prefill costs per 256-row chunk, almost independent of
its rows (144: 655 ms, 256: 705, 893 = 4 chunks: 2,777); per chunk qgemm2 ~408 ms (two 128-row M tiles even for 144
rows), rebuild_w4 ~84, attention ~62, and the host low planes' H2D copies ~138 ms (0.58 GB at 5.98 GB/s, pinned) with
ZERO overlap with kernels: each linear's copy sat on st_ before its rebuild.
Change: the host-resident low planes of a chunk are copied on their own stream into two staging buffers, one linear
ahead, ordered by events (copy i+2 waits for rebuild i, the buffer's only reader; rebuild i waits for copy i); the
second buffer (+8.5 MB) is allocated last in init; CARTHAGE_PF_OVERLAP=0 restores the serial copy.
**Gates, MEASURED:** prefill logits and 16 greedy tokens bit-identical to the pre-change build (30c1b52) at 7 prompt
lengths (20 .. 1,500: 1-6 chunks, a 9-row GEMV tail), twice, and with the switch off; 7B tests 28 / 28 (incl. CR1);
specplain PASS (both prompt sets); regressions + served 163 / 163. Prefill ms off -> on: 20 tokens 402.6 -> 321.3
(-20%), 144: 657 -> 560 (-15%), 256: 714 -> 610-638, 893: 2,820 -> 2,461-2,530 (-11..-13%), 1,500: 5,020 -> 4,527-4,596.
**7B agent benchmark (results/agent7b_pfov): 16.56 / 16.65 s (CR1 + PF-OV) vs 18.25 / 18.30 (CR1) vs whole-chunk
reuse 20.25 / 20.35; llama.cpp 43.23 s live: x2.61; identical request sequences 15.07 vs 43.35 s: x2.88.**
Codex review: (P1) the overlap path copies L.k columns while the serial path used the call's K: guarded (a mismatch
throws; they are equal for every linear), rebuilt, bit-identity and 7B tests rechecked (IDENTICAL; 25 / 25); (P1) a
failed event record leaving a buffer unprotected: rejected (a failed cudaEventRecord means a broken context, where
every later CUDA call fails too).
Next prefill levers (measured costs, not built): a 64-row M-tile variant of qgemm2 for chunks / tails of <= 64 rows
(the 128-row tile computes 2x the rows for a 40-row CR1 tail; exact only if every output element keeps its operation
sequence), and rebuild_w4 (84 ms per chunk) fused into the GEMM's loads.

## PF-T64: 64-row qgemm2 tiles for a pass's last <= 64 rows (2026-11-01 13:50-14:35): KEPT (default on)

qgemm2's per-output arithmetic (exact int32 dp4a per 64-k step, then facc += xs * (s * iacc + off * asum) in step
order, bias last) does not depend on the tile shape (PF2 already proved a different tiling byte-identical), so the
kernel is templated on BM (128; 64 = 4 x 4 outputs per thread) and launch_qlinear runs whole 128-row tiles, then the
remainder (M % 128 in 1..64) on 64-row tiles at row-offset pointers; CARTHAGE_QGEMM_T64=0 restores one launch. It
serves the dense engines' prefill as well.
**Gates, MEASURED:** 7B prefill logits + tokens bit-identical to the pre-change build at 7 lengths (x2); dense 1.5B /
3B prefill logits + 24 greedy tokens bit-identical at 9 lengths each (36 / 36, research/x5/pf_dump_dense.py);
kernel + dense tests 221 passed (1 skipped); 7B tests 28 / 28; specplain PASS (both sets); regressions + served
163 / 163; Codex review: no P0 / P1. 7B prefill: 20 tokens 321 -> 253 ms (-21%), 144: 560 -> 507-515 (-9%); lengths
with no <= 64-row remainder unchanged (same launches; +-3% run drift).
**7B agent benchmark (results/agent7b_t64): 15.94 / 16.04 s** (from 16.6 with PF-OV, 18.3 CR1, 21.9 whole-chunk
reuse, 33.7-36.9 this morning before the server OpenMP fix); llama.cpp 43.42 s live: **x2.72; identical request
sequences 14.39 vs 43.38 s: x3.01**.

## Dense agent head-to-heads on the current server (queue 20, 2026-11-01 14:43, results/agent4), MEASURED

| model | Carthage live | llama.cpp live (fa off / on) | Carthage on llama's requests | llama (fa on) on Carthage's |
|---|---|---|---|---|
| 1.5B | 2.69 s (3 / 6) | 7.85 / 6.44 s (2 / 6) | 2.80 s (vs llama's 6.44) | 4.93 s (vs Carthage's 2.69) |
| 3B | 4.78 s (2 / 6) | 4.85 / 5.96 s (1 / 2 of 6) | 3.41 s (vs 5.96) | 9.62 s (vs 4.78) |
| 7B (queue 19) | 15.94 s (4 / 6) | - / 43.42 s (4 / 6) | 14.39 s (vs 43.42) | 43.38 s (vs 15.94) |
On identical request sequences Carthage is x2.3 / x1.8 (1.5B), x1.75 / x2.0 (3B), x3.0 / x2.7 (7B) faster; the 3B
live loss of the morning (8.14 vs 4.91 s) was the immediate warm, fixed by the warm delay.
Exactness check of the changed outputs (1.5B 270 -> 266 tokens, 3B 167 -> 168 vs the morning): 0 requests with an
identical input and a different output (both models); the only divergence is task 2, whose tool output reads
native/engine_bpts.h, edited today (CR1). Caveat recorded: the agent tasks read the live repository, so a commit that
edits a file they read changes the prompts; cross-commit comparisons use replays or same-commit pairs.

## Agent benchmark made cross-commit stable; fixed-input baselines (2026-11-01 ~16:30, external review)

Rule adopted (review): cross-commit comparisons replay captured request inputs, never tasks reading the live tree.
(1) research/x5/agent_bench.py: the tools read a pinned snapshot (git archive of REPO_PIN = aff9ccc, extracted once
under ~/.cache/carthage-agent-repo/<pin>; AGENT_REPO_PIN overrides; each live record names its pin), so working-tree
edits never change live prompts. (2) research/x5/agent_inputs/{1.5b,3b,7b}.jsonl: canonical captured inputs (the
2026-11-01 Carthage live runs at aff9ccc: 10 / 13 / 14 requests); `agent_run.py fixed MODEL OUTDIR` replays them on
Carthage (x2) and llama.cpp (fa on): the cross-commit instrument. Limit (as for every replay): output lengths are the
recorded ones, an engine stopping earlier at EOS does less work.
**Fixed-input baseline at 526d3e5, MEASURED (queue 21, results/agent_fixed/base):** 1.5B Carthage 2.61 / 2.61 s vs
llama.cpp 4.91 (x1.88); 3B 4.48 / 4.48 vs 9.49 (x2.12); 7B 14.40 / 14.59 vs 43.37 (x2.98). Run to run: 0.0-1.3%.

## 7B batching step 0 (queue 22 + llama7b_batch.py, 2026-11-01 16:39-17:10), MEASURED

carthage-bpts multi (users share each verify pass, users x (K + 1) <= 16 rows), 16 prompts < 128 tokens
(results/batch_prompts.json), 128 tokens, every user's tokens == a solo decode (exact 1 in all 11 runs); decode only:
| users | K3 aggregate / per user | K1 | K0 (max gap) | llama.cpp tuned 7B, -np U (plain) |
|---|---|---|---|---|
| 1 | **32.3** / 32.1 | 28.5 | 21.3 (53 ms) | 10.4 |
| 2 | 41.9 / 20.8 | **46.5** / 23.2 | - | - |
| 4 | 44.7 / 11.2 | 52.4 / 13.0 | **64.8** / 16.1 (66 ms) | 22.5 / 5.6-7.0 (gaps to 4.6 s: prefills interleaved) |
| 8 | - | 48.4 / 6.1 | **67.7** / 8.4 (124 ms) | 23.0 / 2.9-3.1 |
| 16 | - | - | 61.8 / 3.8 (267 ms) | 28.8 / 1.8-2.5 |
Findings: (1) the best speculation depth falls with concurrency (verify rows are the shared budget and each costs
~10-13 ms of CPU residual: rejected drafts waste rows other users would fill): K3 at 1 user, K1 at 2, K0 at 4+;
a concurrency-aware K gives 32 -> 47 -> 65-68 tok/s aggregate, all exact (K never changes tokens). (2) The ceiling
~68 tok/s (8 users) is the CPU residual; 16 users lose to 8. (3) vs llama.cpp at the same concurrency: x3.1 (1), x2.9
(4), x2.9 (8), x2.2 (16) aggregate, with far smaller worst gaps.
Next (P3 serving, not built): the server's 7B backend is single-stream; batching needs a scheduler that merges
concurrent requests into generate_multi rounds (join / leave between rounds, per-request prefill with CR1 reuse per
slot, K by active users), gated on per-request tokens == solo, aggregate and per-user tok/s, p50 / p95 TTFT and gaps
under an open-loop load, vs llama.cpp -np at the same load.

## P3: continuous batching for the served 7B (2026-11-01 17:00-18:40): BUILT (opt-in --bpts-slots N)

Engine (native/engine_bpts.cu): batch_join(slot, prompt, keep) prefills a slot on its CR1-kept rows and returns the
first greedy token; batch_round(users, K) is one round of generate_multi's scheme at depth 0 with speculate()'s copy
drafts: per user an exact copy draft where its history repeats, else batched plane drafts (k <= K, rows <= 16), one
verification pass over every user's rows, per-user acceptance as speculate(). C API (native/capi_bpts.cpp):
cbpts_create_slots + cbpts_batch_stream: a scheduler thread owns the engine; greedy requests join free slots (the
slot with the longest CR1 keep), take part in rounds and leave between rounds; K by active users (3 / 1 / 1 / 0 for
1 / 2 / 3 / 4+, the step-0 grid; CARTHAGE_BATCH_K); a sampled request runs alone through stream() once the batch
drains; tokens reach each caller's own thread (the server's callback, stop strings and cancellation unchanged).
Server: --bpts-slots N (default 1 = the single-stream path, unchanged); each job runs in its own thread when the
backend batches (no idle warm; CR1 per slot keeps the prompts); the per-run reused metric is per thread.
**Gates, MEASURED:** tests/test_bpts_batch.py 3 / 3 (7 staggered greedy requests over 3 slots with queueing == solo
tokens; a request cancelled after 5 tokens == the solo prefix, the others unaffected; a sampled request in the mix ==
the solo sampled tokens for its seed; per-slot CR1 reuse keeps tokens; per-request drafted / accepted / copy stats);
served: --bpts-slots 3 with 4 concurrent chats == the 1-slot server's answers; 7B tests 31 / 31 and regressions +
served 164 / 164 (queue 23, before the Codex fixes); after them (queue 25): 7B tests 31 / 31, specplain PASS (both
sets), regressions + served 164 / 164; lint then failed once (clang-tidy: an assignment inside an if, rewritten),
lint 0 and the batch / 7B / batched-server tests rerun on that final build (6 / 6). Codex: round 1, 5
findings, all fixed (enqueue notify under the lock; destroy cancels a running sampled request; reuse mode snapshotted
under the lock and stream-layer changes refused on a batching handle; no handle leak when the thread cannot start;
per-request round stats); round 2, 2 findings, fixed (the solo pointer cleared before finish; set_reuse refused while
requests are in flight).
**Open-loop load, MEASURED (research/x5/load_bench.py: Poisson arrivals, 16 streamed greedy chats, 128 max tokens):**
| engine | aggregate tok/s at 0.2 / 0.5 / 1.0 req/s | TTFT p50 / p95 at 1.0 req/s | decode p50 per user | gap p95 | peak MiB |
|---|---|---|---|---|---|
| Carthage 1 slot (2048) | 22.5 / 25.6 / 25.9 | 15.3 / 27.9 s | 28.7 | 135 ms | 3384 |
| Carthage 4 x 1024, LO 120 | 23.7 / 40.7 / 41.8 | 6.6 / 10.6 s | 12.5-14.6 | 600-780 ms | 3380 |
| Carthage 2 x 1024, LO 240 | 23.6 / 35.0 / 35.7 | 9.6 / 16.1 s | 20.7-21.9 | 350 ms | 3392 |
| llama.cpp -np 1 | 9.5 / 9.9 / 10.0 | 35.7 / 68.9 s | 10.7 | 109 ms | 3256 |
| llama.cpp -np 4 | 16.2 / 19.9 / 21.3 | 9.9 / 17.3 s | 6.1-7.1 | 760-870 ms | 3370 |
(Carthage 4 x 1024 at LO 240 reached 43-45 tok/s but peaked at 3,514 MiB > the 3,400 cap: invalid, not a result.)
Under load the 4-slot server gives x1.6 the single-stream throughput and x2.3 lower TTFT, x2.0 llama.cpp -np 4's
throughput with x1.5 lower TTFT and x2 the per-user decode rate. Costs: per-user decode falls when users share
passes (the CPU residual bounds the pass), and a joining request's prefill (0.3-0.65 s) stalls every user's round:
the p95 gap. VRAM rule: slots x max_len KV (57 KB per position) must fit under the cap with the chosen LO cache (the
server does not check it; the run records its peak).
Next levers (not built): interleave a joining prefill in chunks between rounds (gap p95), a per-request K by its copy
coverage, and the slot count / LO cache trade-off chosen from the measured load.

## Long context on the 7B (2026-11-01 18:45-19:50): beyond 4,096 positions (L4) KEPT; step 0 measured

**Step 0, MEASURED (research/x5/long_ctx.py, natural text = docs/ROADMAP.md tokens, 128 greedy tokens, copy drafts off):**
Carthage 2048 / LO 240 (3,384 MiB) and 4096 / LO 120 (3,362 MiB): prefill 512 -> 3,900 tokens 1.36 -> 16.05 s
(377 -> 243 tok/s), decode 32.5 -> 24.0 tok/s. The decode drop is the TEXT, not the context: per pass 97.5 ms at 512
vs 98.7 ms at 3,900 (nsys, graph nodes; verify attention 1.3 -> 7.6 ms, draft attention 1.8 -> 4.4 ms per pass), the
tokens per pass differ (3.3 vs 2.4) because the prompts come from different parts of the document: context costs
~5% of a pass at 3.9k, not a lever. llama.cpp ctx 4096 -ngl 20 (3,378 MiB): prefill 5.59 -> 47.75 s (92 -> 82
tok/s), decode 10.2 -> 8.55 tok/s: Carthage x3.0 prefill, x2.8 decode at 3,900.
**The limit was the stored RoPE table (4,096 rows: "max_len exceeds the RoPE table").** tools/rope_extend.py computes
the tables with the engine's own torch formula and writes a sidecar only if its first 4,096 rows equal the stored
ones bit for bit (CUDA does: every row; a first attempt read the tables at the wrong offset, the 256-byte blob
alignment, and refused, as designed); the engine loads it via CARTHAGE_ROPE_TABLE only when max_len exceeds the stored
table, re-checking the base rows against the arena bit for bit, else refuses (rows bounded after Codex P1: an
overflowing header). Gate (tests/test_bpts_long.py 2 / 2): refused without the table and with a 1-bit-wrong one;
max_len 4,096 vs 6,144 (LO 0) identical prefill logits and tokens below 4,096; K3 == K0 tokens on a 5,000-token
prompt; 6,144 / LO 0 = 3,342 MiB. 7B tests 33 / 33, specplain PASS, lint 0.
**6k context, MEASURED (queue 27):** Carthage 6144 / LO 0 at 1,900 / 3,900 / 5,900 tokens: prefill 6.27 / 16.09 /
29.31 s, decode 20.1 / 23.6 / 22.2 tok/s; llama.cpp ctx 6144 at its best fit -ngl 18 (3,236 MiB): prefill 22.1 /
48.1 / 77.0 s, decode 8.42 / 7.34 / 6.18 (-ngl 16: slower): x2.6 prefill, x3.6 decode at 5,900 tokens. VRAM bounds
the 7B near ~7k positions at LO 0 (fp16 KV, 57 KB per position); beyond that needs int8 KV (a numerics tier).

## Open items after P3 / L4 (2026-11-01 evening): results and decisions

**Item 3, the weight-rebuild kernel: PROFILED, NOT IMPLEMENTED.** Nsight Compute on a 7B prefill: rebuild_w4 runs at
75-78% of DRAM peak (143-148 GB/s, SM 80%) on the large matrices, 56% on the small ones; qgemm2 is compute-bound (SM
75%, DRAM 9%). A faster standalone rebuild can recover at most ~20% of its time (~17 ms of a ~600 ms chunk, ~1.5% of
the 7B agent loop [C]) - below the 4-8% estimate, so it fails the stated condition. Fusing the rebuild into qgemm2's
loads (saving the W4 write + read) puts the bit unpacking on a compute-bound kernel's critical path: estimated net ~0
for full chunks to -18% for <= 64-row prefills [C], high complexity: recorded, not pursued.
**Item 2, per-request draft depth by prompt repetition: KILLED by its screen (queue 28).** The pinned 28-prompt copy
benchmark (copy drafts on) at K = 1 / 2 / 3 / 4 / 5 and K3 twice; 336 / 336 requests token-identical. Oracle best K
per request vs K3: 1.9% of decode time, against a noise-only control of 0.9% (the best of the two identical K3
blocks): the real ceiling is ~1%; the best fixed K per class: 0.6% (rag K1 x1.031, code K2 x1.012, others K3 best).
Below the 3% kill gate: no selector built; K3 + copy drafts is at the knee for every class.
**Item 1, joining prefill in pieces (P3b): BUILT as an opt-in knob (CARTHAGE_BATCH_PIECE, default 0).** Engine:
batch_join_begin / batch_join_piece (a piece stays inside one absolute 256-row chunk and never leaves a <= 16-row
remnant, so every piece is GEMM-class or a whole cold chunk: rows equal a fresh prefill's by the CR1 property);
scheduler: a joining slot is reserved, advances one piece per round while others decode, all at once when nobody does.
Gate tests/test_bpts_batch_piece.py 2 / 2 (short and 600-900-token prompts crossing chunk boundaries, staggered,
queueing, a cancelled request: tokens == solo) + tests/test_bpts_batch.py 3 / 3.
Load, MEASURED (4 x 1024, LO 120, the same Poisson arrivals, pieces in order A B C C B A, +-1% between repeats):
- short chat prompts (queue 29): no effect (gaps p95 123-134 ms, p99 ~340 ms for 0 / 64 / 128): a short join is one
  prefill call whose fixed cost (~300 ms: the whole model's weights) a piece cannot split;
- agent-like 538-845-token prompts (queue 30, rates 0.25 / 0.5): piece 0 / 256 / 128: gap p95 1841 / 862 / 556 ms,
  p99 2541 / 874 / 574 ms; TTFT p50 11.0 / 11.9 / 15.1 s; request latency p50 17.3 / 21.1 / 22.0 s, p95 27.1 / 28.8 /
  35.9 s; aggregate 15.0 / 14.4 / 12.8 tok/s. A trade-off, not a win: -53..-78% worst stalls for the users already
  decoding against +22..27% median request latency (a joiner's prefill is stretched across rounds and pays the
  per-call fixed cost more often). Kept opt-in (candidate); 256 is the setting for smooth-streaming deployments.

## Further improvements, screened from traces (2026-11-01 night)

Trace basis: a 3,900-token 7B prefill (nsys, graph nodes) = 15.8 s of kernels: qgemm2 47.5%, PA1 prefill attention
40.1%, rebuild_w4 9.8%. Batched rounds: the CPU residual is the pass's bound and compute-bound above 4 rows.
**PA-R16 / PA-R4 (PA1 rows per tile; register: new - PA1 was designed at 8 rows, never varied): KILLED.** Hypothesis:
PA1 at long context is K / V-bandwidth bound from its 8-row reuse. Every tile size is byte-identical by construction
(per row: the warp-position map, dot product, online softmax and merge are untouched): build/test_prefill_attn 0 / 432
differ at 4, 8 and 16 rows, and the 7B prefill dumps (7 lengths) are identical. Measured 3,900-token prefill (4096 /
LO 120, order A B B A): 16 rows 20.10 / 20.25 s vs 8 rows 15.75 / 16.23 s (+27% slower); 4 rows 16.40 / 16.52 s vs 8
rows 15.90 / 16.30 s (no gain). 8 rows is the local optimum: the kernel is occupancy / latency bound, not K / V
bandwidth bound. Gate (>= 5% faster): failed both ways; code reverted (no knob).
**BT-PCIe (the existing PCIe tier in BATCHED passes; register: L-PCIe measured single-user only - "cuts the CPU
residual, not the pass", not ported): KEPT as an opt-in server configuration (--bpts-stream-layers N).** Materially
different hypothesis: with 8-16 rows per pass the CPU residual is compute-bound and THE bound, RAM bandwidth is free
for the DMA, so streaming n non-cached layers' low planes to the GPU (full W4 GEMV there) shortens the pass. A
streamed layer is a numerics configuration like the LO cache: exact against its own plain verification (every
multi run checked each user vs solo on the same configuration; tests/test_bpts_batch_stream.py: a 3-slot handle at
LO 60 + 14 streamed == the 1-slot engine on that configuration), a different reference from LO 240 / 0 streamed.
Closed batches, MEASURED (carthage-bpts multi, K0, 128 tokens, A B C D D C B A): 8 users 0 / 6 / 10 / 14 streamed:
67.7-68.2 / 74.1-74.7 / 80.1-80.2 / 82.1-83.3 tok/s (+22%), verify ms per round 117 -> 96; 16 users 0 / 10 / 14:
62.6-64.5 / 79.7-83.1 / 89.9-93.1 (+44%), 250 -> 173 ms.
Served, open-loop (short chats, the same arrivals; the ring costs ~58 MB, so streamed configs drop to LO 60; every
peak <= 3,396 MiB): 4 x 1024: LO 120 / 0 streamed 43.0-43.5 tok/s at 1-2 req/s vs LO 60 + 14: 40.8-41.5 (-5%) and +
18: 35.2-35.6 (-18%): with 4 users the K policy gives 4-row passes, where the residual is RAM-bound and the DMA
competes for RAM (and LO 60 loses 2 cached layers): no gain. 8 x 512 (A B C C B A, repeats within 0.3%): LO 120 / 0
(control) 44.6-44.7 / 45.8-46.0 tok/s at 1.0 / 2.0 req/s vs LO 60 + 14: 47.6-47.8 / 49.8-49.9 (+7..9%), latency p50
12.0 -> 10.7 s, gap p50 124 -> 107 ms, per-user decode 6.7 -> 7.7 tok/s; + 10: +2..3%. Guidance: streaming pays only
when passes carry ~8+ rows (8+ slots under load); 8 slots vs 4 (no streaming) also cut TTFT p50 6.3 -> 0.55 s at 1
req/s (less queueing) at the cost of per-user decode (12.9 -> 6.7 tok/s) and gap p95 (124 -> 392 ms): reported, the
deployment chooses. Single-user cost of streaming was measured historically (-3%); a 1-slot server keeps 0.
**Codex review of P3b + BT-PCIe (6 findings):** accepted 3 - the "all at once" join is now an explicit flag (a piece
size equal to the prompt length no longer prefills everything while others decode), the documented piece bound is
max_rows + 16 (the no-remnant rule extends a piece to its chunk's end), CARTHAGE_BATCH_PIECE is parsed as a whole
number (malformed values refused); rejected 3 - the create_slots ABI (introduced on this branch today, every caller
in-repo and updated), keep == prompt length (keep_for caps it at n - 1) and a 1-16-row tail after a keep (CR1's rule
backs the keep off to 17 rows, e.g. keep 240 / n 250 -> 233).
**Item 4, final gates on the final build (after the Codex fixes), MEASURED:** the complete suite (tools/run_suite.py,
one process per file): 1,131 passed, 0 failed, 0 errors, 4 skipped, 81 files (results/q38_suite); before the fixes
also make test rc 0 (lint, kernel references, curated GPU set) and specplain PASS on both prompt sets (queue 37,
same engine code: the fixes touch the scheduler and a comment); lint 0; knob inventory check passes (84 knobs; the
23 unregistered ones found on the way are registered, commit 1928e9d). Memory: every measured configuration's peak
<= 3,396 MiB (single stream 3,384; 4 x 1024 LO 120 3,380; 8 x 512 LO 60 + 14 streamed 3,384; 6,144 / LO 0 3,342).
Remaining risks: the server does not check slots x max_len x KV against the VRAM cap (each run records its peak);
the PCIe-tier and LO settings are numerics configurations (exact against their own plain verification, different
references from LO 240): choosing one for a deployment is a user decision; CARTHAGE_BATCH_PIECE trades the decoding
users' worst stalls for joiners' latency (opt-in).

## VRAM admission control (2026-11-02, external review: the top engineering risk): BUILT

carthage-server measures the device memory in use right after its backend has loaded (every engine allocates its
buffers at load: KV for slots x max_len, the low-plane cache, the PCIe ring, workspaces) and refuses to serve (exit
2, a message naming the knobs) when that + a runtime reserve exceeds the cap: --vram-cap-mib N, else VRAM_KILL_MB,
else not enforced (stated on stderr). The cap is device-wide (the display included), as every benchmark measured it.
**Reserve, calibrated (research/x5/vram_admission_calib.py, a staggered burst making every batch size 1..slots occur,
nvidia-smi every 0.2 s):** growth after load (lazy CUDA graphs per batch size) 4 / 8 / 12 / 12 / 12 / 12 MiB for the
7B at 1 x 2048 LO 240 / 2 x 1024 LO 240 / 4 x 1024 LO 120 / 4 x 1024 LO 240 / 8 x 512 LO 120 / 8 x 512 LO 60 + 14
streamed; 2 / 4 MiB for the dense 1.5B / 3B at 8,192; default reserve 16 MiB (the measured maximum + one 4 MiB
granule). After load / peak: 3,380 / 3,384, 3,384 / 3,392, 3,368 / 3,380, **3,502 / 3,514 (now refused at 3,400)**,
3,384 / 3,396, 3,372 / 3,384; 4 x 4096 LO 0 fails at load on the physical card (rc 2). The harnesses (agent_run.py,
load_bench.py) default VRAM_KILL_MB to 3,400, so a benchmark can no longer report an over-cap configuration.
Gate (tests/test_serve_gpu.py::test_native_server_vram_admission): 4 x 1024 LO 240 refused at --vram-cap-mib 3400
with the message; 4 x 1024 LO 120 admitted and serving. Not modelled: memory other processes take after the check (the
cap is checked once, at start).

## GER: PCIe-streamed layers bit-identical to the default path (2026-11-02): BUILT (the streamed-layer default)

External review: BT-PCIe's exactness was "exact against its own reference", not default-reference equivalence (the
full W4 GEMV of a streamed layer rounds differently). GER (native/bpts.cu ger_kernel) computes a streamed layer's
low-plane product with the CPU residual's exact arithmetic on the GPU: per (row, column), per 64-k chunk in order, the
exact integer sum (the CPU's split-nibble tables compute exactly that integer), then fma((float)isum, s * xs, acc)
with __fmul_rn / __fmaf_rn (the CPU's _mm256_mul_ps / _mm256_fmadd_ps, IEEE rn on both, no flush to zero); the layer
then runs the same gemv3 on its high planes and the same bpts_combine as a CPU-residual layer. CARTHAGE_GER=0 keeps
the full W4 GEMV (faster, different rounding) as an explicit choice.
**Gates, MEASURED:** build/test_ger_ref (in make test) 0 / 80 differ (the 7B's 5 linear shapes x every row count
1..16, random planes, activations and scales over 6 decades, vs residual_tables + residual_gemv byte for byte);
tests/test_bpts_ger.py 3 / 3 at the default LO 240: 6 and 14 streamed layers -> tokens AND the fold of every prefill /
verification logits row (CARTHAGE_GATE_DIGEST) equal to no streaming; GER off -> the digest differs (the check sees
the old rounding); tests/test_bpts_batch_stream.py: batched (3 slots) + 14 streamed == a 1-slot engine WITHOUT
streaming at the same LO. Codex: no P0 / P1.
**Speed, MEASURED (carthage-bpts multi, K0, every user exact):** 14 streamed layers, 8 users: GER 68.8-69.1 tok/s vs
no streaming 67.9-68.7 (+1%) vs full W4 82.0 (+20%); 16 users: 67.5-68.2 vs 65.1 (+4%) vs 92.5-93.8 (+43%); 1 user
K3: 28.4 vs 32.5-32.8 (streaming costs a single user, as before). GER is compute-bound (Nsight Compute: SM 78-81%,
DRAM 7%, 0.74 ms on a gate matrix at 8 rows; ~400 integer ops per (column, chunk)); a first version (one thread per
column, serial over chunks) measured 0.32 ms per launch, staging x / LUT bytes in shared memory changed nothing (not
load-bound). The exact formulation spends as much GPU time as the PCIe offload saves CPU time. Decision: GER is the
default for streamed layers (--bpts-stream-layers then never changes outputs; little gain); the +20..44% needs the
explicit CARTHAGE_GER=0 (a different numerics reference). Further GER kernel work: ~25-40% fewer ops at most [C]
(expansion table / bit planes) - not enough to reach the W4 path; stopped.
Unlocked by GER (not built, needs a decision): a placement-invariant mode in which the VRAM-cached layers also use the
CPU residual's arithmetic (gemv3 + GER + combine instead of the full W4 GEMV): every LO / streaming / slot
configuration would then give the same tokens - but its reference is the all-CPU-residual numerics (LO 0), not the
certified LO 240 default, and cached layers would get slower: a user decision.

## Coexistence and multi-request scheduling, screened by calculation (2026-11-02): not built
- Ping-pong across requests (one group drafts on the GPU while another verifies on the CPU): the CPU residual is
  RAM-bound at small row counts and a verification pass reads the low planes once for all its rows, so two 2-row
  passes cost ~2 x 36 ms = ~72 ms vs ~45 + 20 (draft) = ~65 ms for today's combined 2-user round [C, from the
  measured M1 35 / M4 43 ms residual]: splitting the rows loses the amortisation. Closed.
- Concurrent prefill kernels during rounds (prefill on its own stream in the rounds' GPU idle time): the same
  contention class as depth-2 drafting (-1.6%) and L-SMP's capped draft grids (-11..-33%), with longer kernels (a
  prefill GEMM block runs ~ms, delaying each round's small critical kernels); needs separate activation buffers (VRAM).
  Closed by the prior measurements unless a mechanism with sub-handoff granularity appears; the scheduler-level
  interleave (P3b) is the measured version of this trade-off.
**Final gates after VRAM admission + GER (queues 40-41), MEASURED:** make test rc 0 (incl. build/test_ger_ref 0 / 80);
specplain PASS (both sets); the complete suite 1,135 passed, 0 failed, 0 errors, 4 skipped (81 files); lint 0; knob
check (85). On the way: the first suite run failed test_native_server_vram_admission - inside the suite the valid
4 x 1024 LO 120 configuration measured 3,424 MiB after load (3,368 alone): admission counts device-wide memory and
an earlier test in the same file still held some, so the test's fixed "fits at 3,400" assumption was wrong, not the
mechanism. The test now reads the server's own after-load line and checks the boundary (cap 5 MiB below
after-load + reserve refuses, 5 MiB above serves), plus 4 x 1024 LO 240 refused at 3,400.

## Resource-aware serving (2026-11-02, external review): default VRAM enforcement and a slot planner

**Default enforcement:** carthage-server now refuses to start without a cap: --vram-cap-mib N > VRAM_KILL_MB > the
smallest vram_cap_bytes of the tools/hardware_profiles/*.v2.json entries whose GPU UUID is this device's (this machine:
3,400 from gtx1650_i7-10750H.v2.json; the cap3600 profile also matches - the conservative one wins, the file is named
on stderr) > refuse ("pass --vram-cap-mib N, or 0 to serve without one"); --vram-cap-mib 0 is the explicit opt-out.
The Python resolver additionally matches software / calibration conditions; the server's rule needs no probe and fails
conservative. The machine's watchdog (~/.local/bin/vram-watchdog.sh) kills the largest NON-desktop GPU process above
3,600 MiB and never a carthage one - an overcommitting server would get another process killed, hence the default.
Tests: the 7B served tests run with VRAM_KILL_MB=3600 (the watchdog's ceiling: memory earlier tests of the same file
still hold is device-wide); the admission test covers the profile default (refusing 4 x 1024 LO 240), the boundary
(+-5 MiB around after-load + reserve) and the 0 opt-out; server tests 138 / 138.
**Planner (tools/vram_model_bpts.py --plan, advisory; the admission check stays the guarantee):** the allocation-by-
allocation 7B model now includes the PCIe ring and GER buffers and was checked against the measured after-load memory
(+4 MiB idle device): 1 x 2048 LO 240 / 2 x 1024 LO 240 / 4 x 1024 LO 120 / 4 x 1024 LO 240 / 8 x 512 LO 120 / 8 x 512
LO 60 + 14 streamed: -2.1 / -2.1 / -4.1 / -2.1 / -6.1 / -2.1 MiB (no correction constant). The planner gives the largest
slot count with prediction + idle + margin <= cap, margin = the 16 MiB runtime reserve + an 8 MiB model-error budget;
at 3,400 MiB: max_len 512 / 1024 / 2048 / 4096 -> LO 240: 2 / 1 / - / -; LO 120: 7 / 4 / 2 / 1; LO 0: 12 / 6 / 3 / 1.
tests/test_vram_plan.py (CPU only): the six measured configurations within 8 MiB, streaming adds 55-70 MiB, the plan
never admits a configuration the server's admission would refuse, monotone in context and LO.
**Scheduling policies on pinned multi-user traces (queue 42, research/x5/trace_replay.py, research/x5/traces/*.json:
chat 24 short requests at 1 req/s, agent_long 16 x 540-845-token prompts at 0.4 req/s, mixed 24 at 0.8 req/s, fixed
seed; numerics fixed: LO 120 for every policy; forward + reverse order, repeats within ~1%), MEASURED:**
EXACTNESS AT THE WORKLOAD LEVEL: every request's answer identical across all policies and both orders (chat 12 runs,
agent_long 10, mixed 10). Policy -> aggregate tok/s, TTFT p50 / p95, latency p50 / p95, gap p99, per-user decode p50:
- chat: P1 1 x 2048 24.9, 8.6 / 18.3 s, 11.1 / 19.0 s, 126 ms, 27.0 | P2 2 x 1024 31.6, 3.0 / 7.3, 6.6 / 10.0, 357 ms,
  20.2 | P3 4 x 1024 33.3, 0.35 / 2.7, 4.3 / 10.2, 340 ms, 14.6 | P4 + piece 256 33.2, same within noise | P5 K 1-1-1-0
  33.3, same | P6 7 x 512 33.4, 0.32 / 0.68, 4.3 / 10.4, 360 ms, 13.0.
- agent_long: P1 10.4, 13.9 / 24.8, 15.4 / 26.5, 129 ms | P2 11.5, 9.2 / 18.1, 12.4 / 22.4, 2.17 s | P3 12.4, 6.2 / 13.4,
  13.8 / 26.7, 2.58 s | P4 12.1, 7.5 / 16.6, 14.6 / 21.6, 0.87 s | P5 12.4, 6.3 / 13.5, 13.9 / 26.7, 2.59 s.
- mixed: P1 16.7, 28.4 / 48.0, 30.6 / 48.4 | P2 20.6, 20.5 / 33.4, 24.1 / 36.2 | P3 24.4, 14.2 / 22.6, 20.8 / 29.0, 2.15 s
  | P4 24.0, 14.9 / 23.5, 21.6 / 29.8, 0.87 s | P5 24.4, 14.6 / 22.7, 21.3 / 29.1.
Reading: multi-slot dominates the single stream for multi-user traffic on every trace (x1.2-1.46 throughput, TTFT p50
/2..25, latency p50 /1.5..2.6) at the cost of per-user decode and gap p99 (a joining long prefill stalls the round);
no multi-slot policy dominates: 7 x 512 is best for short-chat TTFT p95 (0.68 vs 2.7 s) but cannot take long prompts;
2 slots gives the best agent_long latency p50; piece 256 the best long-input gap p99 (0.87 vs 2.6 s) and agent_long
latency p95 at +0.7-0.8 s latency p50; the K policy variant (1-1-1-0) is indistinguishable. Deployment presets by SLO,
not one default.
**SJF admission (shortest queued greedy prompt first, 10 s aging; queue 43, A B B A): KILLED.** Answers identical in
every run. P3 (4 x 1024): mixed latency p50 FIFO 20.5 / 20.6 s vs SJF 21.8 / 22.0 (worse), p99 31.7 / 31.8 vs 31.8 /
32.0; agent_long TTFT p50 6.1 -> 5.0 s but latency p50 13.75 -> 14.3; chat TTFT p95 2.7 -> 2.1-2.2 s, latency p50 4.1-4.3
-> 4.3-4.4. Gate (latency p50 >= 10% better, p99 <= +10%): failed - with 4 slots the latency is the shared decode, not
the queue order; reordering shifts TTFT without shortening the work. Code and knobs reverted.
**Deployment presets (measured, at the 3,400 MiB cap; the numerics mode fixed by the LO setting):**
- single interactive user / lowest per-token latency: 1 slot (decode ~27 tok/s per user, gap p99 ~126 ms);
- short-chat multi-user, TTFT-first: 7 x 512 at LO 120 (TTFT p95 0.68 s, 33 tok/s aggregate; prompts <= ~380 tokens);
- general multi-user incl. long inputs, throughput / median latency: 4 x 1024 at LO 120 (P3);
- long inputs with smooth streams: 4 x 1024 + CARTHAGE_BATCH_PIECE=256 (gap p99 0.87 s vs 2.6 s, +0.7-0.8 s latency p50);
- long-input median latency: 2 x 1024 (agent_long latency p50 12.4 s vs 13.8).
tools/vram_model_bpts.py --plan gives the slot count for another context length / LO / cap.
**Final suite on the final build (after default enforcement + the planner, 2026-11-02): 1,143 passed, 0 failed, 0 errors, 4 skipped (results/q44_suite).**

## Plan-to-launch (2026-11-02, external review): the server consumes the plan and re-validates it live

**Launcher path:** tools/serve_plan.py writes a plan file (format carthage-serve-plan/1) from a measured preset
(single 1 x 2048 / chat 5 x 512 / general 4 x 1024 / long-smooth 4 x 1024 + piece 256 / long-median 2 x 1024, all LO 120,
no streamed layers: ONE numerics mode, answers independent of the preset) or from the budget (--max-len N --slots
auto: the planner's largest fitting slot count; LO and streamed layers are inputs, never changed to fit). Rule:
predicted process + idle + reserve 16 + margin 8 <= cap; a plan that does not fit is not written. The plan records the
model identity (file size + FNV-1a 64 of the header, the only part the VRAM model reads), GPU UUID, cap + source, the
configuration, the predicted engine allocation, margin and reserve. `carthage-server --plan FILE` applies it (a flag may
repeat a planned value, never contradict it; CARTHAGE_BATCH_PIECE likewise) and refuses, exit 2: malformed / out of
range / non-finite plan; another model header or size; a contradicting flag, env piece or reserve; another GPU; a
resolved cap (flag > VRAM_KILL_MB > profile > refuse) not exactly the plan's, or 0; BEFORE load device used + predicted +
reserve + margin > cap (no 30 s load to refuse); a failed engine load; AFTER load used + reserve > cap, the model file
changed during load, or the engine's measured allocation (after - before load) > predicted + margin (the VRAM model no
longer mirrors the build: fail closed). Cap resolution moved before the load (the no-cap refusal costs no load).
**One startup summary:** every GPU start prints exactly one `carthage-server: startup {json}` line: decision, stage
(plan / tokenizer / cap / pre-load / load / post-load), reason, plan + preset, GPU UUID, cap + source, slots, max_len, LO,
streamed layers, piece, device MiB before / after load, engine measured / predicted, margin, reserve (replaces the
"VRAM after load" line; research/x5/vram_admission_calib.py reads the summary).
**What the live check found - VRAM model v1 was right for the wrong reason (MEASURED):** the chat preset (7 x 512) was
refused after load: engine 3,326 MiB vs predicted 3,316 (+10 > the 8 margin). Allocation probe (research/x5/
alloc_probe.cu, results/alloc_probe_2026-11-02.txt): < 2 MiB allocations are FIRST-FIT into shared 2 MiB chunks at
512 B granularity in allocation order and never span chunks (56 x 448 KiB = 28 MiB, not v1's pooled 24.5), >= 2 MiB get
their own 2 MiB multiples. v2 = that rule in the engine's allocation order: replaying the modelled sequence on the GPU
(alloc_replay.cu) reproduces it to the MiB group by group (7 x 512 3,312 / 4 x 1024 3,296 / 8 x 512 LO 60 + 14 str.
3,306). The server's measured engine allocation is then 14.0 MiB above the replay in all four loads (slots 4 / 7 / 8,
512 / 1024, LO 60 / 120, 0 / 14 streamed, lazy and EAGER module loading - EAGER moves 10 MiB into the context, not the
engine): 2 MiB is the host buffer's cudaHostRegister (probed), 12 MiB not attributed to one call. v2 adds it as a measured
fixed term (ENGINE_INIT_MIB, with provenance; the post-load check refuses a drift). v1 matched its six rows because it
over-counted chunks about as much as it left out the 14 MiB. Now all seven rows within 0.1 MiB (the streamed row's old
3,372 re-measures 3,377.8). Consequences: at 3,400 MiB the 512-position frontier drops (LO 120: 7 -> 5 slots; LO 0:
12 -> 10; 1024+ unchanged): 5..8 slots at 512 cost the same KV (4 MiB chunks per layer) and 7 / 8 x 512 fit the cap only
inside the planning margin (after load + reserve = 3,399.8). runtime/native_bpts.check_vram (1 slot) is 2 MiB stricter
(v1 was 2.1 MiB low on 1 x 2048 LO 240).
**chat preset re-sized and measured (queue 45, chat trace, A B B A, LO 120):** 5 x 512 vs 7 x 512: aggregate 33.30 / 33.27
vs 33.28 / 33.25 tok/s, TTFT p95 0.66 / 0.71 vs 0.71 / 0.71 s, latency p50 4.45 / 4.34 vs 4.33 / 4.33 s, gap p99 362 / 360
vs 360 / 363 ms, peak 3,386 vs 3,396 MiB: indistinguishable (24 requests at 1 req/s rarely hold more than 5 at once).
Answers identical across the 4 runs and queue 42's 12 chat runs (P1-P6).
**Codex red-team:** r1 7 / 7 applied (P0 -o naming the model overwrote it; empty --plan disabled the checks; engine
load failure without a summary; VRAM_KILL_MB=inf; 0.5 MiB cap tolerance -> exact; CUDA_VISIBLE_DEVICES in the planner;
empty VRAM_KILL_MB resolved differently in Python / C++); r2 7 / 7 applied (atomic plan write - a link planted at -o is
replaced, never truncated; the reserve is part of the plan; --plan without --bpts and tokenizer / set_reuse / lookup
failures through the summary; VRAM_KILL_MB parsed strictly; a profile cap of 0 skipped, never "unenforced"; the model
header re-checked after load). Not closed: a model file swapped and swapped back during load (operator-controlled path).
Tests: tests/test_serve_plan.py (CPU 12), tests/test_vram_plan.py (CPU 37: 25 probe rows, 3 replays, 7 measured rows,
planner), tests/test_serve_gpu.py: stale / mismatched plans refused before load (20 cases), no-cap fail-closed via a copy
of the server with no profile (and a zero-cap profile), load / tokenizer failure summaries, a preset plan served with
measured within margin of predicted, a 50 MiB-low prediction refused after load, the admission test on the summary.
Forensics note: the 11 partial logs of queue 45's stopped suite (early CPU-only files, superseded by queue 46) were
deleted by mistake; queue 45's queue log and its trace / plan-test results are kept.
**Remaining risks:** the plan is checked at startup only (device memory taken by another process after start is the
16 MiB reserve's and the watchdog's business); ENGINE_INIT_MIB is measured for this model / GPU / driver - another one
fails closed at the post-load check until re-measured; presets are measured at 3,400 MiB on these traces, not SLO
guarantees (p99 gaps are trace- and load-dependent); the Python serving path still has only check_vram (1 slot).
**Suite (queue 46, final code; results/q46_suite): 1,185 passed, 3 failed, 0 errors, 4 skipped.** The 3 failures were
this cycle's own server-plan tests (tests/test_serve_gpu.py): inside the file, an earlier in-process test leaves the
pytest process holding a CUDA context (62 MiB in use on the device, reproduced), so serve_plan.py - planning for the live
device - correctly refused every preset (4 x 1024 needs 3,449.9 MiB) - the live check working, the tests assuming an
idle device. Fixed in the tests only (presets planned for an idle device where the checks under test precede the
live one; the served plan made for the live device with --slots auto + piece 256); tests/test_serve_gpu.py then 12 / 12
in the suite's one-process-per-file conditions, also on the final binary (rebuilt after a header-comment edit: -lineinfo
only). No code under test changed after the suite, so every other file's result stands: 1,188 passed, 0 failed, 4 skipped.

## Plan-to-launch operational validation (2026-11-02, external review): model-file pinning, VRAM taken after start

**Model-file swap (was open):** with --plan the server opens the --cbin file once (O_RDONLY | O_CLOEXEC), hashes its
header through /proc/self/fd/N and passes that same path to the engine (it opens and mmaps it once), so a rename / swap
of the path between the check and the load - and back - cannot change what is loaded; the post-load re-check reads the
same open file (it catches an in-place rewrite of the header only). Decision: an in-place write to the model file is
outside the threat model (whoever may write it may serve any model; the plan identity is a staleness check, not an
integrity seal - it covers the header the memory model reads, not the weights). Test (tests/test_serve_gpu.py): the path
is a symlink swapped to the 1.5B dense .cbin inside a test-only window (CARTHAGE_TEST_LOAD_DELAY_MS, registered, class
test; it prints one stderr line when the window opens); the server serves the planned 7B. NEGATIVE CONTROL (a build
loading by path): the same scenario refused at stage load ("engine: not a BPTS .cbin") - the test discriminates.
**VRAM taken by another process after start (MEASURED, research/x5/vram_pressure.py + vram_hog.cu, 3 runs):** server =
the general plan (4 x 1024 LO 120, --reuse 64); the hog takes all free device memory (288-300 MiB; 3.7 MiB left that a
2 MiB cudaMalloc cannot take). 10 requests per phase (single, 4 concurrent, a long prompt, a reuse follow-up, 3
concurrent), against a fresh unpressured server's answers. Cold (taken before the first request: no CUDA graph built):
5 / 1 / 1 of 10 failed with HTTP 500 (cudaGraphInstantiate(&bgraph_[M]): out of memory - the lazily built graphs), the
other answers exact; warm (after one pass): 10 / 10 exact under pressure; after release, and again: 10 / 10 exact in every
run; the server never died; over the 3 runs, of 180 requests under or after pressure 173 answered exactly and 7
failed explicitly, 0 mismatches. The failure mode is
controlled: the engine invalidates the slot's reuse state on an exception and a failed graph is rebuilt on a later
pass. Reporting fix: the client keeps the generic 500 (parity with serving/app.py; /metrics counts it per status), and
the server now logs "carthage-server: request failed in the engine: <reason>" on stderr (before: the reason was
dropped). Regression test: under the pressure each response is the reference answer or exactly the generic 500, one
logged reason per 500, the server stays up, answers exact after release (how many fail varies, so the test asserts the
invariants, not a count - it may see none in a run). Codex r1 on this step: 4 / 5 applied (fresh-server reference in
the test; the script exits non-zero on any violation; the hog checks every CUDA call and fails unless the memory is
taken; the 500 body asserted generic); declined: forcing >= 1 failure (needs an engine fault-injection hook; the logged
reason is shown by the three runs).
**Still not covered:** memory taken DURING a request (the same code path - an exception in a pass - but a different
point); a hog large enough for the watchdog (>3,600 MiB) would be killed by it, not the server.
**Full suite, ONE run on the exact committed tree (queue 47, git dce8462, 0 tracked changes at start; results/q47_suite):
1,190 passed, 0 failed, 0 errors, 4 skipped.**

## VRAM taken DURING a request (2026-11-02, external review) - and the draft-graph fallback it led to

**Experiment (research/x5/vram_pressure_active.py, MEASURED; general plan 4 x 1024 LO 120, --reuse 64, cold server):**
streamed greedy A runs; build/vram_hog takes all free device memory while A is in flight - at A's first token
("decode") or 0.3 s after A was sent while its 2,400-char prompt prefills ("prefill": memory held at ~0.49 s, A's first
token at ~2.1 s - checked per run); then B and C join A's decode rounds (batch sizes 2, 3) and a long prompt L joins, all
under pressure; after the streams end the memory is released and the set runs again. Reference: a fresh unpressured
server. 3 runs per variant, fresh server each.
**Before the fix (results/vram_pressure_active_r1.*):** every invariant held - no violation, server alive, recovery
4 / 4 exact in all 6 runs, every failure explicit (the generic "generation failed" event after a prefix of the reference
text, one logged reason each) - but 4 of 6 runs lost requests: decode 0 / 4 / 0 and prefill 4 / 1 / 4 of 4 failed, all
"cudaGraphInstantiate(&bgraph_[M]): out of memory". The blast radius was the whole shared round: one batch size's graph
failing ended every request in it, including A, healthy 12 tokens into its answer.
**Fix (native/engine_bpts.cu):** a draft chain's graph (per slot draft_graph_, batched bgraph_[M]) that cannot be
instantiated for lack of device memory stays null (retried on the next chain) and the chain launches the captured
sequence itself - forward_draft() / forward_draft_rows(M), the same kernels with the same arguments; one stderr line per
process says so; any other instantiate error still throws; CARTHAGE_DRAFT_GRAPH=0 (research knob, A/B) skips graphs.
Gate fixed before the code: (1) bits identical with and without graphs; (2) 0 violations and fewer failures under the
same pressure; (3) the default path unchanged when instantiation succeeds.
(1) tests/test_bpts_draft_graph.py: the logits digest of every prefill / verification row (the verified rows include
the drafted tokens) and the tokens of a 1-slot session, the greedy tokens of a 3-slot batched engine and a sampled
request's tokens (speculative sampling depends on the drafts) - identical. The knob does switch the path (nsys, one
24-token session): graphs on 14 cudaGraphLaunch + 1 instantiate + 9,732 kernel launches; off 0 graph calls + 16,726
kernel launches. PASS. (2) In flight, 6 runs: 24 / 24 requests under pressure exact, 0 failures, recovery exact, the
fallback line in all 6 pressured servers; between requests (vram_pressure.py, cold): 10 / 10 exact under pressure (was
5 / 1 / 1 failures). PASS. (3) by construction: the graph path differs only by one null check per draft step; the
1-slot session took 41.0 / 41.2 s with graphs and 41.2 / 41.6 s without (the draft chain runs on its own stream, so
launch overhead is mostly hidden) - the default keeps graphs.
**Remaining:** the fallback covers the draft graphs, the only device allocations after load measured so far; any other
allocation failing under pressure (none observed) still fails its round explicitly. Codex: engine 0 findings; harness
2 / 2 applied (the run must have held the memory; the test asserts B joined A's decode under the pressure).
Watchdog overrun (> 3,600 MiB): an external process-termination boundary, documented, not a server-handled failure.
**CORRECTION (2026-11-02 evening): the pressure runs above did not verify that the pressure lasted.** Filling the
device crosses this machine's VRAM watchdog line (~/.local/bin/vram-watchdog.sh, every 5 s: above 3,600 MiB it kills
the largest non-protected GPU process, then cools down 30 s). Found when the default-suite run of the pressure tests
(queue 48, a071789) failed: the watchdog SIGTERMed the pytest process itself (56 MiB of CUDA context from that file's
in-process tests) - it measures the total, then picks its target from a second listing; the hog had exited in between
(a race in the watchdog: reported, not changed - outside the repo) - and the orphaned 7B server then failed three later
files with out-of-memory (results/q48_suite: 1,171 passed, 3 failed, 4 errors; those files fail only on a held GPU).
Consequences, all applied: (1) both scripts now record the hog's lifetime and count a run only if the hog outlived the
pressure phase (between requests) or was alive at B, C and L's second token (in flight) - else the run is retried on a
fresh server; (2) the pressure tests moved to tests/test_serve_vram_pressure.py, OPT-IN (CARTHAGE_TEST_VRAM_PRESSURE=1),
in their own process (no CUDA context: never the watchdog's bystander), with the same liveness rule and retries; (3)
every server / hog the GPU server tests spawn dies with its pytest process (setpriv --pdeathsig TERM; checked: SIGKILL
of the parent took the server down) - no orphan holds the GPU for later files; the in-flight test's hog is spawned from
the main thread (pdeathsig follows the spawning THREAD: a hog spawned from a short-lived thread died at once - which a
first opt-in pass did not notice; the liveness rule did) and triggered over stdin (vram_hog LEAVE wait).
**Re-measured with verified pressure (results/vram_pressure_active.*, vram_pressure.*; the _r1 / _r2 / _r4 files are the
earlier runs):** every first attempt was invalidated (the watchdog killed the hog) and every second one, inside the
watchdog's 30 s cool-down, kept the hog alive through the whole phase: in flight 6 / 6 runs, 24 / 24 requests exact under
pressure for their WHOLE lifetime, 0 failures, recovery exact; between requests cold 10 / 10 and warm 10 / 10 exact under
pressure held throughout. The pre-fallback failures (_r1: whole rounds lost, the graph instantiation out of memory) are
direct evidence of pressure in those runs; the earlier "0 failures in 6 runs" (_r2) had unverified coverage and is
superseded. Deployment note: on this machine the watchdog itself ends a foreign device-filling process within ~5 s;
the fallback covers the window before it does.
**Full suite, ONE run on the exact committed tree (queue 49, git 033134f, 0 tracked changes at start; results/q49_suite):
1,191 passed, 0 failed, 0 errors, 6 skipped (the 4 of before + the 2 opt-in pressure tests); no watchdog kill and no
GPU contamination during the run. The opt-in pressure tests passed separately on the same tree (2 / 2, liveness rule
in force).**

## Everything left (2026-11-02, external review: "fix everything left")

**1. The VRAM watchdog race - FIXED on the host (outside the repo).** ~/.local/bin/vram-watchdog.sh read the total, then
chose its kill target from a second process listing; a culprit that exited in between left a bystander as the
"largest" (it SIGTERMed a 56 MiB pytest, queue 48). Fix: right before the kill it re-checks the total (still over the
line), the target (still on the GPU) and its command line (unchanged) - else it logs "cleared before the kill" and kills
nothing. Original kept as ~/.local/bin/vram-watchdog.sh.bak-2026-11-02; service restarted 21:04:10. Test
(research/x5/watchdog_race/: a fake nvidia-smi replaying totals and process tables call by call, real `sleep`
processes as culprit and bystander): A culprit persists - both versions kill it (protection intact); B culprit exits
between the samples (the observed bug) - ORIGINAL kills the bystander, FIXED kills nobody; C target leaves the GPU
before the kill and D total falls below the line before the kill - FIXED kills nobody. Live: during the opt-in
pressure tests the fixed watchdog killed the hog after re-checking (21:54:34, "rechecked 3720MiB").
**2. Post-load device allocations - measured, bounded (research/x5/post_load_growth.py, MEASURED).** A varied workload
after load (single, every batch size slots -> 1, a long prompt, a reuse follow-up, a sampled request), twice: with the
draft graphs off the device grows 0.2 MiB (4 x 1024, 2 x 1024, 1 x 2048, 8 x 512): the draft graphs are the ONLY
allocations after load (module code / local memory / anything else: none visible at 0.1 s, 1 MiB). With graphs on
(lazy): +16.2 / 12.2 / 4.2 MiB (4 x 1024 / 2 x 1024 / 1 x 2048) and nothing on the second pass. Built at load
(CARTHAGE_PREBUILD_GRAPHS=1): +32 / 16 / 4 MiB = 4 MiB per graph exactly, 2 per slot (each slot's solo chain + each
batch size) - the worst case is twice the 16 MiB reserve at 4 slots (8 x 512 lazily reached exactly 3,400.0): the
admission reserve did NOT bound the serving footprint of a multi-slot server. FIX (native/engine_bpts.cu, C ABI
cbpts_set_graph_limit, the server passes its cap): a draft graph is optional memory - built only if the device has
room for it (used + 4 MiB <= cap, checked BEFORE building: a destroyed graph's memory stays with the process - measured:
dropping one past a 3,390 cap left the device at 3,392), re-checked after (dropped if over), a failed memory reading
counts as no room; otherwise the chain launches the same kernels itself (bit-identical: tests/test_bpts_draft_graph.py),
with a 256-chain cool-down before another attempt; one stderr line. Checked: 8 x 512 with 6.2 MiB of room (cap 3,390,
reserve 0) peaks at 3,388 (was 3,392 before the pre-check), the line is printed, answers identical to the unlimited
server's; at the default 3,400 cap the graphs that fit are kept (peak 3,400). Test (default suite):
test_native_server_draft_graphs_stay_within_the_cap (cap = after-load + 6, reserve 0: peak <= cap, a refusal said,
greedy single / batched and sampled answers = the unlimited server's). Prebuild stays a research knob (default off:
it would count the worst case, 32 MiB at 4 slots, against the cap and push the presets out); built at load it equals
lazy building (tests/test_bpts_draft_graph.py) and turns lazy building off (Codex).
**3. The Python serving path - admission added (tools/serve.py).** As carthage-server: --vram-cap-mib > VRAM_KILL_MB >
this GPU's hardware profile > refuse (0 = not enforced), resolved before the load; device memory in use after load
(nvidia-smi) + --vram-reserve-mib (16) <= cap, else exit 2; one "serve: startup {json}" line on every path (an unreadable
device or an invalid cap included). Test: test_python_server_vram_admission (profile default serves; a cap below
after-load + reserve refuses post-load; VRAM_KILL_MB=3400junk refuses at the cap stage; 0 serves unenforced; -1 refuses).
**4. Research scripts' servers die with them** (setpriv --pdeathsig): a crashed vram_pressure / post_load_growth run had
left an orphaned 7B on the GPU.
Codex on 2 and 3: 4 / 4 applied (failed memory reading = no room; prebuild disables lazy building; serve.py's
unreadable device and invalid cap refuse with the summary and exit 2).
**Not changed (decided 2026-11-03, kept; see "Decisions" below):** the 16 MiB reserve and the 8 MiB planning margin (with the graphs bounded by
the cap and nothing else allocated after load, the reserve now only protects headroom; lowering it would admit more);
prebuilding graphs by default (exact accounting at the cost of the worst case).
**Full suite, ONE run on the exact committed tree (queue 50, git 8764a2a, 0 tracked changes at start; results/q50_suite):
1,194 passed, 0 failed, 0 errors, 6 skipped (the 2 opt-in pressure tests among them; they passed separately on this
build, 2 / 2); no watchdog kill and no GPU contamination during the run.**

## Decisions (user, 2026-11-03): reserve and graph prebuilding unchanged
**Keep the 16 MiB reserve** (and the 8 MiB planning margin). The graph cap now bounds Carthage's own post-load growth;
the reserve stays as protection against external VRAM use and small runtime variations. Lowering it would trade a modest
capacity gain for less resilience, and the planner already exposes the configurations that fit with it.
**Keep graph prebuilding opt-in** (CARTHAGE_PREBUILD_GRAPHS=1). By default, startup prebuilding would count up to 32 MiB
at 4 slots and could exclude otherwise useful presets. Lazy building with the cap check and the exact direct-launch
fallback keeps correctness and uses the available headroom. Prebuilding is for a deployment that puts predictable
first-request latency first and whose plan has the room.
Direct launches stay the exact fallback. No code or default changes; the validated state is a0d3abd (suite on 8764a2a).
**Measured basis (research/x5/results/post_load_growth*.jsonl):** under the workload, lazy graphs add 16.2 MiB at
4 x 1024 and 8 x 512, 12.2 at 2 x 1024, 4.2 at 1 x 2048, so the 16 MiB reserve is in practice the lazy graphs' room.
Planned slot sizes differ by about 60 MiB per 1024-token slot (2 x 1024: 3,243.9 predicted, 4 x 1024: 3,363.9), so
lowering the reserve by 8-16 MiB admits no extra slot but would leave graphs without room (exact direct launches).
Prebuilding at 4 x 1024 takes 32 MiB after load (3,399.8 vs 3,367.8): twice what the workload uses, and above what a
--plan start allows (predicted 3,363.9 + idle 4 + reserve 16 = 3,383.9), so that start refuses, failing closed.

## Cap policy (2026-11-03, user: the cap is how much VRAM Carthage leaves to other GPU processes): 3,400 stays the default; 3,500 / 3,600 are opt-ins
The question changed after reading the watchdog: `~/.local/bin/vram-watchdog.sh` (every 5 s; device total > 3,600 MiB ->
SIGTERM the largest GPU process whose name or command line does not match its desktop / `carthage` pattern) never
targets carthage-server. What a high cap risks is the OTHER processes. So the cap is a policy, the room Carthage
leaves to other GPU work, checked against two limits:
- the watchdog line, 3,600 MiB: above it another process is killed;
- the physical limit, about 3,723 MiB usable (docs/HWTUNE.md:201-202): above it CUDA allocations fail.

**Semantics, from the source:**
- **What the cap measures:** device-wide memory in use, other processes included. The server reads cudaMemGetInfo
  (total - free); tools/serve_plan.py and tools/serve.py read nvidia-smi memory.used.
- **Where it comes from:** --vram-cap-mib > VRAM_KILL_MB > the smallest cap among this GPU's hardware profiles (3,400;
  the cap3600 profile also matches, and the smaller wins) > refuse. The planner follows the same order, and the
  server refuses a plan made for a different cap value.
- **Before load:** before + predicted engine + reserve 16 + margin 8 <= cap.
- **After load:** after + reserve <= cap, and after - before <= predicted + margin.
- **While serving:** the only allocations are the draft graphs (4 MiB each). Each is built only while device use + 4
  <= cap; otherwise the same kernels run as direct launches.
- **So** Carthage's own device total stays at or below the cap. Memory other processes take after the start is the
  pressure case.
- **One variable, two meanings:** VRAM_KILL_MB is both the watchdog's line and Carthage's cap source. Exporting it for
  one moves the other. It is unset in this shell, and the watchdog's unit does not set it.

**Environment of the measurements below** (results/q51_env.txt):
- GTX 1650 4,096 MiB, driver 610.57.04, CUDA 13.2.
- Idle: 4 MiB in use, P8, 300 / 405 MHz (max 1,785 / 6,001).
- Watchdog at 3,600 MiB every 5 s, active.
- The model is the sha c1a1fc29 7B.

**Measured envelope, queue 51** (cap_var.jsonl: research/x5/post_load_growth.py; 5 lazy runs per shape at LO 120, two
workload passes each):

| shape | after load (MiB) | peak (MiB) | growth (MiB) |
|---|---:|---:|---:|
| 4 x 1024 | 3,367.8 | 3,384.0 | +16.2 |
| 1 x 2048 | 3,245.8 | 3,250.0 | +4.2 |
| 5 x 512 | 3,373.8 | 3,390.0 | +16.2 |

- Minimum = median = maximum for every figure in every shape, so the variability is 0.0 MiB at nvidia-smi's 0.1 MiB
  resolution.
- Second pass: +0.0. The answers are identical across all 15 runs.
- Engine measured = predicted (3,310 / 3,188 / 3,316).
- Where the memory goes:
  - Carthage-owned: the engine allocation (after - before load) plus its CUDA context, 53.9 MiB.
  - Runtime overhead: the context plus ENGINE_INIT 14 MiB, both inside the prediction.
  - The transient peak above after-load is the lazy draft graphs alone.
- A transient shorter than the 0.1 s sampling interval could be missed.

**The capacity a higher cap buys** at a fixed numerics mode:
- **More LO 120 slots [calc], of little value.**

  | cap | 512 | 1024 | 2048 |
  |---|---|---|---|
  | 3,400 | 5 slots | 4 slots | 2 slots |
  | 3,500 | 8 slots | 4 slots | 3 slots |
  | 3,600 | 12 slots | 6 slots | 3 slots |

  The 7B's aggregate throughput is bounded by its CPU residual: 64.8 tok/s at 4 users, 67.7 at 8, 61.8 at 16 (closed
  batches, "7B batching step 0"). 3 x 2048 is not measured.
- **The 7B's context at LO 0, 1 slot, the real gain.** The planner admits 6,144 / 8,192 / 10,240 positions at 3,400 /
  3,500 / 3,600 [calc]. Measured (cap_ctx.jsonl: research/x5/long_ctx_cap.py, copy drafts off, 128 greedy tokens):

  | positions | prompt | prefill | decode | after load |
  |---:|---:|---:|---:|---:|
  | 6,144 | 5,900 | 29.5 s | 23.4 tok/s | 3,337.8 MiB |
  | 8,192 | 7,900 | 46.1 s | 20.3 tok/s | 3,449.8 MiB |
  | 10,240 | 9,900 | 65.8 s | 20.8 tok/s | 3,567.8 MiB |

  - Exact: K3 = K0 in every case.
  - The same prompt gives the same tokens at different max_len: 5,900 tokens at 6,144 and 8,192; 7,900 at 8,192 and
    10,240.
  - The after-load column is from the server's startup summary (rope_rows_mem.jsonl).
  - llama.cpp was not measured at these contexts. At 5,900 tokens it decoded 6.18 tok/s ("Long context on the 7B").

**ONE pressure test at the 3,600 cap** (cap_pressure.jsonl: research/x5/near_cap_pressure.py):
- **Setup:** 10,240 positions at LO 0 with --plan. After load 3,567.8 + reserve 16 = 3,583.8 <= 3,600, and engine
  measured = predicted, 3,510.
- **Pressure:** build/vram_hog took the rest of the device (total 3,720 MiB). The watchdog SIGTERMed the hog's PID
  after 12.4 s, rechecking 3,720 first. It never killed the server.
- **Requests:**
  - While the hog lived: 2 requests started (the second ended after the kill), all exact. The cold first request
    found no room for its draft graph and drafted without it.
  - 0 engine failures.
  - After the kill: 4 / 4 exact, and the server stayed up.
- **The first run:** same outcome (3 requests under pressure, all exact). Its record says invalid because the script
  sliced the watchdog's UTF-8 log at a byte offset as text. The log's kill line names the hog's PID. Fixed and rerun.

**Three defects found on the way, fixed:**
1. **The RoPE sidecar was outside the VRAM model.**
   - **Problem:** beyond the stored 4,096-row table, the engine uploaded every row of the CARTHAGE_ROPE_TABLE file
     (cos + sin, 2 x rows x 256 B). The model did not count it, so a 10,240-row file cost 8 MiB unseen: the 10,240
     plan's engine allocation was 3,510 against a prediction of 3,502, exactly the 8 MiB margin.
   - **Fix:** the engine uploads only max_len rows, and tools/vram_model_bpts.py counts them (group "rope", in the
     engine's order).
   - **Measured:** the same after-load with an 8,192-row and a 10,240-row file. At 6,144 / 8,192 / 10,240 the model
     is within 0.1 MiB, and those rows were added to tests/test_vram_plan.py. At 4,608 the model is 2.0 MiB
     conservative (engine 3,278 vs 3,280 predicted).
   - **Tests:**
     - test_native_server_long_context_plan_holds_with_any_sidecar: a 16,384-row sidecar at 4,608 positions; the
       model is never short.
     - test_bpts_long's test_generation_to_the_last_position_is_exact. It answered Codex's P1: no test reached the
       last position of a sidecar context.
2. **Generation into the end of the context with speculation.**
   - **Problem:** the K>0 loop emitted one token more than K0 and then threw "bad verify". Its next verification ran
     at len_ == max_len (results/ctx_end_repro.txt; the same at max_len 2,048 and 4,096, so it predates the sidecar).
   - **Reach:** only engine-API callers with max_new > the room (Python native_bpts, carthage-bpts). Both servers cap
     max_new at the room.
   - **Fix:** the loop stops by the K0 loop's own rule (len_ + 1 >= max_len). K3 = K0 in token count at 2 / 3 / 10 /
     48 positions before the end.
   - **Codex:** no finding on the loop.
3. **Graph prebuilding was outside the plan** (the gap the decision above left open).
   - **Fix:** `serve_plan.py --prebuild-graphs` counts the graphs built at load: 1 per slot, plus 1 per batch size
     when there is more than one slot, 4 MiB each (1 / 4 / 8 graphs = 4 / 16 / 32 MiB, measured). It records
     prebuild_graphs in the plan, and "auto" counts them.
   - **The server, before load:** it sets CARTHAGE_PREBUILD_GRAPHS from the plan and refuses a contradicting value. A
     prebuilt start under a plan without the graphs used to be refused only after a load, as stale.
   - **Measured:** a 2 x 1024 prebuild plan serves, with the measured allocation within the margin of the prediction.
   - **Codex:** LGTM.

**Decision (policy; the calculation).** With Carthage at or below its cap (measured: 0.0 MiB variance, graphs
cap-checked), the room left to other GPU processes is:

| cap | room before the watchdog kills one | room before CUDA allocations fail |
|---|---:|---:|
| 3,400 | 200 MiB | 323 MiB |
| 3,500 | 100 MiB | 223 MiB |
| 3,600 | 0 MiB | 123 MiB |

- **What 200 MiB holds:** one CUDA context takes 53.9-62 MiB (measured). So 3,400 leaves room for, say, the test
  suite's pytest process (about 60 MiB) next to a full server. 3,500 holds one small CUDA program.
- **At 3,600** a server at its full allowance (the 10,240 configuration peaks at 3,572) leaves 28 MiB. Any program
  that creates a CUDA context crosses the line and is killed: the hog lived 12.4-12.9 s.

The resulting policy:
- **3,400: the default, unchanged** (tools/hardware_profiles gtx1650_i7-10750H.v2.json). It is the setting that leaves
  other GPU work 200 MiB. It is not a safety margin for Carthage, which has no measured variance to absorb.
- **3,500 and 3,600: opt-in per deployment,** with --vram-cap-mib (the planner's --cap-mib must equal it). They are
  for long-context single-user serving: 8,192 / 10,240 positions at LO 0, measured exact. They accept that other GPU
  programs get at most 100 / 0 MiB before the watchdog acts.
- **Rejected:**
  - Any cap above 3,600: Carthage alone would hold the device over the line, so the watchdog would kill every other
    GPU process, and it is within about 120 MiB of the physical limit.
  - A cap derived at runtime from the free memory at start: it would hand Carthage memory that other processes, or
    the desktop if it moves to this GPU (4 MiB idle now), need later.
- **The cap depends on the watchdog's line.** If the line moves, the room to leave moves with it. No code reads the
  watchdog; the profile value is the record.

**Not tested, and scoped:**
- **Hardware and model:** only this GPU, driver and 7B. ENGINE_INIT 14 MiB and the 4 MiB graph size are measured here
  only; a drift on another setup fails closed at the post-load check.
- **Conditions:** clocks and thermal state were not varied, and sub-0.1 s transients could be missed.
- **Never run:**
  - multi-slot generation into the context end through the engine API (the servers clamp);
  - the utility of 3 x 2048;
  - more than one pressure test at the top cap;
  - a desktop on the dGPU.
**Full suite, ONE run on the exact committed tree** (queue 53, git a1ad49a, 0 tracked changes at the start,
results/q53_suite): **1,200 passed, 0 failed, 0 errors, 6 skipped.** Then the 2 opt-in VRAM-pressure tests on the
same build: 2 / 2 passed (the watchdog killed their hog, never a server). No watchdog kill during the suite.
**Accepted (user, 2026-11-03):** the cap policy as decided above (3,400 default; 3,500 / 3,600 explicit opt-ins for
long-context single-user serving, a capacity trade-off: prefill grows with the prompt, 29.5 -> 65.8 s). a1ad49a +
93fe75c are a research-branch checkpoint; master untouched (4a6d3b8). The evidence applies to this GPU / driver /
model / watchdog configuration only (limits listed above).

## Merge preparation (2026-11-03, user: "do it all autonomously ... the best inference engine")
The merge conditions at "Queue, all tracks" were a Codex review of the 7B port, the H03 finding and a ROADMAP update.
The 0.6B PF-T64 check was added to them.

**1. PF-T64 on Qwen3-0.6B** (the 1.5B / 3B were done):
- **Run:** research/x5/pf_t64_06b.py, the gptq-had and c4a5 artifacts, 9 lengths, CARTHAGE_QGEMM_T64=1 vs =0.
- **Result:** prefill logits and 24 greedy tokens identical, 36 / 36 (results/pf_t64_06b.txt).

**2. The H03 Codex finding**, the validator's identity read in the parent:
- **Problem:** an equal hash before and after the suites did not exclude a swap and a restore during the run.
- **Fix:** tools/ec1v1_validate.py also compares (device, inode, ctime) of the library and the server. A write or a
  rename updates the ctime, which no process can set back.
- **Limit:** a swap AND a restore within one coarse clock tick of the first stamp would pass.
- **Test:** tests/test_ec1v1_validate.py, 5 cases.

**3. The Codex review of the merging product code.** A scratch commit holds native/ and runtime/ on master, 18 files,
+5,195 lines (the port and everything after it). Raw review: results/codex_x5_native_review.txt. Five findings:
1. **P0, undefined verify-attention symbols: rejected.** They are defined in kernels/carthage_attention.cu:1153,
   outside the scoped commit. The libraries link, and the suite passes.
2. **P0, `cbpts_destroy` during an in-flight `cbpts_batch_stream`: fixed.** The handle was freed while the request's
   caller still had to lock it (use after free). The destructor now waits for inflight == 0, and a leaving request
   notifies it.
3. **P0, a .cbin missing a required tensor, or undersized: fixed.** It would have been dereferenced on the first
   prefill. The loader now checks:
   - the config dimensions;
   - every tensor the engine reads, present with exactly its shape's bytes (embed, final_norm, lm_head, rope, norms;
     hi / lo / scales / offsets / bias per linear);
   - each linear's n x k against its role.
4. **P1, the batching ABI accepted an infinite temperature and top_p > 1: fixed.** Both stream entry points now require
   a finite temperature and 0 < top_p <= 1 when sampling. The server already enforced this.
5. **P1, negative max_new on the single-slot ABI: fixed** (refused). n == 0 stays valid: an empty range, no prompt.

Tests: tests/test_bpts_abi_guards.py, 11 passed:
- a tiny all-zero BPTS file loads, and 8 mutations of it are refused with their reasons;
- the argument checks;
- destroying a 2-slot 7B handle while a request is in flight returns "engine closed".

**4. Documentation:**
- docs/ROADMAP.md: the status table (P3 for the 7B, L1, L4 in part) and the merge changelog row.
- README: a serving quick start and the VRAM cap rule.

**Merge content: as is.** Master already tracks 722 run files under reports/baselines/runs and other research/*
directories, and research/x5 is already on origin. The history and the evidence stay append-only.
**5. The fair 7B comparison (queue 56, 2026-11-03, measured):** llama.cpp with its own draft model.
- **The opponent:** the pinned build, fa on, 6 threads. The draft is Qwen2.5-0.5B-Instruct Q8_0, fully on the GPU, with
  `--spec-type draft-simple`. Queues 54 / 55 were invalid: 54 used flags this build lacks, and 55 loaded the draft but
  left the build's default type, none.
- **Screen 3** (`-ngl 16` is the most layers under the 3,400 cap with the draft; one run x 3 passages each,
  results/q56_screen.jsonl). Decode medians in tok/s:

  | config | median [min, max] | its greedy tokens == its no-draft reference |
  |---|---|---|
  | n16, draft-max 3 | 12.96 [10.79, 13.24] | yes |
  | n16, draft-max 4 | 12.99 [9.86, 13.14] | no |
  | n16, draft-max 6 | 11.61 | no |
  | n16, draft-max 8 | 6.81 | no |
  | n16, draft-max 12 | 8.34 | no |
  | n14, draft-max 4 | 9.10 | no |

  The picker took the fastest valid row, draft-max 4 (draft acceptance 40%, 78 / 196). From draft-max 4 up, llama.cpp's
  speculative output differs from its own greedy output. Carthage's speculation is gated equal to K0.
- **A B B A, 3 runs x 3 passages per arm** (tags l1fair_a / l1fair_b, peak 3,328 vs 3,316 MiB, both under the cap):

  | engine | decode median a / b, pooled | TTFT median |
  |---|---|---|
  | Carthage BPTS (K3, copy drafts) | 34.58 / 34.55, **34.57** | 1.40 s |
  | llama.cpp + 0.5B draft | 12.78 / 12.93, **12.86** | 5.71 s |

  **x2.69 decode** [measured] and x4.1 lower TTFT, against llama.cpp's best speculative configuration under the same
  cap. This replaces the x2.85 against llama.cpp without a draft model. The comparison holds for any draft-max: the
  token-exact draft-max 3 row is at the same speed.

**6. Merge validation on 53d008a (queue 56, measured).** The only tracked change during the runs was the queue's own
log, results/gpu_queue.log, plus reports/release/gated.json from the gate.
- **Full suite** (results/q56_suite): **1,216 passed, 0 failed, 0 errors, 6 skipped.**
- **Release gate r1 with Compute Sanitizer:** PASS, no differing outputs (reports/release/check-r1-53d008ac093c.json).
- **EC1 v1 validator:** VALIDATED, 62bff25999f37f55 / sm_75, 20 passed.
- **The 2 opt-in VRAM-pressure tests:** 2 passed.
- results/codex_l1_port.txt is empty: an aborted review (its stdin was ignored), replaced by item 3's review. It is kept
  as a record.

**Decision: merge.** Every merge condition is met (the Codex review, H03, the 0.6B PF-T64, the ROADMAP update, the fair
7B row, the suite and the gates). After the merge, only documentation changes. The two GPU tests that use
docs/ROADMAP.md as prompt text (tests/test_bpts_long.py, tests/test_ec1v1_reuse.py) are rerun on the final tree.

## Next, after the merge (user questions, 2026-11-03): agents first - full context, many agents, several models, more 7B-class families
The user's questions:
- "can carthage run the model with full context, specially when agents manage it, and expect different context sizes
  between runs";
- "do we have to set up every LLM";
- "is switching LLMs a bottleneck when multi-agents run";
- "the 7B is not family-specific?".

Each answer below is from the code and the records, with its gap and its gate. Ordered by value for agent workloads.

**What already works.**
- **Context size can vary between turns.** Every request up to the server's max_len runs exactly, with the KV
  preallocated and checked against the cap at start.
- **Beyond max_len:** an explicit 400 context_length_exceeded, never a truncation.
- **Growing agent conversations** reuse their prefix: --reuse 64 --warm, next-turn TTFT 7.3x / 19.5x lower than
  llama.cpp's warm turn.

**N1. Full native context on the dense engine** (the top item).
- **The gap:** every dense artifact stores an 8,192-row RoPE table, and native/engine_load.cu:292 refuses a longer
  max_len. Qwen2.5-1.5B / 3B are native to 32,768, Qwen3-0.6B to 40,960.
- **The plan:** the 7B's verified sidecar (tools/rope_extend.py, CARTHAGE_ROPE_TABLE, max_len rows uploaded) in the
  dense loader.
  - Only for plain RoPE, within the native length. LongRoPE and YaRN switch formula past their original length, so a
    check of the stored rows cannot vouch for the extension. Local tables (Gemma 3) are refused.
  - Never offload the KV over PCIe: decode reads the whole cache per token.
- **The fit [calc, fp16 KV]:** the 3B at 32k is ~1.15 GB KV + ~1.9 GB weights, the 1.5B ~0.9 + ~1.0 GB, both under
  3,400. Qwen3-0.6B at 40k needs KV8V (112 KiB / position fp16 = 4.4 GB), the int8-V tier, which passed every quality
  gate incl. GSM8K. KV8, full int8, failed GSM8K and stays off.
- **Gates:**
  - positions < 8,192 bit-identical with and without the sidecar;
  - speculative == plain at 16k / 32k;
  - long-document NLL vs the HF reference at 16k / 32k;
  - a needle-retrieval sanity check;
  - the admission check at the chosen max_len;
  - speed and VRAM rows vs llama.cpp at the same contexts.

**N2. Dense continuous batching in carthage-server** (ROADMAP P3, dense).
- **The gap:** the dense server is single-slot, so many agents on one small model queue one at a time. The dense
  engine already batches (8 users 1,000 vs 292 tok/s llama.cpp, closed batches).
- **The plan:** the 7B scheduler's design (slots, exact greedy rows, admission, serve plans) on the dense engine.
- **Gates:**
  - batched == solo tokens;
  - OOM / starvation / tail-latency gates;
  - the P8 load test vs llama-server / vLLM, thresholds preregistered.

**N3. Several models for multi-agent work.**
- **The gap:** one model per server process, no routing. A switch also loses the cached context, and its re-prefill
  is the real cost: 66 s for 9,900 tokens on the 7B.
- **The plan:** one server per model behind a thin router, with a joint VRAM plan (each server's admission already
  sees the others' device memory). Each model keeps its own reuse cache, so a switch costs nothing.
- **What fits on 4 GB:** two small models side by side (e.g. 0.6B ~0.7 GB + 1.5B ~1.2 GB); the 7B alone.
- **Load times:** not measured yet. Measure them first.

**N4. The 7B engine for its whole family.**
- **The family:** the historical converter (/home/anarchy/Dev/gpu/tools/convert_bpts.py, read only) accepts qwen2,
  mistral and llama layouts and refuses q/k norm, sliding windows and scaled RoPE.
- **Gaps:**
  - the converter was never ported (L1 copied the engine and the finished artifact);
  - the engine does not re-check the architecture: a q/k-norm artifact made elsewhere would load and be wrong;
  - only Qwen2.5-7B is validated (exactness, speed, the VRAM model, the presets).
- **The plan:**
  1. engine-side refusal of every config feature it does not implement (as the dense loader);
  2. port the converter verbatim with tests;
  3. Mistral-7B-Instruct-v0.3 (its GGUF baseline is here), then Llama-3.1-8B (a 128k vocabulary: VRAM plan first).

  Each gets the same gates: exact speculation, a speed row vs llama.cpp with its own draft model, a measured VRAM
  model row.

**Setup per model (the answer, for the record).** Correctness is per architecture, not per model:
- the A2 oracle certifies a family;
- the tokenizer and chat template must be implemented exactly, else they are refused at load;
- each model is converted once, offline (GPTQ, minutes to about an hour);
- tuned launch flags are optional (unknown artifacts run correctly on defaults);
- quality claims are per model (perplexity + GSM8K rows).

GGUF import (M4) and a one-command `carthage build` (M5) would remove the manual step.
