# Roadmap: a complete dense inference engine

Status 2026-11-04: the master order and the item register are `research/n5/FIXES.md` (its Order and rows A-H,
G1-G116, from the audit of 2026-11-04); section 10 summarizes it. First written 2026-10-26, revised the same day after a read-only review of the historical tree (`/home/anarchy/Dev/gpu`
at `deea3db`) covering its serving stack, quantization research, kernels, model coverage, test infrastructure and
plans. Priors from that tree are cited as `gpu:<path>`; the small evidence files the plan relies on are copied into
[reports/imported/gpu-deea3db/](../reports/imported/gpu-deea3db/README.md). Historical numbers come from older engine
builds: they set priors and targets, never claims, until re-measured here.

This file is the single plan and stays the active view: closed items are removed from it, but every change is
logged in the append-only changelog at the end (date, item, amendment, commit, preregistration, raw result,
disposition), and results go to [RESEARCH_LOG.md](RESEARCH_LOG.md) or a report.

## 0. Scope, priority and definition of done

**Priority (2026-11-16):** Claude Code on Carthage. The served model is Qwen3-Coder-30B-A3B (MoE, experts on the CPU;
launcher and client setup in [CLAUDE_CODE.md](CLAUDE_CODE.md), G402). The judging metric is **E2E-2: successful
hidden-test tasks per hour of agent wall time** (G371, G382), with reproducibility (G384); speed and quality are judged
through it. Dense families follow the MoE path (Track A, section 7b).

**In scope:** MoE and dense decoder-only transformers on the GTX 1650 first, then other NVIDIA GPUs. Inference only
([INFERENCE_ONLY_SCOPE.md](INFERENCE_ONLY_SCOPE.md)): calibration-only PTQ and static transforms folded into weights
are allowed. Since 2026-11-14 (the user's breakthrough mandate; its register rows start at G372), small auxiliary training (predictors, draft heads) and
model-file edits (expert precision, pruning) are allowed when they uplift the engine or the model, under the
exact-greedy and numerics-tier gates. Pretraining, full fine-tuning and distillation are not in scope.

**Frozen (kept compiling and tested, not developed):** MLA, Mamba / hybrid models, the historical planner / cost-model /
economics programme, the C++ HTTP daemon prototype. Dense models larger than VRAM (CPU-resident weight planes, BPTS) are
Track L (unfrozen 2026-10-28).

**The dense engine is complete when:**
1. **Models:** at least eight dense models from at least five families each have a full baseline row at matched
   quality and stated bits per weight, produced by one command from an HF checkpoint (`carthage build HF_DIR`:
   calibration, conversion, validation, tier selection; item M5). A feature matrix (attention layout, q/k/v and o
   biases, tied / untied heads, sliding windows, soft-capping, RoPE variants and scaling, fused tensors, vocabulary
   overhang, head dimensions, q/k norms, post-norms) lists each supported feature with at least one gated model.
2. **Quality:** for each model, Carthage tiers C4 / C5 / C6 are at or below llama.cpp Q4_K_M / Q5_K_M / Q8_0
   perplexity on the same tokens, where "at or below" means the Carthage value minus the opponent's is not above
   the preregistered noise floor (run-to-run spread of the reference engine on the same slice), and pass the task
   and GSM8K gates against the same opponent. A tier that misses is not claimed.
   **Faster** means every cell of the speed matrix wins (Phase 3 classes) against the matched opponent: single
   user greedy decode after 128 / 512 / 2,048 / 4,096-token prompts with 128 generated tokens; TTFT at the same
   prompt lengths; closed batches of 4 and 8 users; under load (item P8) p50 / p95 TTFT and throughput at a fixed
   latency target; sampled (temperature 0.7, top-p 0.9) single-user decode at 512. Losing cells are reported and
   block the claim for that tier.
3. **Serving:** an OpenAI-compatible server with continuous batching, the common sampling options, stop strings,
   structured output and a prompt cache, passing hardening tests (validation, auth, limits, cancellation,
   overload) and measured under load against llama-server and vLLM (p50 / p95 / p99).
4. **Contracts:** a written determinism contract per mode (single row, batched, speculative, each KV format) with a
   test for every cell, and an ablation table attributing the speed lead.
5. **Standalone:** `carthage run MODEL` from a clean machine: native tokenizer and templates, no Python at serving
   time, installable package, time-to-ready reported.
6. **Portable:** the supported SM range is stated explicitly, and one representative card of each distinct shipped
   kernel path (DP4A decode on sm_61-75; tensor-core paths on sm_80+ if built) passes compile, correctness, memory
   and baseline gates. Untested SMs are refused at load or labelled unsupported.
7. **Bandwidth floor (2026-11-04):** single-user decode of every model at every supported context runs at >= 85-90% of
   the measured read bandwidth (188.1 GB/s), or its gap is explained by the cost model and recorded (FIXES D12).
   Measured 2026-11-04: 74-77% (1.5B / 3B, 8k-32k), 68.5% (0.6B, older build).
   **MoE:** decode is bound by host DRAM, not GPU bandwidth, so the floor is stated against host DRAM: the CPU-expert
   bytes per token at 85-90% of the measured host read bandwidth (18.7-21.2 GB/s [measured], G330). Host DRAM is 30.3
   of the 39.7 ms per token [calc, G381 (2)]; a shortfall is explained by the cost model and recorded (FIXES D12, G362).

## 1. Starting point

Measured on the GTX 1650 with Qwen3-0.6B, baseline harness, 2026-10-26
([bench/baselines/README.md](../bench/baselines/README.md)):

| | Carthage C4 (recommended) | llama.cpp Q4_K_M | llama.cpp Q5_K_M | llama.cpp Q8_0 | vLLM fp16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decode after a 512-token prompt (tok/s) | **333.1** | 152.1 | 148.0 | 120.0 | 84.1 |
| Decode after 4,096 tokens (tok/s) | **202.6** | 80.1 | 79.3 | 70.7 | 28.9 |
| Time to first token, 512 tokens | **111 ms** | 526 ms | 527 ms | 532 ms | 1,506 ms |
| 8 users, closed batch (aggregate tok/s) | **1,000** | 292 | — | — | under investigation |
| WikiText-2 perplexity vs fp32 | +3.90% | +4.30% | **+2.51%** | **−0.22%** | +0.00% |
| Bits per weight (executed bytes, `tools/bpw.py`) | **4.47** | 5.24 | 5.88 | 8.50 | 16 |

Higher-precision Carthage recipes already exist as artifacts but were never gated here
(`gpu:results/step5/r52d/native_test_finalists.jsonl`, same 40 x 512 protocol and fp32 reference):

| Recipe (artifact in `models/cbin/`) | Perplexity vs fp32 (historical engine) | Decode, early nvidia build (2026-10-19, ctx 128) |
| --- | ---: | ---: |
| `qwen3-0.6b-r52d-v6d6k6h6` (W6 V / down / k, W6 head) | +2.22% | 293 tok/s |
| `qwen3-0.6b-r52d-all5h6` (W5 everywhere, W6 head) | +1.10% | 278 tok/s |
| `qwen3-0.6b-r52d-all6h6` (W6 everywhere, W6 head) | +0.43% | 257 tok/s |

They are being measured through the baseline harness now (`bench/baselines/tiers.sh`).

**Do not repeat** without a materially new hypothesis (each was measured; sources in [RESEARCH_LOG.md](RESEARCH_LOG.md)
and the historical tree):
- Residual-GEMV variants: split-K (SK1, GS1/GS2: x0.76-0.92), two-stream ILP, 96-column shapes, packed-W4 preload,
  register / L2 prefetch (x0.71-0.90), tail redistribution, 4-column GEMV. **Reopened with a new hypothesis (2026-11-07, FIXES G164):** a ring of PFD + 1 register buffers with unconditional loads (the in-flight SASS walk proves loads stay in flight at every wait) on latency-bound narrow launches: queue 42a x0.984 at depth 1 on the 0.5B (deeper rings lose).
- Residual-to-consumer megakernel (closed by the global RMSNorm / per-64 A8 dependency; gaps + fusable work only
  0.43 ms of a 0.6B token, `gpu:PREREG_DG1.md`). **Reopened as FIXES G139 (2026-11-07):** a persistent kernel with grid barriers answers the global RMSNorm / per-64 A8 dependency (a barrier, not a fusion), and D19 now prices the per-launch fixed cost t0 at ~27-29% of the 0.6B / 0.5B token, more than DG1's 0.43 ms of gaps + fusable work; its feasibility toy (>= 95% of the ceiling) gates it, and it must reconcile DG1's estimate before it is built.
- Two-pass softmax decode attention (x0.59-0.87), RoPE fused into attention (x0.935, F3 −2.6%), split-head
  attention on 0.6B (x0.93).
- Larger prefill chunks (not byte-identical; over the VRAM cap).
- Sub-4-bit weights: W3, LUT, vector PTQ, ADMM-Q; lossless weight coding after Hadamard (codes at 3.75 bits).
- RTN MSE clip search (no gain: 22.51 vs 22.58); per-token INT8 K on biased-K models (Qwen2.5 k_proj outliers up
  to 414); host-RAM KV (x0.19-0.40).
- Speculation: lookahead (< 1.6 tokens / step), bit-plane self-draft (re-reads 75% of bytes: x1.0), tree
  verification (exact, not faster), the small draft model on 0.6B (x0.50-0.55), and any learned head.
- Per-32 activation scales or SmoothQuant for A8: activation quantization costs +0.00% with the rotation
  (`gpu:results/step5/r52d/sens1_dev.jsonl`).
- Greedy single-layer precision promotion (per-layer effects do not add; eight layers are negative).

## 2. Rules for every item

Measurement and gating (from `gpu:docs/phase3/PROTOCOL.md`, `gpu:docs/phase4/DESIGN.md` S8 and the recorded failure
modes in `gpu:docs/FOUND_ISSUES.md` and `gpu:docs/reviews/`):

1. **Preregister** each measured item: a short `reports/prereg/<ITEM>.md` with the commit, binaries, artifacts,
   workload, numeric decision rule and thresholds, written before the first timed run. Later changes are dated
   amendments, marked when written after seeing data.
2. **Speed decisions:** ABAB pairs in randomised, recorded order (at least 10; the preregistration states the
   minimum detectable effect and the pair count that resolves it from a pilot's variance); median of per-pair
   ratios; 10,000-resample bootstrap CI (seed 0). For engine changes: PASS when the CI lower bound clears the
   item's predeclared gain (+1% default), FAIL when the CI upper bound is below it, else one rerun whose pairs are
   pooled with the first run (stated in advance), then UNRESOLVED. **UNRESOLVED counts as FAIL for any default.**
   When several candidates are screened for one decision, the confirmation session runs only the chosen one, on
   fresh runs. External comparisons use the Phase 3 classes (TIE within ±3%, WIN / LOSS outside with non-overlapping
   ranges). CV > 5% triggers a second block, reported separately, never pooled.
3. **Clean environment:** the measuring lock; refuse to time with foreign GPU processes or the desktop on the GPU;
   `env_guard` allow-list for `CARTHAGE_*` / `OMP_*`; warm-up ≥ 60 s with the last three within 3%; cool-down
   ≤ 55 °C; steady-state claims add a 10-minute soak. The served binary / library stamp must equal the tested one.
4. **Byte-identical tier:** reference tests, Compute Sanitizer (memcheck, initcheck, racecheck, synccheck) on one
   short and one long-context case, and equality against a frozen release binary: tokens, SHA-256 of raw fp32
   logits at contexts beyond 512, llscore and the long-context gate, at batch 1 and the affected batch sizes.
5. **Numerics-changing tier:** perplexity (prose, code), both task suites, the long-context NLL gate and GSM8K at
   500 items, judged on the CI bound, not the point estimate. Before Q2 or M0 run, `docs/GATES.md` freezes each
   gate: dataset file and SHA-256, revision, token slices, prompts, scorer, seeds, reference implementation, the
   noise floor and the numeric threshold per tier; a gate change is a dated amendment that re-runs the affected
   rows. Search on set A; set B confirms only the final
   candidate. Bounds are relative to the engine's own noise floor. GSM8K below 500 items never decides anything.
6. **Fair comparisons:** each opponent re-tuned on the same session, same tokens, same VRAM cap, with a stated
   tuning space and budget; every report records the opponents' source revisions, build flags, binaries' hashes,
   command lines, CUDA / driver versions, GPU clocks and power limit, and keeps the raw samples; every external
   ratio states bits per weight and quality band; rows Carthage loses are reported (ISO1:
   iso-quality, iso-bytes, iso-nominal-format views).
7. **Honesty:** every number labelled measured / calculated / estimated; every attempted candidate reported,
   including failures; promotion needs a confirmation session; never enable a failed candidate by default;
   check RESEARCH_LOG and the list above before reopening an idea.
8. **Tests:** a missing model or input fails a test, never skips it; tests run one pytest process per file; a
   pre-commit hook runs the GPU-free suite; a coverage map lists each guarantee with its test cells, and a
   guarantee without a cell is a listed gap.
9. **No regression and rollback:** every phase ends with decodebench at context 128 / 1,024 / 4,096 within −1%
   (CI) of the previous release and the baseline harness rerun for the section 1 tables. Defaults are versioned;
   every new kernel path and KV mode has a flag that restores the previous one; the previous release's binary and
   artifacts are kept; a field regression in quality, crashes or latency triggers a rollback, which the release
   gate exercises once per release.
10. **Every step ends with a Codex red-team:** implement -> tests -> Codex review of the step's code
    (`codex-review --range A..B --spec ...`, or `--audit FILES` for existing code, `--plan` for plan changes) ->
    verify each finding (repro, failing test or violated invariant; wrong findings rejected with a reason) -> fix
    all real issues -> tests -> commit. At most two Codex rounds per step; accepted findings end in a test or a
    check where possible.
11. One PR per item, reviewed, with tests; one roadmap (this file).
12. **Measurement hygiene (N5 G43, lessons from the historical tree, section 11b Track L):** never hand off CPU-GPU
    with `cuStreamWaitValue32` (it hung there; a GPU kernel spinning on a host flag works: wait on `== v`, never
    release early, mind the display watchdog); load-path benchmarks use real plane bits (a constant fill made one
    conversion look 5.5x faster). From 2026-11-04 the project rules in `CLAUDE.md`
    (predict / dispatch / VRAM / trace, evidence decides, one implementation, derived parameters, combined runs) apply to
    every item.

## 3. Track V — validation infrastructure (first, because every other track depends on it)

Ported from the historical tree with provenance lines, dense paths only.

- **V4. Family correctness:** `gpu:tools/family_check.py`, `same_weights_check.py`, `tests/test_families.py`,
  `test_tiny_archs.py`, `test_rope_scaling.py`: every dense family matches transformers at W8 on prefill and decode
  before it gets a quality row (separates wiring errors from quantization error).
- **V5. Soak and drift** (minimal part closed 2026-10-27: `tools/soak.py`; the full set below is for releases): `gpu:bench/step5/e1_sustained.py` (≥ 600 s thermal-logged), `gpu:benchmarks/drift.py`
  (long-generation KL / top-1 by position), `gpu:tools/drift_sentinel.py` (driver / CUDA / model fingerprint with
  PASS / BLOCK / ABSTAIN) for releases, R3 and H.
- **V6. Profiling:** `gpu:tools/launch_histogram.py`, `prefill_histogram.py`, `gpu:bench/step5/dg1.py` (per-kernel
  time, DRAM bytes, L2 hit rate, gap classes, any batch size and context).

## 4. Track Q — quality

Goal: definition-of-done item 2. Evidence already in hand (`reports/imported/gpu-deea3db/r52d/`): A8 activations
cost +0.00% with the rotation; the W8 head / embedding +0.15%; the loss is W4 weights, spread across types (share
recovered by restoring one type to fp: down 28.5%, gate 13.2%, k 12.0%, up 10.7%, o 7.8%, q 7.5%, V 2.2%, head 0.9%);
at equal bytes, spreading bits (all-W5) beats every W4 / W8 mix; decode speed tracks weight bytes within ~1.5 points.

- **Q2. Tiers for Qwen3-0.6B.** Gate the existing recipes first against the section 0 thresholds: C6 = `all6h6`
  (+0.43%; Q8_0 measures −0.22%, so C6 is claimed only if within the noise floor of it), C5 = `all5h6` (+1.10%) or
  `v6d6k6h6` (+2.22%; target Q5_K_M's +2.51%), C4 = today's recommended; the W6-down option
  sits between. Then rebuild C5 / C6 on top of this repo's byte and calibration wins (production head calibration,
  TRI2, g128 where safe) and re-gate. Watch the head: a W6 head improved perplexity but not tasks or GSM8K in the
  quality audit. W8 everywhere is only a fallback (more bytes than W6 for no measured gain).
- **Q3. Better calibration, same bytes** (candidate budget preregistered and capped at the five screens below,
  ranked by Q1's error budget; the track stops once the tiers pass): Sequential GPTQ calibrated with the final mixed allocation (never done
  for the finalists); act-order decided per model on held-out layer error (it helped 0.6B, hurt Qwen2.5-1.5B);
  k at W5 / W6 on top of safe13 + down6 (best sensitivity per byte, never tried); group-32 weight scales with
  GPTQ + Hadamard screened in the simulator (RTN g32 recovered half the gap to K-quants; kernels need
  64-multiples, so this is a kernel item only if the screen pays); AWQ-style per-channel scaling and the per-layer
  rotation search (identity / Hadamard / sign-flip) as low-expectation screens.
- **Q4. Spend freed quality on bytes:** if Q3 lowers error at fixed bytes, move more tensors to W4 g128 and re-gate
  (the only remaining byte lever for short-context decode; estimated +3-5% at context 128).
- **Q5. `tools/autoquant.py`:** allocation by tensor type and bit spreading (not greedy single layers), speed
  modelled by bytes, finalists pinned before the test set is touched (skeleton:
  `gpu:bench/step5/q1w56_finalists.py`, `ab_recipes.py`); KL pre-screen (`gpu:bench/step5/qm1_calibration_pairs.py`)
  as a filter only, never a gate (no single threshold reproduced the gate verdicts). Emits C4 / C5 / C6 per model.
- **Q6. Broader evals (optional):** sandboxed HumanEval / MBPP and a small chat eval; neither repository has one.

## 5. Track S — speed

Hardware facts (measured, `reports/imported/gpu-deea3db/hwbench_2026-09-28.txt`): VRAM read 188.1 GB/s, write 176.7,
L2 1,080 GB/s; fp32 FMA 2.49 TFLOPS, half2 6.15; DP4A 9.74 TOPS sustained; graph launch 0.6 us, grid sync ~0.9 us.

**The floor (2026-11-04, FIXES D12)** is the gate of every S item: decode at >= 85-90% of 188.1 GB/s. The cost model
(tools/cost_model.py) attributes the gap per kernel family; on the 1.5B at 8k the weight GEMVs already reach 89-93%,
attention 61% and the small kernels plus gaps take 0.59 ms of 7.82, so attention efficiency and fusion are the levers.

- **S2. One default KV cache:** CLOSED 2026-10-28 without a byte-identical fix (`reports/CLAUDE_DECODE_PROFILE.md` 4.15: the loss is DT1 +0.48 us, a +0.48 us launch gap and +0.48 us on the next o-proj per layer, and the KV8 writer +0.8 us on W4-V layers; `auto` stays; CS2 kept as a by-product). Original item: close KV8V's short-context loss (~43 us / token, no known fix yet). Gate: KV8V ≥ fp16
  at every context 128-4,096, byte-identical to today's KV8V. Realistic outcome: partial; keeping `auto` is an
  acceptable end.
- **S3. Long context beyond KV8V:** FP16 attention-sink rows + INT8 K with **per-channel** K scales (KIVI-style) or
  static smoothing, not per-head. Ceiling: full KV8 is +11.6% over KV8V at 4K; realistic +8-11% if GSM8K passes.
  Pure-byte ceilings at 4K (calculated): ~275 tok/s KV8V (today 202), ~324 KV8.
- **S4. Prefill:** fp32 floor at 4K is ~1.55-1.65 s TTFT (attention ≥ 0.77 s at FMA peak, today ~1.1 s; GEMM
  ≥ 0.37 s, today 0.55 s, already 66-70% of DP4A peak). Byte-identical items: two blocks per SM for PA2 at long
  prompts (a few %). Numerics-changing: half2 P·V with fp32 accumulation, the only route to ~1.4 s, behind the
  quality gates.
- **S5. Batched decode** (the open lever: GEMV efficiency 79% at 1-3 rows, 47% at 8, 28% at 16; ceiling at 8 users
  with 128-token prompts ~2.9k tok/s vs 1,000 today): in order, (a) tiled W4 decode GEMM for 8-16 rows keeping each
  column's K order (byte-identical; estimated x1.46 on the weight portion at 16 users; **closed by its stop rule**,
  research/x5/PLAN.md:683, FIXES G74), (b) 16-row graphs
  (`GRAPH_MAX_ROWS` is 8 though the GEMV supports 16; watch the +17% step at the MM=4 -> 8 tile change), (c) a
  batched fused head + argmax (head at 38% DRAM at 16 rows), (d) attention fusion last (batched attention already at
  87% DRAM). Targets quoted against the per-context KV byte ceiling; KV8V matters most at batch ≥ 4 and ≥ 1K.
- **S7. Fewer bytes:** via Q4.

## 6. Track P — serving

Most of the server can be ported from `gpu:serve/` (FastAPI, tested, audited); native continuous batching is new
work (the historical scheduler drove only the PyTorch engine; native models were served one request at a time).

- **P1. Single-slot OpenAI server first** (`tools/serve.py`, ported from `gpu:serve/api.py`, `generation.py`):
  `/v1/completions`, `/v1/chat/completions` (SSE), `/v1/models`, `/healthz`, Prometheus `/metrics`, OpenAI-style
  errors (400 / 429 / 499 / 500 / 503), bearer auth required off localhost (`hmac.compare_digest`), the
  `IncrementalDetokenizer` (UTF-8 safe), `StopMatcher` (stop strings across chunks), token-id range checks and the
  serving-oracle preflight (`gpu:tools/make_serving_oracle.py`, date-pinned templates). Tests:
  `gpu:tests/test_serve.py`, `test_api_validation.py` with the GPU-free `fake_native_engine.py`. Labelled
  "experimental local" until P7's hardening tests pass. Authentication is on by default for every deployment
  (an explicit `--insecure-local` opt-in for tests), binds to 127.0.0.1 by default, reads its key from a file with
  0600 permissions, limits request size and rate, and ignores forwarded headers unless a trusted proxy is
  configured. Gives P8 a target early.
- **P2. Sampling parity:** port `cdense_stream_ex`'s top-k (ties kept) and repetition penalty
  (`gpu:native/sampling.h` `filtered` / `penalised`, with `test_native_sampling.py`) into this repo's buffer-reusing
  sampler; add min-p, presence / frequency penalties, logit bias, per-request seed, top-n logprobs; the model's
  `generation_config` defaults apply unless the request overrides them (FOUND_ISSUES #55); chi-square distribution
  test (`gpu:benchmarks/speculative_sampling_chi2.py`).
- **P3. Continuous batching in the library:** `cdense_submit(prompt, params) -> slot`, `cdense_step()`,
  `cdense_cancel(slot)`; per-slot sampling on the batched path; new prefills in bounded chunks between decode
  steps (512-token budget per iteration, from `gpu:serve/scheduler.py`); bounded queue with 429 + `Retry-After`.
  Handles carry a generation tag (a stale handle is refused); ownership and threading rules are written in the
  header (one stepping thread; submit / cancel are thread-safe and enqueue); cancellation is idempotent and takes
  effect at the next step boundary; a reused slot never delivers a previous request's tokens; race tests cover
  cancel / step / complete / reuse and client disconnects. Admission is by total worst-case residency, not KV
  alone: weights, CUDA context, workspaces, graph captures, prefix cache, transient prefill buffers and measured
  allocator overhead, from measured peaks per mode plus reserved headroom (calculated: Qwen3-0.6B fp16 KV alone is
  ~112 KiB / token, so 8 slots x 4,096 tokens is ~3.7 GB and cannot fit); a configuration that does not fit is
  refused at load, before any request is accepted, with a test that forces the refusal. Fairness: per-request
  token and KV accounting, a bound on how long decode rows can wait behind prefill, queue-time and generation
  deadlines, and an adversarial mixed-length load gate. RNG state is per request and indexed by token, so sampled
  output is identical across batch order, staggered joins, neighbour cancellation, graph / eager and 1 / 4 / 8 / 16
  row transitions (tested). Exactness test
  states which kernel family each row uses (rows can cross the 16-row GEMV / GEMM boundary) and runs V2's class A
  checks for batch size, order and staggered joins. The one-row graph stays the path when one slot is live.
- **P4. Prefix cache across requests:** the cache key covers the model file hash, launch flags, KV format, RoPE
  configuration, template id and the token prefix and positions; any fingerprint change invalidates; memory is
  bounded, zeroed on eviction and isolated per API key (no cross-tenant reuse unless configured); collision and
  isolation tests. Prompt tokens only, on chunk-aligned blocks (reusing generated-token KV
  failed exactness 22 / 36 because a short re-prefilled tail takes the row-wise GEMV; prompt-prefix reuse passed
  36 / 36 with −69% last-turn TTFT, `gpu:results/step5/PREREG_EC1V1.md`).
- **P5. Structured output:** per-step token mask (grammar / JSON schema) with a masked variant of the on-GPU
  argmax; `n > 1`; tool-call formatting.
- **P6. Server on P3:** the Python scheduler shape drives `cdense_step` while P3 is built; multi-user metrics.
- **P7. Hardening (a reusable release gate, rerun on every server: after P1, P3 / P6, P5 and R2; no server
  inherits an earlier result): auth, limits, cancellation, client disconnect, overload, malformed input (4xx, never 500),
  backpressure stress (`gpu:benchmarks/stress_test_carthage_core.py`, `tests/test_scheduler.py`).
- **P8. Serving benchmark:** an HTTP adapter in `bench/baselines`, Poisson arrivals and an agent / prefix-heavy
  trace (`gpu:native` `servesim` + `tools/serve_model.py` as the trace driver and predictor;
  `gpu:benchmarks/data/multi_user_prompts.json`), TTFT and latency p50 / p95 / p99 from raw samples under the
  served environment, J / token optional (`gpu:tools/energy_serving.py`); against llama-server and vLLM (fixing the
  vLLM batched measurement first).

## 7. Track M — dense models

Checkpoints already on disk (`/home/anarchy/Dev/gpu/models` -> `/models/carthage-archive/models`, read-only; copy
or link what each item needs): Qwen3-0.6B, Qwen2.5-0.5B / 1.5B / 3B / 7B, Llama-3.2-1B, Gemma-3-1B, Gemma-2-2B,
Granite-3.3-2B, OLMo-2-1B, Phi-3.5-mini, SmolLM2-360M, Qwen2.5-Coder-0.5B, ERNIE-4.5-0.3B; Q4_K_M GGUFs for each,
Q5_K_M for four. Not on disk: Llama-3.2-3B, SmolLM2-1.7B. Disk is the constraint (`/home` ~1.8 GB free, `/models`
~7.7 GB): M items include a disk budget.

- **M0. Retire the RTN rows:** this repo's Qwen2.5-1.5B / 3B artifacts look like the RTN recipes the historical
  tree found worse than Q4_K_M (1.5B 10.10 vs 9.57). Rebuild with GPTQ + Hadamard, V W8, GPTQ W4 head (historical
  9.31 / 8.27, below Q4_K_M) and re-measure speed; gate "ppl ≤ llama.cpp Q4_K_M on the same tokens". Historical
  W5 / W6 parity pins exist for both (`v6d6h6` +1.48% / +1.44%).
- **M1. Validation ladder**, each through V4, autoquant (Q5) and the baseline harness, in this order (by prior
  evidence and disk): Llama-3.2-1B (historical 1.53x llama.cpp, ppl below Q4_K_M), Qwen2.5-0.5B, OLMo-2-1B (V and
  down must stay W8), Granite-3.3-2B, Gemma-3-1B (fp16 arithmetic loss: W8 is still +1.1%; calibrate in bf16;
  tokenizer one id larger than the vocab; 512-token sliding window), Phi-3.5-mini (fused qkv / gate_up, longrope;
  W8 does not fit, bf16 reference), SmolLM2-360M (hidden 960 needs the group-64 fallback), Gemma-2-2B last (RTN
  +16%, GPTQ required; soft-capping, alternating windows). Llama-3.2-3B and SmolLM2-1.7B once disk allows. Includes
  one RoPE-scaled model and a per-model RAM / disk / VRAM feasibility check.
- **M2. Per-model measured launch flags** in the artifact configuration table (fusions are model-dependent:
  TRW1 gave +0.2-0.4% on 1.5B / 3B).
- **M3. Converter without PyTorch** (safetensors -> cbin) for the validated families; new work (every historical
  converter imports torch); byte-for-byte against `tools/convert.py` on tiny checkpoints of every family plus the
  Qwen-bias and Llama-tied cases; V3 fuzzer passes.
- **M4. GGUF import** from `gpu:tools/gguf_import.py` (dequantize to HF layout, reverse the Q/K permutation, rebuild
  Llama-3 RoPE scaling, split an untied Q6_K head; `qwen2` / `llama` only, with its oracle and mutant tests). First
  run the same-file A/B (`gpu` GG1: on identical Q4_K_M weights the larger-model edge may vanish). Ship the W8 path
  first (historical x1.0001-1.0013 of llama.cpp perplexity); W4 re-pack gated at ≤ 1.03x (it failed on Llama at
  x1.033; exact Q4_K needs group-32 / 16 kernels). Imported artifacts are labelled non-tier and never default; they
  count toward quality or speed claims only after the normal C4 / C5 / C6 gates.
- **M5. One command from an HF checkpoint:** `carthage build HF_DIR` runs calibration, conversion, validation and
  tier selection and writes C4 / C5 / C6 atomically (all or none) with their gate reports; `carthage run` launches
  one. Clean-machine test: the documented command from a fresh HF download to a served request with no manual
  step.

## 7b. Track A — the full dense family (decided 2026-10-28)

Goal: every dense decoder-only text architecture runs, or is refused at load with the field and value that caused it -
never run approximately. llama.cpp's breadth is about 55-60 dense architectures, each a hand-written graph
(`third_party/llama.cpp/src/models/`, 150-250 lines each); here the kernels are already shared, so coverage is per-family
schemas plus verification. The same machinery is groundwork for the frozen families (an MoE expert is a dense FFN; a
hybrid's attention layers are dense layers); they stay frozen until the dense tracks are complete. Codex plan review
2026-10-28: two rounds, 17 + 8 findings, folded in below.

Permitted numeric transformations are exactly the engine's documented quantization formats (W4 / W5 / W6 / W8 per
`docs/GATES.md` recipes), fp16 activations with fp32 accumulation where the kernels define it, and the KV-cache formats.
Every structural substitution, omitted operation, clamped configuration value or silent fallback is a refusal.

- **A0. Inventory, machine-checked:** `docs/ARCHITECTURES.md` is generated from both registries at pinned revisions
  (transformers 4.56.2 by package hash, llama.cpp commit `6050b46`): every entry of each gets a disposition - dense
  text decoder (in scope), alias of another entry, versioned variant, or out of scope with the reason (MoE, SSM /
  hybrid, encoder, multimodal tower). An alias must resolve to the same pinned modeling implementation, predicate and
  tensor schema, or it becomes its own configuration class. A conformance test per inventory entry asserts its schema or
  its pre-allocation refusal (field and value). Multimodal models whose text decoder is a dense family count through that family.
  The 39 transformers-native dense families first; the remote-code ones (internlm2, baichuan, chatglm, minicpm, exaone,
  openelm, deci, jais, xverse, orion) stay **refused** until a pinned, reviewed copy of their modeling code produces
  references in a quarantined environment (llama.cpp on the same weights is a secondary check, never the oracle).
- **A1. Per-family schemas (not one generic descriptor):** each supported family has a reviewed predicate over the
  pinned modeling implementation: the accepted configuration keys, values and combinations (defaults included), and
  a tensor schema (names, shapes, fused-QKV / gate-up orders, transpositions, head-dimension rules). Shared feature
  code implements norms (RMSNorm / LayerNorm with or without bias; pre / post / sandwich), MLPs (gated SiLU / GELU,
  plain GELU / ReLU), attention (MHA / GQA / MQA, QK norm, biases, soft-capping, sliding / alternating windows, scalars),
  positions (RoPE half or interleaved, partial, scaling linear / NTK / YaRN / Llama-3 / longrope; ALiBi; learned
  absolute; none), block layout (sequential / parallel, shared or separate norms), multipliers and tied heads; a family
  may add explicit handling where these are not enough. Anything outside the predicate, an unknown key, a different
  transformers revision, a missing or extra tensor or a shape mismatch refuses before any GPU allocation, naming the
  field and value.
- **A2. Oracle (independent of the converter):** the primary reference loads the original HF state dict with
  transformers itself; the converter's Python engine is only a diagnostic. Two gates, kept separate: (a) structural -
  HF run with the engine's own dequantized weights against the engine, elementwise on logits and on selected
  intermediate activations (per-layer outputs, RoPE'd Q / K), plus tensor-mapping checks from test-only, index-level expectations derived from the A1 schema (no converter
  helpers); (b) numeric agreement for every documented weight format and KV-cache format - top-1 agreement, per-token
  NLL difference and full-logit-vector bounds (maximum absolute error, KL divergence). Metric definitions, thresholds
  and the HF settings (dtype, eval mode, attention backend, inputs) are checked in before any result is measured, and
  all are stated as bounds, never as exactness.
  Stateful paths are compared with HF too: token-by-token decode, several prefill chunkings, cache continuation,
  cached-versus-full equivalence, batch boundaries. Fixtures: fixed seeds, asymmetric diagnostic weights, distinct
  heads, nontrivial biases, odd legal widths; a generated coverage manifest maps every predicate leaf, graph-construction path, multi-field
  dependency, default and boundary of A1 to at least one tiny fixture (an uncovered entry blocks promotion), and boundary lengths for each position and mask scheme (window edges, scaling
  thresholds, learned-position limits, ALiBi distances, padding). Negative fixtures: mutations of each accepted
  fixture (unknown type, key, value, tensor, shape) must refuse. A fast CPU pre-gate runs in CI; promotion to supported
  needs the sm_75 lane (the real kernels, the 4 GB load path, peak memory); sm_75 is the only supported target until
  Track H adds a lane per kernel / code-generation path.
- **A3. Missing features, generated from A0's matrix:** every missing feature and its dependencies, ordered by
  families unlocked (first estimate: LayerNorm with bias and parallel blocks - falcon, gptj, gpt_neox, phi, cohere,
  codegen, persimmon; partial and interleaved RoPE - phi, gpt_neox, stablelm, persimmon, glm, glm4, gptj, codegen;
  learned absolute positions - gpt2, gpt_bigcode, opt, gpt_neo, biogpt; ALiBi - mpt, bloom). A family is "supported"
  only when all its predicates pass A2.
- **A4. Real checkpoints:** one pinned checkpoint revision (artifact hash, tokenizer, recipe, prompts and expected
  bounds recorded) per supported configuration class, through V4 / M1's gates; a family stays "planned" until that
  passes. Quality and speed claims stay per model.
- **A5. Family plan (written 2026-10-29, after GPT-NeoX and StableLM).** Inventory state: 51 dense transformers types,
  9 certified, 4 IR path (gpt_neox, stablelm, code_llama, ernie4_5), 38 refused. Every family follows the same chain:
  convention pinned to the source hash, discovery / IR, oracle, A2 fixture with planted bugs, native path, native ==
  oracle bit-exact, one real checkpoint at W8 within ~1-2% of fp32 perplexity, Codex, the release gate, the full suite.
  Clusters in order (cheapest families unlocked per new feature first):
  1. **A3.1 LayerNorm / parallel blocks (finish):** phi (head dimension 80 in attention, shared-LN parallel block,
     tanh-GELU, biased head; phi-1_5), gptj / codegen (interleaved partial RoPE, codegen's fused qkv order;
     codegen-350M-mono), stablelm parallel + qk_layernorm, falcon (MQA / GQA, parallel; ALiBi branch refused until
     A3.4; falcon-rw-1b), persimmon (qk LayerNorm, ReLU², partial RoPE; fixtures only), cohere / cohere2 (parallel
     bias-free LayerNorm, logit scale, interleaved RoPE, cohere2 sliding / global; fixtures until Track L).
  2. **A3.2 Llama variants (mostly convention deltas):** gemma v1 (GeGLU, embedding scale, (1+w) norm), helium,
     open-llama, seed_oss, hunyuan_v1_dense (qk norm), exaone4 (qk norm, post-norms, window), smollm3 (no RoPE on every
     4th layer), glm / glm4 (partial interleaved RoPE, post-norms), starcoder2 (LayerNorm bias, plain GELU, biases),
     nemotron (LayerNorm1p, ReLU², partial RoPE), olmo v1 (weightless LayerNorm, qkv clip), arcee (ReLU² ungated),
     apertus (xIELU, qk norm).
  3. **A3.3 absolute positions:** gpt2 / gpt-sw3 / openai-gpt (learned table, Conv1D transposed weights), gpt_bigcode
     (+MQA), opt (offset 2, ReLU, pre / post variants), gpt_neo (alternating local 256 / global, no 1/sqrt(d)), biogpt,
     xglm / ctrl (sinusoidal). One new feature: input position embedding with a position-limit refusal.
  4. **A3.4 ALiBi:** mpt, bloom (embedding LayerNorm, its fused qkv order); ALiBi bias in prefill, decode and chunked
     attention, fixtures at long distances.
  5. **A3.5 one by one:** diffllama (differential attention, if the kernel cost is small), gpt_neox_japanese, cpmant,
     modernbert-decoder, gemma3n_text (AltUp, LAuReL, per-layer embeddings; last). bitnet stays refused (a new weight
     format, not an architecture). Remote-code families stay refused per A0.
  Alongside: A0 classifies llama.cpp's 40 unclassified entries; A2 gains the coverage manifest, negative fixtures and
  boundary lengths; A4 checkpoints are downloaded one at a time under the disk budget and deleted after their row is
  recorded; GPTQ is extended to LayerNorm / bias / parallel families before any of them gets a quality tier (RTN W4 is
  x1.43-1.45 perplexity on Pythia / StableLM). Interleaving with the other phases: A3.1 closes phase 2b; A3.2 runs
  during phase 3's GPU-bound gates; A3.3 in phase 4; A3.4-A3.5 in phase 5. Real checkpoints above ~3B wait for Track L.
- Every change touching loading, conversion, graph construction, kernels or quantization runs the byte-identical
  release gate for the already-supported families (pinned artifacts, flags, CUDA stack and hardware).

## 8. Track R — standalone runtime and packaging

- **R1. Native tokenizer** (BPE / SentencePiece from `tokenizer.json`) and chat templates (a minimal Jinja subset);
  new work (no historical native tokenizer exists); token-for-token against transformers on the evaluation and
  serving corpora plus generated adversarial inputs (normalisation, byte fallback, added and special tokens,
  malformed UTF-8, embedded NULs, Unicode edge cases, streaming encode / decode boundaries) for every supported
  tokenizer configuration, with date-pinned Llama templates and the Gemma vocabulary overhang in the acceptance
  tests.
- **R2. `carthage-server` binary** on R1, with the Python server kept as the reference: **R2a** single-slot (P1's API,
  errors, auth and limits, P2's sampling; differential test against the Python server on the same requests), then
  **R2b** on the library scheduler (P3).
- **R3. Packaging:** `make install`, a Python wheel, a Dockerfile, `carthage run MODEL`; a portable CPU target
  (no `-march=native` in release builds); time-to-ready measured (host layout conversion dominated load
  historically: 8.7 s -> 1.7 s after a fix); V5 drift sentinel PASS on a clean machine.

## 8b. Track L — large dense models (GPU + CPU) and long context

Added 2026-10-28 at the user's direction. Dense only: the historical MoE / MLA offload stays frozen. Source:
`gpu:docs/BPTS_NATIVE.md` and `gpu:results/step5/PREREG_{LC1,O8,R7b3,R7b2p,CS1,O18A,O18B,PFB,PFC,AG1PC,AG1KVQ,WD1}.md`
(read-only). Historical numbers below are imports to reproduce, never claims of this repository.

Measured there on this GTX 1650, Qwen2.5-7B (GPTQ + Hadamard W4, WikiText-2 ppl 6.896 vs Q4_K_M 6.928 on the first 40 chunks;
re-measured here on all 583: 8.2413 vs 8.1898, 0.63% behind, N5 G204): the BPTS
engine (3 high bit-planes in VRAM, the low plane in pinned RAM, the 3-bit model as its own exact draft, the CPU adding
the low-bit residual at verify) decoded **24.16 tok/s vs llama.cpp 10.56** (`-ngl 20`, certified LC1, ratio 2.29),
28.9 tok/s in the last uncertified build (later revalidated on a certified binary with the served configuration:
**28.86 [26.15, 29.14] vs 10.58**, ratio 2.73, peak 3,318 MiB, `gpu:results/step5/PREREG_RV1.md`; L1's reproduction target), TTFT 1.58 s vs 5.65 s at 512 tokens, peak 3,334 MiB, 0.82 GB pinned RAM,
4.9 GiB file. Single-channel DDR4 (14.5-21 GB/s) is the CPU-side limit; a second DIMM was priced as the largest
remaining lever (hardware, the user's call).

- **L1. Port the 7B BPTS engine** (`gpu:native/bpts.cu`, `engine_bpts.cu`, `capi_bpts.cpp`, `bpts_main.cpp`,
  `tools/convert_bpts.py` (not ported: the converter is part of N4, FIXES G97), `runtime/native_bpts.py`) with only its kept features: pipelined drafting (depth 2; the default is now depth 0, x5 PLAN:802),
  zero-copy residual, `OMP_WAIT_POLICY=ACTIVE` with 10 threads (logical CPUs minus the 2 spinning host threads:
  +4.0% pooled over 6 threads, every prompt faster; OpenMP's defaults made one thread a straggler under any load,
  `gpu:results/step5/PREREG_OMP1.md`, `OMP1R`; re-measured here), CS1 (fp16 group scales in the residual, +6.3%, byte-identical),
  draft gating `tau 0.4` (R7b2p, x1.042), exact speculative sampling (chi-square tested), multi-user batched
  drafting, the 240 MB low-plane cache, PF-B prefill attention, O18a / O18b split-context and shared-K/V verify
  attention, AG1-PC prompt-prefix reuse (256-row aligned; TTFT 9.38 -> 2.23 s). Not ported (measured dead ends):
  PCIe layer streaming (later built in x5 as BT-PCIe / GER, x5 PLAN:1521-1549), fitted low bit, LS1 layer-skip, DE1a, EAGLE-3, the Python layer-streaming path. Gates: the
  port reproduces the historical outputs token for token; speculative = plain greedy; V-track determinism cells;
  perplexity and GSM8K D at the section 3 rules against llama.cpp Q4_K_M 7B; speed against llama.cpp with **both**
  sides tuned (ngl and thread sweep on llama.cpp first; the historical H3 retune found its thread / wait / binding axes
  all TIE, and the lever that moves it is the VRAM cap - at 3,600 MiB it fits `-ngl 22`, +17.1%, while Carthage gains
  ~5%, `gpu:results/step5/PREREG_H3.md`, `PREREG_CAP36.md` - so the cap is fixed per comparison and stated), the
  speculative cells judged per prompt (pooling prompts whose acceptance differs 9-20% gives UNRESOLVED when every prompt
  wins, `gpu:results/step5/PREREG_OMP1.md`; the per-prompt rule is written before the run), same prompts and templates (an early 1.52x compared chat-templated against raw prompts). RAM / disk budget
  stated before the conversion (the 7B checkpoint and a 4.9 GiB artifact). **Not yet met** (2026-11-04): the 7B quality
  re-measured here against Q4_K_M, the both-sides-tuned llama.cpp sweep and the Codex review of the port (FIXES G91).
- **L2. 7B prefill and TTFT:** PF-B, prefix reuse in the server (P4), then the qgemm2 headroom (PF2 priced <= ~8%).
- **L3. Max-VRAM profile** (opt-in, never default): a 460 MB low-plane cache gave +7.7% (24.61 tok/s) at 3,606 MiB,
  above this repo's 3,400 MiB cap; shipped only as a labelled profile once the cap policy names it.
- **L4. Contexts beyond 4,096:** artifacts store RoPE tables for a fixed number of positions; a verified RoPE sidecar
  (`CARTHAGE_ROPE_TABLE`) now extends them (dense 1.5B / 3B to 32K in N1, PR #41; the 7B to 10,240 in x5). Originally (re-convert with
  `--max-len`; Qwen3-0.6B is trained to 32K, Qwen2.5-7B to 32K). Memory first, calculated: Qwen3-0.6B fp16 KV is
  ~112 KiB / token (32K = 3.6 GB: does not fit), int8 K + V ~56 KiB (32K ~1.8 GB: fits beside 0.5 GB of weights), so
  S3 (per-channel int8 K, KIVI-style, sink rows fp16) is the enabler; Qwen2.5-7B fp16 KV is ~56 KiB / token with
  ~66 MB VRAM headroom, so each 240 MB of low-plane cache given up buys ~4.3K tokens (a measured trade-off curve, not a
  guess). Long-context decode attention as split-context (flash-decoding) in the dense engine (O18a's pattern; the
  dense O18d A/B never produced a result). Gates: needle / passkey retrieval and long-document perplexity at 8K /
  16K / 32K against llama.cpp at the same context, plus the GSM8K and perplexity rules for the KV format. Lessons kept:
  per-token int8 K failed on Qwen2.5 (k_proj bias outlier channels up to 414; top-1 96.2%), a whole KV cache in host
  memory is far slower (1K: 24.96 -> 9.95 tok/s; TTFT x17), KV quality bounds are relative to the engine's own fp16
  noise floor (mean |d| 0.0255, top-1 98.45%), and windowed draft attention lost acceptance (WD1 closed).
- **L5. KV beyond VRAM, priced first:** a hot window plus attention sinks on the GPU and cold KV in pinned host memory
  read by the attention kernel (not the rejected whole-cache-on-host design); only if L4's measured memory curve
  shows a context the users need that int8 KV cannot hold.

## 9. Track H — other GPUs

Run `gpu:tools/hwscan.py --check` (hard-coded SM counts, VRAM caps, clocks, `sm_75`, paths) as the first gate; follow
`gpu:docs/SECOND_HARDWARE_PROTOCOL.md` (blind predictions committed before measuring); measured `hwtune` profiles per
card (DP4A from sm_61; sm_80 / 86 / 89); tensor-core INT8 GEMM for prefill and batched decode on sm_80+, with the
DP4A path kept for single-row decode.

## 10. Order

**Reordered 2026-11-08 (the user):** G168's decision -> D12's bandwidth scoreboard -> Track A's families -> speed levers ranked by the scoreboard -> quality tiers -> long context for agents; the remaining cost-model stages run when a lever needs them (FIXES Order, its first block, with rules (a)-(d)). **Master order (2026-11-04).** The stages in `research/n5/FIXES.md` (Order) replace the phase order below. **Now (2026-11-07):** Order stage 0 = Phase A (the LaunchDescriptor resolver, plan export, carthage_cost: H9 / H28), B (the GEMV spine: H27 / H8), C (G139's megakernel), D (LayerPlan: H29). The phase
table stays as the record, with its corrections (FIXES G63). Phase 1's exit is not met (no Q8_0-class tier; `all6h6` is
claimed against Q5_K_M, a C5-class claim). Phase 2's exit is not met (Qwen2.5-1.5B's C4 is unclaimed). L1 is marked
done without its gates (G91). The 7B P3 is built without phase 3's P8 exit. In short:

0. A1 / A2 (fp16 DT1 / DT1R) opt-in with the harness fixes, the merge-validation queue and the documentation batch.
1. Correctness and harness (the 7B feature predicate, GPTQ window exactness, silent slow paths, the duplication and
   constants sweeps, tracing levels).
2. A1 default with release r2.
3. The cost and quality models (N5.2): every open model bug explained.
4. The cost model ranks every engine item; only the top ones run, and duplicates are merged.
5. Track A, interleaved: CPU work from stage 1, GPU validation from stage 3.
6. Serving: P3-P8, R2b.
7. Quality tiers Q2-Q5 and M1 / M2.
8. Track L.
9. Release and portability: M3-M5, R3, V5, H.

Every promotion first passes the exactness gates (speculative == plain, deterministic replay, the byte-identical
release gate against the current reference).

Phases ran in order until 2026-11-04; within a phase, GPU-bound gate runs (hours) overlap with the engineering of the next item, which
is done on its own branch or worktree so a running measurement never reads a changing tree. Every item ends with its
tests, the Codex red-team, the release gate when native code changed, a ledger entry, a changelog row, a PR and a merge.
Merge eligibility is the disposition of every blocking (P0 / P1) finding, fixed or rejected with evidence; two rounds is
the point to escalate, not a reason to stop. Work may start on an unmerged predecessor, but nothing merges or is claimed
before its predecessors' gates pass, and claims are bound to the merged commit and artifact hashes (run rows record
both). Superseded or failed rows are never deleted: they stay in the tables, labelled superseded, with the reason.
Infeasible cells (an opponent configuration that does not fit or run on the card) are "not comparable", never wins.
Status as of 2026-11-03 (research/x5 merged; its record: `research/x5/PLAN.md`):

| Phase | Items | Exit criterion |
| --- | --- | --- |
| 0 | done 2026-10-27: V1, V2, V3, V7, minimal V5, S1, Q1, the baseline report (W5 / W6 tier rows, ISO1 bits per weight), `docs/GATES.md` | gate, determinism matrix and loader fuzzer in CI; gates frozen; both budgets written; the KV8V multi-row contract decided |
| 1 | done 2026-10-28: Q2 tiers for Qwen3-0.6B (C4 `c4a5` and C6 `all6h6` claimed), S2, S6 lookup, speed matrix single-user and batch cells | C5 / C6 rows in the baseline table; lookup measured and shipped opt-in |
| 2 | done 2026-10-29: R1, P1, P2, R2a, P7, M0 + M0b (Qwen2.5-3B C4 claimed twice; 1.5B better on perplexity and speed, GSM8K D not shown level), roofline reporting (2c below) | native tokenizer token-exact; single-slot OpenAI server, Python reference and `carthage-server`, both passing hardening; serving needs no PyTorch; Qwen2.5-1.5B / 3B rows at ≤ Q4_K_M quality |
| 2b | Track A, part 1: A0 inventory, A1 schemas and A2 oracle for the families already supported, then A3's first cluster (first fix shipped: LongRoPE refused beyond the original context, PR #32) | the generated inventory (transformers 4.56.2, llama.cpp `6050b46`) lists every entry's disposition; every already-supported family passes A2 or is refused at load with the field and value; the first A3 cluster passes A2. The remaining A3 clusters continue in phases 4-5 with the same exit per family |
| 3 | P3, P4, P6, R2b, P8; S5. P3 built for the 7B engine (research/x5: `carthage-server --bpts --bpts-slots N`, exact, with VRAM admission, serve plans and a slot planner); dense P3, P4, P6, R2b, P8 and S5 open | continuous batching in `carthage-server` (deterministic-output, OOM, starvation and tail-latency gates), measured against llama-server and vLLM under load on a workload and pass thresholds (TTFT, inter-token latency, throughput, p95 / p99, errors) preregistered before the first P8 run |
| 4 | V4, Q5, M1 (first four models), M2; L1, L2. L1 done (research/x5: the historical 7B BPTS engine ported, byte-identical artifact, 34.57 vs 12.86 tok/s (x2.69) against llama.cpp's best speculative configuration, its 0.5B draft model, under the same 3,400 MiB cap; served with copy drafts, class-preserving reuse, overlapped prefill) | autoquant tiers and full rows for four more dense models; Qwen2.5-7B on GPU + CPU with a full row against llama.cpp |
| 5 | Q3, Q4, S3, S4, P5; M1 (remaining); A4; L3, L4, L5. L4 in part (research/x5: beyond 4,096 positions with a verified RoPE sidecar; 6,144 / 8,192 / 10,240 measured exact at LO 0; int8 KV for more open) | each research item shipped or closed with a written result; eight models; 8K-32K contexts gated |
| 6 | M3, M4, M5, R3, V5 (full), P7 rerun | `carthage run` from a clean machine, no Python at serving time (conversion included) |
| 7 | H | rows on another GPU generation |

**2c. Roofline reporting (added 2026-10-28):** `build/membw` measures VRAM read / write / copy bandwidth under the
measuring lock (`reports/performance/membw.jsonl`); `tools/roofline.py` turns every single-user decode row of any model
cell into bytes per token (weights read per token + K / V at the mean decode context, from the artifact itself: cbin,
GGUF or HF) and a percentage of the bandwidth ceiling, for Carthage and its opponents alike
(`reports/performance/ROOFLINE.md`). From then on every speed result states its % of ceiling, per workload (fixed prompt
lengths: 128 / 512 / 2,048 / 4,096), never averaged across them. It is a diagnostic, not a decision rule: the bytes are
logical (artifact tensors read per token plus K / V; checked against ncu DRAM bytes on the P06 artifact at context 128:
347.6 MB logical vs 357 MB measured, 2.6% low), the ceiling is the measured read bandwidth (decode is read-dominated),
and a low or high percentage only points where to look; S-track or Q-track work is chosen with profiler evidence
(ncu / nsys: compute, launches, synchronization, CPU work). Bandwidth is re-measured with `build/membw` in the same
session state as the rows it divides (measuring lock, power state recorded; 188.1 GB/s read on 2026-10-28, matching the
historical 188.1).

**Next items in detail (the order inside phases 2-3):**

1. **M0 / M0b close-out:** 3B through `m0.sh`, both models through `m0b.sh` (the tied W8 head, preregistered as amendment
   2026-10-28c, decided at 97.5% intervals per 2026-10-28d), `tier_claims.py`, the result rows in
   `reports/baselines/RESULTS.md` with % of ceiling; the RTN artifacts' rows stay, labelled superseded. Correctness basis
   for the Qwen2 family before A2 exists: the converter's exact Python oracle, the greedy smoke against the fp32
   reference, perplexity within ~3% of fp32; A2 runs on Qwen2 / Qwen3 first, and an A2 discrepancy reopens these rows. If neither recipe meets the set-D rule for a model, the model's C4 tier stays
   unclaimed and the next attempt needs a new held-out GSM8K set (GATES amendment 2026-10-28c).
2. **A0 + A1 + A2 for the families already supported** (Qwen2/3, Llama, Mistral, Gemma 2/3, Phi-3, OLMo-2, Granite):
   the generated inventory, per-family schemas and refusal tests, the HF oracle with stateful paths; this turns the
   existing support into verified support before anything is added. Then A3's first cluster (LayerNorm with bias and
   parallel blocks: Falcon, GPT-J, GPT-NeoX / Pythia, Phi-2, Cohere, CodeGen, Persimmon).
3. **P3 continuous batching** with the imported scheduler rules (section 11b), admission that reserves what each
   running request needs to finish and a measured VRAM margin; **S5** (the 8-row kernel's register redesign; the
   measured dead ends are not retried) on its own branch with its own A/B row, so a load-test change is attributable to
   one of them before the combined run.
4. **P8 serving benchmark:** matched opponent configurations (llama-server at each GGUF tier; vLLM in fp16 and in fp32,
   the latter for issue #54950, with any configuration that does not fit marked not comparable), warm and cold TTFT,
   inter-token latency, p50 / p95 / p99, throughput, errors and OOMs from measurement only (never the predictor).
5. **Calibration before claims that depend on it:** the calibration corpus stays frozen (WikiText-2 train, 128 x 512)
   for every Q5 / M1 claim until a Q3 calibration study, preregistered with its candidates and budget, replaces it by
   amendment.

Uplift log: opportunities found while working are written here with their evidence before they are scheduled.

- 2026-10-28: Qwen2.5-1.5B decode reads ~895 MB per token at 166.9 tok/s (~79% of 188 GB/s); llama.cpp Q4_K_M ~997 MB
  at 98.6 tok/s (~52%). The 1.5B margin (1.69x decode, 4.1x lower TTFT) can pay for precision where it matters (M0b's
  W8 head). Confirmed by `tools/roofline.py`: 79% vs 52%.
- 2026-10-28: calibration data was never varied for any dense model (section 11b): a Q3 screen with instruct-formatted,
  math and code calibration text at the same bytes.
- 2026-10-28 (first `ROOFLINE.md`, 188.1 GB/s): at 512 tokens Carthage's 0.6B rows sit at 65-71% of the ceiling (W8 `w8gh`
  79%, Qwen2.5-1.5B M0 79%), llama.cpp's at 37-45%, vLLM fp16 at 56%. The claimed C4 tier `c4a5` (W5) is the lowest of
  Carthage's (65% vs the default's 71%): W5 / W6 GEMV efficiency is the lead (~9% decode at the default's efficiency),
  to be profiled (ncu per kernel group, as S1) before any kernel work. The 0.6B's overall lower fraction than 1.5B's
  matches the historical per-model floors (0.678 vs 0.786): fixed per-layer cost weighs more on a small model.

## 11. Risks

- **Old priors may not transfer:** every historical number came from older builds; Q2 and M0 re-measure before
  anything is promised.
- **W5 / W6 tiers cost speed roughly in proportion to bytes** (historical: speed tracks bytes within ~1.5 points), so
  C6 may land near 250-260 tok/s at context 128; still ~2x llama.cpp Q8_0 if the lead holds.
- **S2 may not close;** `auto` stays.
- **Calibration gains (Q3) on small models are model-dependent** (act-order helped 0.6B, hurt 1.5B).
- **Continuous batching must not slow single-user decode;** rule 9 checks it.
- **GPU time and disk** are the bottlenecks; the order runs long gates while engineering proceeds, and every M item
  carries a disk budget.

## 11b. Lessons imported from the historical repository (scan of 2026-10-28)

Two read-only scans of `/home/anarchy/Dev/gpu` for what this plan did not yet carry, with the claims checked here where
they concern this repository. Historical numbers come from older builds: starting assumptions to re-measure, never
claims. Each line names the item it feeds.

- **M0 / Q2 (verified here):** Qwen's own Q4_K_M files are not uniform 4-bit: the head is a separate Q6_K
  `output.weight` (1.5B: 191 MB; 3B: 255 MB), the embedding Q4_K, and one Q6_K body tensor per layer. M0 spends its
  bytes the other way (W4 GPTQ head, W8 embedding lookup). The Qwen2.5-1.5B head is unusually sensitive (W8 -> RTN W6
  head +0.38 points of perplexity; W4 GPTQ head +0.75%, RTN W4 +4.5%, `gpu:results/step5/q1w56/finalists_qwen2.5-1.5b.json`,
  `gpu:results/small_models_gptq_v8.txt`): the first candidate after M0 moves bytes from the lookup table to a W6 / W8
  head at the same size. The historical repository never ran GSM8K on the head4 recipe M0 uses.
- **Q3 / Q5:** act-order + MSE hurt both Qwen2.5 sizes (1.5B 2.631% vs 2.454%, 3B 2.239% vs 2.045% dev), helped
  Llama-1B; the GPTQ variant uses static groups, an unweighted symmetric MSE shrink (8 ratios) and damping 0.01
  (`gpu:scripts/gptq_v2.py`): fixable screens. Calibration data was never varied (always WikiText-2 train, 128 x 512, no
  BOS, no chat / math / code) though the models are instruct models judged on GSM8K: an untried lever. Hadamard is a
  per-model choice (helps Qwen3 and Llama, neutral or worse on OLMo-2 and Gemma-3). Vendor GPTQ-Int4 checkpoints are worse
  than Q4_K_M (3B 8.55 vs 8.38) and are never an input recipe.
- **M1 sizing:** Gemma-2-2B GPTQ W4 + W8 v / down 13.65 vs Q4_K_M 12.02 (+13.6%: GPTQ alone does not close it);
  Gemma-3-1B probably needs fp32 accumulation (best 31.41 with bf16 calibration vs Q4_K_M 30.03, which sits below fp32
  30.38: compare against fp32); OLMo-2-1B fails even with W8 v (13.76 vs 13.68) with down sensitivity spread evenly;
  Granite-3.3-2B passes with streaming GPTQ (8.216 vs 8.286); Phi-3.5-mini needs GPTQ for fused qkv / gate_up first (RTN
  6.601 vs 6.547); Llama-3.2-1B C5 parity costs more bytes than Q5_K_M; SmolLM2-360M and Qwen2.5-0.5B have no prior
  GPTQ recipe. Llama-3.2-1B prompts failed `gsm8k_eval`'s token round-trip check there (`tools/gsm8k_eval.py:181` has
  the same check here). Sources: `gpu:results/gptq_families.{log,txt}`, `gpu:results/olmo2_quality.txt`,
  `gpu:results/phi_quality.txt`, `gpu:results/step5/PREREG_Q1W56.md`.
- **Track A traps:** streaming GPTQ reuses layer 0's mask and rotary arguments (exact only while the calibration length
  is at most the smallest sliding window, 512 on Gemma-3, `scripts/gptq_dense.py:131-135` here too); **LongRoPE picks
  the long or short factors once from `max_len` (`runtime/engine.py:125`, verified) while HF switches by sequence
  length, and the converter's default `--max-len` 8192 exceeds Phi-3.5's 4,096: a Phi-3.5 artifact built today would
  diverge from HF on short prompts - the first A item fixes or refuses it**; embedding scales are rounded to fp16 on the
  device where HF rounds to the model dtype; activation-outlier problems (Gemma's fp16 range, MiniCPM3's max/rms 45
  channel) appear only on real weights, so A4 keeps a per-family activation check; GGUF files differ in tied heads and
  RoPE metadata (Qwen2.5-1.5B untied Q6_K output, Llama-3.2-1B tied with `rope_freqs`), so comparisons state the
  opponent's head precision.
- **P3 / P8:** vLLM's collapsed batch rows on this card match vLLM issue #54950 (`--dtype half` on GPUs without tensor
  cores; fp32 reported up to 9x faster): run `--dtype float32` at batch >= 2 before vLLM appears in any P8 comparison.
  Historical slot trade-off: 1.5B peaked at 4 slots (232 tok/s); 8 slots fit but added 14% throughput and doubled p99.
  Scheduler details: prefill chunks never below 64 tokens; a new request takes the free slot with the longest cached
  prefix (LRU ties); cancelled queued clients do not count toward 429; FIFO per model. The serving predictor
  under-predicted TTFT p50 by up to 47% (queueing behind prefills not modelled) and once picked a configuration that
  ran out of memory: never trust its TTFT, check VRAM first. GPU-only paths: per-pass CV 0.39%, p95 / p50 1.007; paths
  with CPU work 1.115 (`gpu:results/closure/p95/P1_CLOSURE.md`). TensorRT-LLM's GuaranteedNoEvict admission (reserve
  what each running request needs to finish) is the prior art for P3. Sources: `gpu:BENCHMARK_RESULTS.md:309-322`,
  `gpu:serve/scheduler.py`, `gpu:results/closure/final/FINAL_CERT_RESULT.md`, `gpu:docs/research/REVIEW_TENSORRT_LLM_2026-10-11.md`.
- **S5:** the 8-row GEMV is register / occupancy bound (103 registers, 2 blocks per SM); won: explicit shared / global
  loads (+2.98%), compile-time full tiles (+17.4% at 8 rows); lost: hoisting weight loads into registers (0.947x / 0.812x),
  launch bounds of 3 blocks (0.670x), 4 partial dp4a sums, one column per block, 4-column default, MM6 / MM12 templates,
  register-capped 16-row kernels. Model: `T = max(T_mem, instructions / R_s)`, R_s ~45 G instr/s (4 / 8 rows), ~32
  (16); memory bound up to ~4 rows. Small GEMVs cost ~1.84 us + bytes / 176 GB/s. Sources: `gpu:docs/MASTER_PLAN.md:962-997`,
  `gpu:results/step5/PREREG_GV0.md`.
- **Roofline:** historical per-model fractions of the bandwidth floor: 0.6B 0.678, Llama-1B 0.821, Qwen2.5-1.5B 0.786,
  Granite-2B 0.819, Qwen2.5-3B 0.815, 7B 0.702 (`gpu:results/step5/PREREG_BW1.md`, `PREREG_RF1.md`); compared with
  `tools/roofline.py` here.
- **Track L:** the CPU residual is RAM bound only at one row (13.9 GB/s at 1 row, 6.1 at 5, 2.1 at 12); batched drafting
  gave 44.6 tok/s for 8 users (1.86x one user) but 6.2 tok/s each with 0.3-0.9 s worst gaps; a second row is nearly
  free. ~80 CPU-GPU handoffs per 7B pass at ~58 us each; `cuStreamWaitValue32` hung here, a GPU kernel spinning on a host
  flag works (wait on `== v`, never release early, mind the display watchdog). Cold disk reads ~1.0-1.25 GB/s; load-path
  benchmarks use real plane bits (a constant fill made one conversion look 5.5x faster). Split-head decode attention
  improves with context (x0.93 at 576, x0.907 at 1,024, x0.886 at 2,048): an L4 lever. Sources: `gpu:docs/phase2/BOTTLENECKS.md`,
  `gpu:results/step5/PREREG_MT2.md`, `PREREG_HG1.md`, `PREREG_U06H.md`.
- **From TokenSpeed** (`github.com/lightseekorg/tokenspeed`, MIT, read at `db8c298` on 2026-10-28; a datacenter engine for
  Hopper / Blackwell with no sm_75 code, so ideas only, no numbers transfer; its headline throughput figures have no
  reproducible evidence in the repository):
  - P3 from day one: stop conditions applied on the GPU, cutting the accepted width at EOS / stop ids / the token
    budget before the KV frontier advances. Its documented bug: with speculation the host stopped at the stop token
    while the GPU advanced by the full accepted length, so prefix-cache entries no longer matched their keys.
  - Plain decode as the width-1 case of speculative verification, and greedy as `top_k = 1`: one captured path serves
    lookup speculation and batching.
  - Sampling noise keyed by (seed, absolute position), never by batch row: results do not depend on batch order, slot
    reuse, prefix hits, chunking or graph replay.
  - Per-chunk KV admission and the batch order (prefills that complete their prompt, then at most one incomplete
    prefill, then decodes).
  - An overlap schedule, depth 1, in `carthage-server`: the host plans step k + 1 while step k runs, a finished request
    gets one discarded step, and correctness never depends on the depth.
  - A forced-preemption test mode whose oracle is "output unchanged".
  - P4: a prefix cache that resumes at any token (chained page hashes plus partial-page "tails" published at prompt end,
    finish or preemption); the last prompt token always recomputed; a cache hit capped where prompt logprobs are asked.
  - Preemption as a byte copy of the KV pages to host, never a re-prefill.
  - Bucketed prefill CUDA graphs for short prompts and prefix-hit suffixes, only if nsys shows launch gaps in prefill.
  - A simulated acceptance length for speculation benchmarks (the verify cost is paid, the accepted prefix forced).
- **Measurement hygiene:** `docs/MACHINE_CONFIG.md` (added; the measuring lock cited it but it was missing): thermal caps
  while the GPU works, sustained runs for CPU-heavy claims, a VRAM margin below the cap.

## Changelog (append-only)

| Date | Change | Source |
| --- | --- | --- |
| 2026-10-26 | Plan written after the llama.cpp / vLLM baseline comparison | this session |
| 2026-10-26 | Revised with the read-only review of the historical tree (serving, quantization, kernels, models, tests, plans) | six review agents; `reports/imported/gpu-deea3db/` |
| 2026-10-26 | Rule 10 (Codex red-team after every step) added at the user's direction | user |
| 2026-10-26 | 24 Codex plan amendments applied: speed matrix and quality thresholds in section 0, frozen gates (`docs/GATES.md`), M5 one-command build, P3 handle / ownership / admission / fairness / RNG rules, P7 as a reusable gate, V3 and minimal V5 moved to phase 0, S6 stays opt-in, M4 imports non-tier, statistics (MDE, pooled rerun, UNRESOLVED = FAIL), opponent pinning, prefix-cache key and isolation, adversarial tokenizer tests, feature matrix, SM-range portability, format versioning, auth by default, capped Q3 budget, this changelog, rollback | `codex-review --plan` |
| 2026-10-26 | Whole-codebase red-team done (two rounds; `reports/redteam/2026-10-26.md`). Carried into V3: the legacy `carthage_dp4a` / `carthage_qlinear` binding checks round 2 left open (device-side index ranges, device equality, overlapping views, zero head dim, int64 products) | `codex-review --audit`, `--range` |
| 2026-10-26 | Baseline results (`reports/baselines/RESULTS.md`): no tier claim met under GATES section 3. At 500 GSM8K items the paired CI is about ±4 points, so the −3 lower-bound rule is unresolved for level engines; Q2 needs a larger preregistered GSM8K set to decide tiers. r52d `all5h6` (+1.13% ppl, +5.2 GSM8K vs default, 1.7x llama.cpp Q5_K_M) is the lead quality-tier candidate | baseline campaign |
| 2026-10-26 | V2 KV8V multi-row contract decided and implemented: DT1R makes INT8-cache decode rows bit-identical across row count, batch composition and order (`reports/determinism/2026-10-26-dt1r.md`); KV8V batched decode +18-38% at 2K-4K context; G4 passes. The remaining V2 axes (separate processes, thread counts, staggered joins) stay open | `detcheck`, `longctx_gate` |
| 2026-10-26 | V3 started: loader mutation fuzzer (`tests/test_loader_fuzz.py`, ~250 cases, in `make test`) and `docs/FORMAT.md`. The fuzzer found no crash, hang or memory fault; it found 32 silently accepted corruptions (tensor dtype / shape unchecked, overlapping tensors), now refused. Open: payload checksum, `requires` feature list, golden files | fuzzer, Codex |
| 2026-10-27 | V3 closed: optional `blob_sha256` payload checksum (`carthage-native verify`, `tools/cbin_checksum.py`; every writer seals its output), `requires` list (any entry refused by name by a format-1 reader), golden file `tests/golden/v1/qwen3-tiny.cbin` with recorded reader outputs and a byte-exact writer rebuild (`tests/test_format_golden.py`, in `make test`). Existing artifacts carry no checksum and are reported unverified, not rejected (their SHA-256 values are cited by earlier reports). The legacy `carthage_dp4a` / `carthage_qlinear` binding checks carried into V3 on 2026-10-26 were not done here and move to V7 | `docs/FORMAT.md`, `reports/redteam/2026-10-27.md` |
| 2026-10-27 | V2 closed: `carthage-native detjoin` (staggered joins and an early leave vs each user alone, greedy tokens and fp32 logits) and `tools/determinism_matrix.py` (separate processes: restart, max_len 2,304 -> 4,096, OMP threads 1, unbound threads; per FP16 / KV8V / KV8 cache). Every axis class A except the prefill chunk path (class B, reproduces itself) | `reports/determinism/2026-10-27-matrix.md` |
| 2026-10-27 | V1 closed: `tools/release_gate.py` (freeze a commit's binaries as release r1, manifest committed in `reports/release/`; `check` = 28 byte-identical outputs across default / recommended FP16 / KV8V / KV8 incl. detcheck, detgen, detjoin, llscore, 4K tfscore and the golden model, SASS hash of every kernel, Compute Sanitizer memcheck / initcheck / racecheck / synccheck); `bench/baselines/run.py` refuses to time a Carthage build not byte-identical to a gated one. Positive control PASS (`check-r1-1215986dda78.json`); negative control (RMSNorm eps x1.001) FAIL with 20 of 28 outputs and 145 kernels per binary differing (`check-r1-92d9e5db65ce.json`; the golden model's 8 outputs do not move under that perturbation). racecheck on a 2,048-token prefill exceeds 2 h: racecheck / synccheck use 256 tokens | `reports/release/`, `reports/redteam/2026-10-27.md` |
| 2026-10-27 | V7 closed: `docs/COVERAGE_MAP.md` (guarantee x test, open gaps listed); `tools/run_suite.py` (one pytest process per file) and `scripts/pre-commit` (fast tests, no GPU visible); `make sanitize`; `make test` files fail instead of skip on missing inputs; newly in `make test`: PA1 reference (0 / 432 differ), the GEMV setting sweep that `test_gemv_ref.cu` cited but did not exist (it found the test binary running TRI1 / TRI2 cases under `CARTHAGE_GEMV=4`, which the launcher refuses by design: test fixed, no engine change), dense tiny Llama / Llama-bias native = Python oracle bit-exactly at W4 / W8; the legacy binding checks (devices, sizes, int ranges, overlaps; opt-in `CARTHAGE_CHECK_INDICES`). Full suite: 49 files, all passing after registering the new knob and rebuilding (the first run's 3 failing files: the unregistered knob and a library stale after a Makefile edit) | `reports/redteam/2026-10-27.md` |
| 2026-10-27 | Minimal V5 closed: `tools/soak.py` (environment fingerprint; 600 s steady-state run on a gated build with per-generation and 1 s VRAM telemetry; thresholds committed before the run). P06 run: 1,116 generations, 333.5 tok/s median, last / first fifth 0.9988 (CI upper 0.9993 >= 0.97), session VRAM flat at 672 MiB, no throttling: PASS | `reports/soak/2026-10-27-p06.md` |
| 2026-10-27 | S1 closed: `tools/launch_histogram.py` (V6 port: nsys timeline + ncu DRAM bytes per launch of a gated build, decode steps split at the embedding launch) and `tools/time_budget.py`. P06 recommended config: B 1 / 128 = 2,734 us/step (366 tok/s, 71% of 188 GB/s, host gaps 2.7%), o / down the least efficient fused GEMV (64%); B > 1 GEMVs fall to 25-43% DRAM (S5); attention 49-79% of busy time at >= 1K with B >= 4, already 73-92% DRAM (S3: bytes, not kernels); B 16 x 4K out of memory | `reports/performance/S1_TIME_BUDGET.md` |
| 2026-10-27 | Static analysis added at the user's direction (zero warnings, zero analyzer issues is a standing rule): `make lint` (ruff F / E9 / bugbear / pylint errors; pyright basic with errors and warnings at zero (510 fixed, the baseline deleted; four tools crashed on a changed signature, six asserts consumed input under `python -O`, four tools that could not run here removed); an AST rule against side-effecting asserts; `-Wall -Wextra -Wshadow=local -Werror` on every host and nvcc compile; clang-tidy + cppcheck on every tracked host `.cpp` (incl. the PyTorch bindings) via a Bear-recorded `compile_commands.json`; ASan + UBSan CPU tests), run by `make test` and the pre-commit hook | `reports/redteam/2026-10-27.md`, `README.md` |
| 2026-10-27 | Q1 closed: `tools/cbin_sim.py` (the artifact's own weights in a PyTorch emulation of the engine; validated at -0.010% vs native `llscore`, limit 0.5%). P06 loses +5.10% perplexity to fp16 (49.7 mnats / token): LM head 22.8%, down 21.3%, up 21.1%, o / k 9.7% each, gate / v ~7%, q 5.9%, activations 2.4%, embedding 0.6%; the 13 g128 gate / up layers 15.7%, the 13 W4 V layers 3.9%. `dequantize_weight` now refuses W5 / W6 (it read them as W8 bytes) | `reports/quality/Q1_ERROR_BUDGET.md` |
| 2026-10-27 | Baseline report finished: ISO1 bits per weight (`tools/bpw.py`, one definition for `.cbin` and GGUF: the default streams 4.47 bpw per decode step vs Q4_K_M's 5.24, measured from Qwen's file, not the nominal ~4.85) and the W5 / W6 tiers' batch and long-context cells (`bench/baselines/tiers_cells.sh`; every tier ahead of every llama.cpp cell). Phase 0's items are done; its exit criterion's "in CI" is met by `make test` + the pre-commit hook, not a CI runner (no GPU runner exists) | `reports/baselines/RESULTS.md` |
| 2026-10-27 | S6 closed: prompt lookup shipped opt-in per request through the C ABI (`cdense_set_lookup`, `NativeDense.stream(lookup=-8)`), exact (token-identical to plain greedy, tested at stops, budgets and the context limit). P06: quote 2.19x, code edit 2.03-2.09x, JSON 1.25x, summarise 1.10x, chat 0.99x; TTFT unchanged | `reports/speculation/S6_RESULT.md` |
| 2026-10-27 | Q2 tier gate decided on GSM8K set D (619 preregistered items, `bench/baselines/gsm8k_d.sh`, `tier_claims.py`): **C6-class `all6h6` is claimed at or below llama.cpp Q5_K_M** (Δ NLL −0.0125 [−0.0208, −0.0045], Δ GSM8K +1.1 [−2.1, +4.4]) at 1.6x its decode and 4.5x lower TTFT. Not claimed: default / down6 vs Q4_K_M (GSM8K met, perplexity level but not shown below), all5h6 vs Q5_K_M (perplexity met, GSM8K lower CI −3.7), v6d6k6h6 vs Q5_K_M, all6h6 vs Q8_0 (perplexity +0.015 nats worse). Next in Q2: rebuild C4 / C5 / an all-W8 tier on Q1's error budget | `reports/baselines/RESULTS.md` |
| 2026-10-27 | Perplexity measurement defect fixed (GATES amendment 2026-10-27b): the llama.cpp per-token NLL from the KL-base file is clipped at 16 nats and ran ~8.5 mnats low (F16 GGUF −0.82% vs fp32 through it, +0.04% through llama-perplexity's own estimate); tier comparisons now use llama-perplexity's unclipped per-chunk NLL, both columns reported. `all6h6` vs Q5_K_M stays claimed; `down6` vs Q4_K_M flips to **provisional** pending the preregistered WikiText-2 validation check; `all6h6` vs Q8_0 narrows to +0.006 nats, still worse | `reports/baselines/RESULTS.md` |
| 2026-10-27 | Held-out check of amendment 2026-10-27b (WikiText-2 validation, cell `qwen3-0.6b-wt2val`, preregistered by SHA-256 before any run): `down6` vs Q4_K_M misses (Δ NLL −0.0023 [−0.0149, +0.0093]) and stays not claimed; `all6h6` vs Q5_K_M's lead holds (−0.0243 [−0.0313, −0.0172]); `all6h6` vs Q8_0 +0.0043, still worse. Claimed tiers: `all6h6` vs Q5_K_M only | `reports/baselines/RESULTS.md` |
| 2026-10-28 | Q2 Q8_0-class candidate `w8gh` (all W8 g128 + Hadamard, 8.125 bpw vs Q8_0's 8.50; layer 2's down and the tied head GPTQ-calibrated: `tools/patch_w8_cbin.py`, symmetric W8 in `scripts/gptq_v2.py`). Layer 2's down projection (Qwen3's attention-sink activation) held all of round-to-nearest W8's loss. Perplexity −0.03% vs fp32, at or below Q8_0 on test and held-out text; GSM8K D −1.1 [−3.6, +1.3] misses the −3.0 rule: **not claimed**. 1.84x Q8_0's decode, 4.8x lower TTFT | `reports/baselines/RESULTS.md` |
| 2026-10-28 | Order changed at the user's direction: serving without PyTorch moves from Phase 6 to Phases 2-3. R1 (native tokenizer and templates) is Phase 2's first item; R2 splits into R2a (single-slot `carthage-server`, Phase 2, beside the Python reference server) and R2b (on P3's scheduler, Phase 3). The inference binary and `libcarthage_dense.so` already link no PyTorch or Python; offline tools (GPTQ, simulator, reference engine) stay in Python, and the PyTorch-free converter (M3) stays in Phase 6 | `docs/ROADMAP.md` section 10 |
| 2026-10-28 | Q2 **C4 claimed: `c4a5` at or below llama.cpp Q4_K_M** (GATES amendment 2026-10-28, recipe preregistered before the artifact; held-out text required): every layer W5 g64 act-order + MSE GPTQ with the default's W4 g256 head, 5.14 matmul bpw vs Q4_K_M's 5.24. Δ NLL −0.027 [−0.039, −0.015] test, −0.021 [−0.032, −0.009] held-out, GSM8K D **+4.7 [+1.0, +8.4]**; 1.79x Q4_K_M's decode at 512 (271.6 vs 152.1 tok/s), 4.6x lower TTFT. `cbin_sim` reads W5 / W6; `run.py` attributes engine processes shorter than its 1 s GPU poll | `reports/baselines/RESULTS.md` |
| 2026-10-28 | Track L added at the user's direction: large dense models on GPU + CPU (L1 port of the historical 7B BPTS engine, 24.16 vs 10.56 tok/s against llama.cpp there, with its kept features only) and contexts beyond 4,096 (L4: re-converted RoPE tables, int8 per-channel K via S3, split-context attention; L5 host KV priced first). L1 / L2 in Phase 4, L3-L5 in Phase 5; the dead ends found there are listed so they are not repeated | `docs/ROADMAP.md` section 8b |
| 2026-10-28 | Speed matrix single-user and batch cells complete for the claimed tiers (`bench/baselines/speed_matrix.sh`): 128-token prompts (`w128`), sampled decode at 512 (`w1s`, T 0.7 / top-p 0.9; Carthage through the C library, `adapter_carthage_lib`), TTFT at 128 / 512 / 2,048 / 4,096, Q5_K_M / Q8_0 batches. Every cell a WIN: `c4a5` vs Q4_K_M 1.77-2.01x decode, 1.90x sampled, 2.7-3.2x batched, TTFT 3.7-12.5x lower; `all6h6` vs Q5_K_M 1.58-1.87x, 1.73x sampled. Under-load cells (P8) open, so "faster" is not claimed yet. CPU sampler made draw-identical and faster (parallel exp terms, sorted head): sampled decode x1.20-1.26; release gate PASS | `reports/baselines/RESULTS.md` |
| 2026-10-28 | S2 closed: KV8V's short-context loss located (DT1 +0.48 us, a +0.48 us graph gap before it and +0.48 us on the following o-proj per layer, KV8 writer +0.8 us on W4-V layers); the only fix found (prefer-L1) changes DT1's part count and loses at long context, so `CARTHAGE_KV8V=auto` stays. Kept: CS2, a per-kernel shared-carveout preference on the one-row decode kernels (decode x1.005 at 128 / 512, prefill neutral, byte-identical, release gate PASS). Phase 1 complete | `reports/CLAUDE_DECODE_PROFILE.md` 4.15 |
| 2026-10-28 | R1 part 1: native byte-level BPE tokenizer (`native/tokenizer.h`, header-only; `build/tokenize` driver), token for token with HF `tokenizers` 0.22 on Qwen3, Qwen2.5, Llama-3 and OLMo-2: WikiText-2 / source / chat corpora, every code point in context, 6,000 adversarial strings, 100K-character pieces, added-token flags on mutated files; decode of arbitrary ids identical; any configuration not implemented exactly is refused at load. Unicode data measured on the reference (categories 16.0.0, NFC 15.0.0; `tools/gen_unicode_tables.py`). Encode 1.9x HF's speed on WikiText-2 test. Next in R1: chat templates, then the C ABI | `tests/test_tokenizer_native.py` |
| 2026-10-28 | R1 part 2: native chat templates (`native/chat_template.h`, `build/chat_template` driver): the Jinja subset HF templates use, character for character with transformers' apply_chat_template (jinja2 3.1.6, trim_blocks / lstrip_blocks, its tojson / raise_exception / strftime_now), including jinja2's frame scoping and whitespace rules; Qwen3, Qwen2.5, Llama-3.2 and OLMo-2 templates over 1,600 conversations and 164,000 random templates identical; anything else refused. `native/json.h` keeps key order, exact integers and surrogate pairs. Next in R1: tokenizer + templates in the C ABI | `tests/test_chat_template_native.py` |
| 2026-10-28 | R1 part 3: the tokenizer and chat templates in the C ABI (`ctok_*`, ABI 7, `native/capi_tokenizer.cpp`, in `libcarthage_dense.so`) and `runtime/native_tokenizer.py`: encode / decode / token bytes / apply_chat_template equal transformers' AutoTokenizer on Qwen3, Qwen2.5, Llama-3.2 and OLMo-2 (decode clean-up as the config sets it). Serving no longer needs transformers, tokenizers or jinja2; release gate PASS (kernels unchanged). R1 complete; next P1 (server) on it | `tests/test_native_tokenizer.py` |
| 2026-10-28 | P1: single-slot OpenAI-compatible server on the native engine and tokenizer (`serving/app.py`, `tools/serve.py`; no PyTorch / transformers / jinja2 at serving time): /v1/chat/completions and /v1/completions with SSE, /v1/models, /healthz, Prometheus /metrics; key required unless --insecure-local on a resolved loopback address (0600 key file); bounded bodies, per-client rate limit (bounded state), trusted-proxy-only X-Forwarded-For, admission (1 + max_queue) before tokenizing and before any 200, disconnect and slow-reader stops; unsupported options and message fields refused, never ignored. Served greedy text equals the engine's own (GPU end-to-end test). Labelled experimental-local until P7. Codex: two rounds, 20 findings fixed, 2 rejected | `tests/test_serve.py`, `tests/test_serve_gpu.py` |
| 2026-10-28 | P2: sampling parity. `native/sampling.h` extended sampler (logit bias, repetition / presence / frequency penalties, temperature, top_k, top_p, min_p in a documented order; raw logprobs) through `cdense_stream_ex` (ABI 8) and `NativeDense.stream_ex`; the certified temperature / top_p path is unchanged and still used when nothing else is asked. Server: those options, logprobs (chat and completions formats, streamed too), n up to 8, generation_config defaults. Distribution verified by chi-square on 8 option combinations; greedy through the new path equals the certified stream; top_k 20 sampling at 229 vs 241 tok/s; release gate PASS | `native/test_sampling.cpp`, `tests/test_serve.py` |
| 2026-10-28 | R2a: `carthage-server` (`native/server_main.cpp`), the single-slot OpenAI-compatible server without Python: the same endpoints, validation, refusals, admission, auth, limits and response formats as `serving/app.py` on the same C ABI; 82 differential tests against the Python server agree (also under ASan / UBSan); on the GPU its greedy text equals the engine's and seeded sampling reproduces. Serving needs neither Python nor PyTorch. Built by `make native`. Also: native/json.h strict RFC 8259 (plus Python's NaN / Infinity) and a quadratic-load fix; the Python server in pydantic strict mode. Next in Phase 2: P7 hardening on both servers, then M0 | `tests/test_server_native.py` |
| 2026-10-28 | P7 (single-slot): `tools/hardening_gate.py`, a reusable hardening gate run against both servers on the real engine (and carthage-server on the fake engine): auth (no key, wrong / derived / Basic keys refused), 3,000 certainly invalid requests (4xx with an OpenAI error, never 5xx), body / header / whitespace-header / header-count limits, 32 simultaneous requests (200 / 429 + Retry-After only), dropped clients stop generating, 40 slowloris connections, a stalled reader of a megabyte stream, survival. All PASS (`reports/hardening/`). Fixed on the way: oversized headers taken by the Python server (raw 16 KiB head now bounded before parsing, `serving/http_head.py`), and a 500 on both servers for `repetition_penalty` beyond float range (now [0.01, 100]); in the test suite, order-dependent failures from typing's Union cache (request unions now PEP 604) and leaked CARTHAGE_* flags (conftest restores the environment per test and per module). Both servers lose the experimental-local label for single-slot serving; P7 reruns after P3 / P6, P5 and R2b. Codex: two rounds, 18 findings fixed | `tests/test_hardening_gate.py`, `tests/test_serve.py` |
| 2026-10-28 | P7 hardening gate merged (PR #31); Track A decided at the user's direction (section 7b, two Codex plan rounds, 25 findings folded in); `docs/MACHINE_CONFIG.md`; section 11b: lessons from two read-only scans of the historical repository (46 items, verified where they concern this repository) and from TokenSpeed | `reports/redteam/2026-10-28.md` |
| 2026-10-28 | Track A first items merged: LongRoPE refused beyond the original context (PR #32: a Phi-3.5 artifact built with the default `--max-len` diverged from HF on short prompts), A0 inventory (PR #33: 51 dense transformers types, 9 certified, 2 IR path, 40 refused and proven refused; 48 dense llama.cpp architectures; 40 llama.cpp entries still unclassified), A2 structural oracle (PR #34: W8-exact fixtures, 11 certified fixtures pass full / chunked / decode within 2x transformers' own fp16 floor, 11 planted wiring bugs detected) | `tests/test_arch_inventory.py`, `tests/test_a2_structural.py` |
| 2026-10-29 | M0 / M0b closed (GATES amendments 2026-10-28b / c / d, preregistered; Bonferroni-split 97.5% for the second candidate): **Qwen2.5-3B C4 claimed** by both `carthage-m0` (ΔNLL −0.0131 test / −0.0036 held-out, GSM8K D +3.1 [−0.3, +6.6], 1.50x llama.cpp's decode, 4.8x lower TTFT) and `carthage-m0h8` (tied W8 head; −0.0185 / −0.0137, D +2.4 [−1.8, +6.6], file 10% smaller than Q4_K_M, 1.40x decode). Qwen2.5-1.5B not claimed: perplexity clearly better (−0.0282 / −0.0356) and 1.54-1.69x decode, GSM8K D −2.1 / +0.6 with lower bounds −6.1 / −3.7. Qwen's Q4_K_M keeps a Q6_K head (verified); the W8 head recovered most of the 1.5B GSM8K gap. Roofline tooling (`build/membw` 188.1 GB/s, `tools/roofline.py`): Carthage 65-83% of the bandwidth ceiling, llama.cpp 37-60%; the 1.5B M0b reads the same bytes per token as Q4_K_M and decodes 1.54x faster. Process: two lock-race refusals (no measurement lost; the race fixed in every run script) | `reports/baselines/RESULTS.md`, `reports/performance/ROOFLINE.md` |
| 2026-10-29 | A1 tensor schema: the loader's consumption audit refuses any checkpoint tensor it never reads (an unknown tensor used to load silently) and names missing ones; exceptions only the per-layer `rotary_emb.inv_freq` buffers and a tied model's stored head copy, as transformers. Also: MiniCPM3 LongRoPE follows its own remote implementation again (a regression from PR #32 the full suite caught, fixed in PR #35) | `tests/test_tensor_schema.py` |
| 2026-10-29 | A3 first family: **GPT-NeoX (Pythia) runs natively**. IR convention pinned to the transformers source; LayerNorm-with-bias and exact-GELU kernels shared by the oracle and the native runtime (row-count invariant); a partial-rotary cache writer kept separate so full-width kernels stay byte-identical; `neox_layer` mirroring the oracle. transformers ~ oracle (A2, planted bugs detected; GELU checked on every fp16 value), oracle == native bit-exact (fixtures and real Pythia-410M), real W8 perplexity x1.010 of fp32. The IR's ungated FFN lacked its activation (fixed). Release gate: 4 new kernels, none changed, check PASS. Next in A3: the parallel-block / LayerNorm cluster's other members (Phi-2, Falcon, GPT-J interleaved partial RoPE, Cohere, CodeGen, Persimmon) | `tests/test_native_neox.py`, `tests/test_neox_kernels.py` |
| 2026-10-29 | A3 second family: **StableLM (sequential) runs natively** - LayerNorm with bias, partial rotary, q/k/v bias, gated SiLU MLP, GQA; parallel (shared norm) and qk_layernorm refused. Discovery made convention-driven. A2 pass with planted bugs detected; native == oracle bit-exact (fixtures, real StableLM-2-1.6B); real W8 perplexity x1.011 of fp32. Round-to-nearest W4 loses ~45% on both new families: GPTQ for them is M1 work | `tests/test_native_neox.py`, `tests/test_a2_structural.py` |
| 2026-10-29 | Track A family plan written as A5: the 38 refused dense types grouped into five clusters (LayerNorm / parallel, Llama variants, absolute positions, ALiBi, one-by-one) with the feature each needs, the real checkpoint where one fits, the order against phases 2b-5, and the standing exceptions (bitnet, remote code). |
| 2026-11-03 | **research/x5 merged** (85+ commits; record `research/x5/PLAN.md`, every result labelled measured / calculated). Kept, all exact: dense 1.5B / 3B - suffix proposer (opt-in; code edit x4.21 over plain), predicted output (OpenAI `prediction`, both servers), H03 idle-time re-prefill (`--reuse 64 --warm`; next-turn TTFT 7.3x / 19.5x lower than llama.cpp's warm turn), PF-T64 tiles (default on, bit-identical on 0.6B / 1.5B / 3B / 7B); 7B - L1 port, hybrid copy drafts (default KC3; code edit x1.92), class-preserving reuse, overlapped prefill copies, served agent loop x3.01 llama.cpp on identical requests, P3 continuous batching (opt-in; 41.8 vs 21.3 tok/s llama.cpp -np 4 at 1 req/s), L4 long context (x3.6 decode at 5,900 tokens), GER streamed layers bit-identical to the default path; serving - VRAM admission and a default cap (fails closed without one: `--vram-cap-mib N`, or 0 to opt out), serve plans validated at launch, draft-graph memory bounded by the cap with an exact fallback, VRAM pressure handled explicitly. About 25 ideas closed by measurement (listed in the plan). Fair 7B row: x2.69 decode, x4.1 lower TTFT, against llama.cpp with its 0.5B draft model (A B B A, same cap; its speculative output differs from its own greedy output from draft-max 4). The other 7B ratios above are against llama.cpp without a draft model. Full suite on 53d008a: 1,216 passed, 0 failed, 6 skipped; release gate r1 with Compute Sanitizer PASS; EC1 v1 validated. Tested on one GTX 1650 / driver only | `research/x5/PLAN.md` |
| 2026-11-03 | **N1 merged** (PR #41, 3c10440): dense Qwen2.5-1.5B / 3B at their native 32K context (a verified RoPE sidecar, PA2 for any GQA ratio), long-context gates (needle, long-document NLL, speculative == plain at 16K / 32K); decode still lost to llama.cpp from 16K (3B) / 32K (1.5B) | `research/n1/PLAN.md` |
| 2026-11-03 | **N5 audit and its fix batch merged** (PR #42, 115c333): the dispatch table (`research/n5/dispatch.json`, every kernel-selection condition with its numerics class and anchors, tested), the quality model, the issue register `research/n5/FIXES.md`; fixes B1-B4, C1-C3, E1-E9, A11 | `research/n5/` |
| 2026-11-04 | A1 / A2: fp16 DT1 / DT1R wired opt-in (`CARTHAGE_DT1F`); decode x1.92 / x1.96 at 32K (81.2 / 47.6 tok/s, now 1.83x / 1.55x llama.cpp), all six speed predictions within 4%, long-context NLL and needle gates pass | `research/n5/results/q13`, FIXES A1 |
| 2026-11-04 | Audit of every plan document (three read-only sweeps): 114 untracked items registered (FIXES G1-G114); the master order written (FIXES Order) and red-teamed (Codex: `research/n5/results/codex_order_review.txt`); rules added: decisions by evidence, one algorithm one implementation, hierarchical tracing, parameters derived or measured, runs combined, one active branch (CLAUDE.md) | FIXES G, CLAUDE.md |
| 2026-11-04 | Correction to the 2026-10-28 Track A row: the current inventory counts 9 certified, 4 IR path, 38 refused dense types (A5); "ir-path" means Python-path membership only (FIXES G64) | `docs/ARCHITECTURES.md` |
| 2026-11-04 | Queue 14: every fix tested, the decode model confirmed (non-attention time constant per model; held-out contexts predicted within 1%); the 85-90% bandwidth floor added to section 0 (criterion 7) and Track S; Codex branch review (13 + 2 findings, 13 accepted) | `research/n5/results/q14`, `codex_branch_review.md`, FIXES D5 / D8 / D12 |
| 2026-11-04 | Queue 15, the merge validation of research/n6-dt1 at 428fa61: fail-fast 272 passed, release gate r1 PASS, full suite 1480 passed / 0 failed, EC1 v1 VALIDATED, queue 14's predictions 48 / 48. The stage-2 speed cells: 10 / 12 predictions hold; DT1F loses ~7.5 us per layer at short context on both models (the 1.5B -3.7% at w128), so the default flip waits for the adaptive DT1 (FIXES D13 -> A14); new rows D13-D15, A14, E23, E24, G145, H21 | `research/n5/results/q15/` |
| 2026-11-04 | Queues 16-18 on research/n6-model: the model campaign (16: the long decode fit within ~1% held out, TTFT noise floor 0.04-0.2%; cost-model fixes E23), A14 step 1 (17: the DT1 group split, 7,968 cases bitwise equal) and step 2 with the stage-2 gate set (18, 7623ab3): exactness 0 failures, release gate r1 PASS, DT1F / default 0.992-1.013 at short context and x1.05-1.31 at 2k-8k, short-class NLL and GSM8K C within their CIs (+0.0 pts), full suite 1495 passed, predictions 21 / 21. The flip waits for r2's decodebench (G44); new rows D16-D18, E24-E27, G145-G151, H22 (G147-G151 from a review of FreeToken) | `research/n5/results/q16/`, `q17/`, `q18/` |
| 2026-11-05 | Queues 19-20 on research/n6-model, the DT1F default flip (release r2): CARTHAGE_DT1F unset = auto (on for the Qwen2.5 1.5B / 3B on the GTX 1650, kDt1fShort); rollback drill byte-identical to 7623ab3; Compute Sanitizer clean on the shipped path; release gate r1 --sanitize PASS; EC1 v1 validated; rule 9 decodebench PASS at 128 / 1,024 / 4,096 (1.5B x0.9924 / x1.0086 / x1.1450, 3B x0.9971 / x1.0072 / x1.1302, paired CI95 lower bounds >= 0.99); full suite 1497 / 0. Found on the way: B6 (fixed), E29-E34, G153, D18b | `research/n5/results/q19`, `q19b`, `q20`, FIXES A1 / G44 |
| 2026-11-05 | Queues 21-22 on research/n7-harness: release gate gains the shipped Qwen2.5 rows (G152; check r2 --sanitize 34 / 34 byte-identical, the r1 negative control differs on exactly the 6 shipped rows); the lock outlives its child (G153); measured step timeouts (E29), EC1 on any library rebuild (E32), pytest counts in pred_check (E33), the register lint counts cells (E34). D18b (CS2 on DT1) rejected by its preregistered rule (1.5B w128 x0.9984 CI95 [0.9981, 0.9985]) and reverted: ncu shows r2's chain in one 32 KiB split, so D18b added a switch. D18 located by nsys: the short-class residual is DT1 itself (1.5B 10.76 vs 8.99 us per layer); A14's kernel bench missed it 2.5x. Full suite 1,507 passed, 0 failed (both queues). |
| 2026-11-05 | Queue 23 on research/n8-dt1-short: release gate r2 --sanitize PASS (byte-identical; the SASS matched r2's at preflight), EC1 v1 validated, full suite 1513 / 0. Tools: pytest hides the GPU outside the lock (E37), gate_plan names the newest release (E35), `release_gate.py same-build` (E25), a queue lint for functions handed to timeout / the lock (E38). D18's in-graph GB sweep: the decodebench rows were lost to E38, so the nsys rows decided. Every heads-per-block alternative is slower than kDt1fShort's (1.5B GB 1 13.50 vs 10.75 us per layer), so the table stays. The "too few blocks" model was refuted (a model bug, explained in FIXES D18). The remaining short-context gap to kv1 (ncu cold 10.30 vs 7.85 us, same bytes and grid) is latency, D18c | `research/n5/results/q23`, `profiles/q23`, FIXES D18 / D18c / E38 / E39 |
| 2026-11-05 | Queue 24 on research/n8-dt1-short (9320133): full suite 1515 / 0 on the merge tree. D18c's ncu stalls [measured]: DT1 issues 0.6x kv1's instructions at 1.33x the cycles per issue; code fetch (no_instruction x4.9 / x2.8) and the load chain (x1.21 / x1.51) are real but small terms; DT1 has no warp on its SMs for ~48% of its duration (D18d, the new lead). kv1's chain / table at 256 / 512: 1.5B x1.0073 / x1.0002, 3B x0.9970 / x0.9849, so option (a) is not taken. Harness: the stall summary and pred_check's dotted keys fixed offline (E41, E42). Queue 24b (d9716b9): its preflight also refuses untracked and ignored source files (E43); the merge suite 1515 / 0. |
| 2026-11-05 | Queue 25 on research/n9-harness (51c70c1): 15 / 15 predictions, suite 1535 / 0. Harness: one queue library (queue_lib.sh, tools/tree_check.py), runs record model hashes and the device state (E40), the lock shared with ~/Dev/gpu pinned and a per-row foreign-process check (E44). D18d [measured]: DT1's busiest SM is active 92% of the kernel, the mean 45%; launch cost refuted. The table's P = 1 at 128 leaves 6 (1.5B) / 4 (3B) of 12 blocks working; next, a per-phase timeline. G155 closed: m0 already is the GPTQ head4 recipe. |
| 2026-11-05 | Queue 26 on research/n10-d18d-probe (4d1d616): release gate r2 --sanitize PASS (the probe compiles out of the shipped build: SASS = r2's), test_dt1_ref 0 / 4128, EC1, suite 1539 / 0. D18d probe [measured]: a working DT1 block's two-tile chain (~2.2 us per tile) and its quantiser set a floor; GB 1 gives 12 (1.5B) / 32 (3B) working blocks but no shorter blocks (1.03 x), and on the 3B a second wave; end to end GB 1 / table x0.987 / x0.986 (3 of 5 rounds: E47 cut the step). The table stays. H24: the planner direction and the portability audit for the move to new hardware. |
| 2026-11-05 | Queue 27 on research/n11-e47 (21c7340): suite 1541 / 0. D18d closed [measured]: GB 1 costs +1.24 us per layer at positions 129-192, ~0.57 us of it outside the blocks (24 CTAs, 12 empty); the table stays. Plans registered from the one-token map (5.886 ms on the 1.5B): A15 (the existing byte-identical fusions are off on Qwen2.5, <= 3.1%), A16 (ORF1-G, <= 3.6%), A17 (q / k / v remap), D18e (a faster DT1 short class), H25 (constants with evidence), H26 (a hardware registry for the move to new hardware), G156 (K-side quantization); E49 (predictions at the measurement's own positions). research/n5/plans/2026-11-05_d18e_d12f_h25_h26.md. |
| 2026-11-06 | Queue 28 on research/n12-fusions (4b0f173): release gate r2 --sanitize PASS; the 0.6B's fusions are byte-identical on Qwen2.5 (flags-equal 0 / 24) but only TRW1 gains (x1.0045 / x1.0040), below the +1% fusion gate: not adopted; PAIR_SILUFUSE is slower (x0.989 / x0.993), HEAD_ARGMAX neutral; the q / k / v kernel is uniform (A17 refuted). Kernel polishing is measured near its end; the breakthrough track is speculation (A18, G157-G160). The suite was skipped by design (one per merge). |
| 2026-11-06 | Queue 29 (c37c7d7), A18: S6 prompt lookup on Qwen2.5 is exact (10 / 10 identical on both models) and fast: 1.5B 171.5 -> 303.8 tok/s (x1.77; quote x3.87, code edit x2.73), 3B x1.51 - beyond the one-token bandwidth ceiling. The verifier's extra rows cost ~3x their ideal (A19) and 9-row passes leave the graphs (A8). Offline (tools/spec_sim.py, validated within ~3%): the hindsight optimum over n-gram + longest repeat + the 0.5B draft is +54% (1.5B) / +66% (3B) over S6 (G157). |
| 2026-11-06 | Queue 30 (5173c1a): the offline study's lookup setting confirmed on the engine, every run identical: the longest repeat with K <= 7 gives **351.5 tok/s on the 1.5B (x2.06)** and 142.5 on the 3B (x1.60); every offline prediction within 1%. The 0.5B draft's acceptance is high (74% full at K = 4) but its ~3.5 ms per drafted token makes it a wash on the 1.5B; the 3B is next. |
| 2026-11-06 | Queue 31 (0cd8997): suite 1548 / 0; the lookup default (-7:0) is stable (x2.04 / x1.60) and merges. A19: the verify pass's DRAM bytes are flat with M (weights reused, Case B) but each extra row costs ~32 M instructions against ~12 M of DP4A; the first design (shared unpack) is refuted by the code (the unpack already sits outside the row loop): A19 blocked pending a source-level pass. The 0.5B draft on the 3B: x1.36 alone (its cost model within 6%), a complement only (G157). TRW1 not adopted (below the +1% fusion gate). |
| 2026-11-06 | Queue 32 (c03268b), A19 closed by its pre-registered gate: per extra verify row the pair GEMV adds 18.4 M instructions, 36% DP4A (required), 19% address arithmetic (removable), the rest required data movement and the pinned scale chain; removing all the address arithmetic predicts only +3.5% (< +4%), so no kernel is written. Registers reach 128 at M = 8 and halve occupancy (G161: a register-cap probe). The 3B hybrid controller (G157) leads. |
| 2026-11-06 | Queues 33-34: on a held-out set of ten general workloads lookup gives x1.10 (1.5B) / x1.13 (3B) - the development set was copy-heavy - and the simulator predicts it within 1.4%; the engine's lookup-then-draft hybrid gives **x1.39 on the 3B (+23% over lookup)** and nothing on the 1.5B. Next: that hybrid in the C ABI (G157c), the 3B's general policy. |
| 2026-11-06 | Queue 35b (a648f7c): **G157c, the lookup-then-draft hybrid in the C ABI, x1.38 on the held-out 3B** (123.0 vs 89.2 tok/s; lookup alone x1.13) at draft K 3 (K 4: x1.29), every run identical to plain greedy; the 1.5B keeps lookup alone (x1.10). 10 / 10 predictions within 5%; EC1 validated; suite 1555 / 0. Queue 35's EC1 failure (E52, X-DET on the warm side) did not recur in 315 re-runs, under host load or not. Next: G162 (verifier statistics), G163 (serving the hybrid), G157d / G157e (policy). |
| 2026-11-06 | Queue 36d (a9a185b): **G162, the verifier's launch statistics in the C ABI** (max rows, graph / eager passes; ABI 11) and E53's C ABI sanitizer case pass the release gate r2 --sanitize (34 checks, 0 differing; all 12 sanitizer cases clean), EC1, the suite 1563 / 0; the counters cost nothing (3B held-out 89.0 tok/s, -7:0:3 x1.374 vs 89.2 / x1.380). On the way: E54 (area tests one process per file), E55 (a stale step timeout), E56 (a stopped gate kills its sanitizer run; held in production), E57 (OMP_PROC_BIND pinned compute-sanitizer to one core; unpinned the gate takes 3,059 s, was > 7,900). Next: G163 (the measured policy served by carthage-server), then G161 (the verify pass at M = 8). |
| 2026-11-06 | Queue 37 (fe3e274): **G163, the measured speculation policy served by carthage-server** (--spec-policy, tools/hardware_profiles/spec_policy.json matched on the GPU and the served file's identity): the 3B held-out set through /v1/completions plain 89.6 tok/s, policy **124.7 tok/s, x1.391**, every served answer equal to plain greedy's; out of sample on the fresh set the per-model choice holds (3B hybrid x1.425 > lookup x1.258; 1.5B lookup x1.298 > hybrid x1.192). Suite 1565 / 0. E58 (--bpts --lookup refused) fixed; E60 (a speedup carried between prompt sets is not a prediction; the 1.5B's rows +18% / +16%) recalibrated. Next: G161 (the verify pass at M = 8). |
| 2026-11-06 | Queue 38 (18945f0): **G161 closed offline** (the register cap spills; the shipped policies rarely verify 5-8 rows: bound +1.6-2.1% held out); **E59** (gate_plan asks for the release gate only when a changed file reaches the gated binaries) and **E60** (the simulator within 2% on the fresh streams) fixed; **G164's split** of the 0.5B draft's token (2.994 ms under nsys, 61% of the ceiling; 1.5B 79%, 3B 82.5%): the narrow shapes cost ~370 us (gate / up at K 896 80%, o + down on 28 blocks 64%, q / k / V unfused because TRI1 refuses, the head_dim-64 quantiser) while the W8 head runs at 98%. Suite 1567 / 0. Next: D19, the per-launch cost model on every dense family (the start point), then G165 (TRI1 at NC 1, byte_identical, ~90-100 us). |
| 2026-11-06 | Queue 39 (7f3601c..e836e3f): **D19 validated holding out whole architectures** (GEMVs median 1.6%, tokens within 3.8% on two families, eight models, three contexts; D20: coverage gap); G164's ncu (o / down starved of warps in flight, gate / up barrier-bound at K 896); E61 confirmed; E52 recurred on the 3B [measured] | e836e3f; FIXES D19, D20, G164, E52; research/n5/results/d19_launch_model.json |
| 2026-11-07 | Queue 40 (b40034f): E52's VRAM pattern test 0 errors in 150 passes over 3.49 GB, initcheck clean, the case x300 and EC1 clean; racecheck timed out (E62); research/n17-per-launch-model merged (PR #55) [measured] | 96d70ba; FIXES E52, E62; research/n5/results/q40/ |
| 2026-11-07 | Queue 41 (a1cf2b4): **G165 TRI with q / k at NC 1 a win** (0.5B x0.975), G164's PF v1 a loss (x1.017, its loads sank to their use); E52's prefill x3000 0 mismatches; the suite's knob failure (E65), the racecheck timeout (E66) [measured] | 721afb8; FIXES G164, G165, E52, E64-E66; research/n5/results/q41/ |
| 2026-11-07 | Queue 42a (110f780): **G164 PF v2 x0.984 at depth 1** (0.5B, -43.3 us per token; deeper rings lose; the 1.5B's residency rule holds both ways), G166 V alone 0.27 us per launch; release gate r2 --sanitize, EC1, suite 1,591 / 0; E66 0 hazards in 2,246 s (the fit 2,476 s: -9%, inside 15%) [measured]; research/n18-gemv-prefetch merges with PF off, the depth-1 flip rides Phase A [measured] | FIXES G164-G166, E66, E71-E73, H27-H29; research/n5/results/q42a/ |
| 2026-11-07 | Queue 43 (ead8ee9): **H28 plan == capture 16 / 16 at 2-16 rows** (four models), G164 depth 1 confirmed on the 0.6B W4 (x0.988) and the 3B hybrid (x1.0039 [1.0032, 1.0045], E71 interleaved, counters equal); **G139's toy fails its 95% gate** (83.9%: barriers 5.5% + the toy body; persistent x1.36 over graph on the same body); release gate r2 --sanitize PASS; EC1 / suite not reached (E78), D20 not profiled (E77) [measured] | FIXES G139, G164, H28, D19, E68, E71, E72, E75, E77-E79; research/n5/results/q43/ |
| 2026-11-07 | Queue 43b (e6a9eaa): **D20's attention bytes model holds** (0.5B: DRAM 51.1 MB at 4,096 = compulsory +1.6%, L2 sectors x7 +0.1%), G139's toy again (82.5%: the gate still fails; its run-to-run spread ~6-10%); EC1 validated, full suite 1,625 / 0 [measured] | FIXES D20, E77, E78, G139; research/n5/results/q43b/ |
| 2026-11-07 | Queue 44 (0dddabe): research/n20-carthage-cost's merge gate: plans == the 34 manifest captures (35 / 35 on the GPU), CPU area 226 / 0, full suite 1,653 / 1: the one failure an E52 X-DET event on unchanged engine binaries (the file re-run 18 / 18) [measured] | FIXES H28, E52, E80-E83; research/n5/results/q44/ |
| 2026-11-07 | Queue 45 (dcc814c): research/n21-xdet-layer-hashes' merge gate: **E52's X-DET layer trace** (every debug_half stage of an eager prefill hashed on the GPU, off unless begun) - GPU area 60 / 0, release gate r2 --sanitize PASS 34 / 34 byte-identical, EC1 v1 validated, full suite 1,661 / 0, predictions 3 / 3 [measured]; no X-DET event fired, root cause still open | FIXES E52, E82; research/n5/results/q45/ |
| 2026-11-07 | Queue 46 (c533f28): **D20's attention sweep** (4 dense shapes x 6 positions at the shipped defaults + the 0.6B W8): 22 tokens predicted before measuring, 21 within 4% (the long class within 1.2%; the short class's one-point slope gap as registered); every attention kernel linear in position (max residual 1.3%); the short / long switch's crossover is model-specific (0.6B: the long kernel wins everywhere, 1.5B ~1,438, 3B ~3,016 positions; G168). Refit on 45 captures: worst token 3.71% held out by shape; the GEMV form comparison keeps d19kb [measured] | FIXES D19, D20, G120, G168; research/n5/results/q46/ |
| 2026-11-07 | Queue 47 (b9af318): research/n22-d19-accuracy's merge gate - plans == 59 captures 60 / 0, CPU area 231 / 0, full suite 1,690 / 0, predictions 2 / 2 [measured] | FIXES D20; research/n5/results/q47/ |
| 2026-11-08 | Queue 48 (1da9578): research/n23-phase-b-spine's gate (H8's GEMV / GEMM spine, H27, E84-E86) - kernels NEW + exactly the 12 expected CHANGED, CPU area 251 / 0, GPU area 80 / 0, HB GEMV decode 0.990 of r2's over the identical kernels, release gate r2 --sanitize PASS 38 checks; EC1 stopped on E52's third X-DET (3B, W4 / W8 kernels identical) [measured]; queue 48b re-runs EC1 + the suite and times the HB GEMM | FIXES H8, E52, E87; research/n5/results/q48/ |
| 2026-11-08 | Queue 48b (b313c9a): Phase B's gate completed - the HB GEMM in the W6 prefill 0.989 of r2's over the identical kernels, EC1 v1 VALIDATED 22 / 22, full suite 1,699 / 0, predictions 4 / 4 [measured]; research/n23-phase-b-spine merged | FIXES H8, E87, E52; research/n5/results/q48b/ |
| 2026-11-08 | Queue 49 (Phase C, research/n24-phase-c-g139): G139's persistent chain on the engine's GEMV body (graph arm SASS-identical), four dense shapes x 3 runs - gate (1) FAILS on all four (0.5B saves 3 us vs 62 us of barriers; 0.6B / 1.5B / 3B lose 70 / 302 / 683 us: the megakernel's register union leaves 2 blocks per SM vs 3-4), the split barrier 0.970-1.004 of grid.sync; G139 parked, Phase C closed (fusion already measured small: A15 / A16); G169 registered; full suite 0 failed [measured] | FIXES G139, G169; research/n5/results/q49/ |
| 2026-11-08 | Queue 50 (Phase D, research/n25-phase-d-layerplan, 75349f2): H29's family lint in the CPU area (0 failed); **G169 closed, no lever**: per class with the engine's tensor formats, normalised by the same-kernel control (E88), tri is 0.56-0.77 of q + k + v plain (the fused class saves 120-225 us per token) and pair 0.98-1.03 of the concatenated GEMV [measured]; 3 calibration rows missed +/- 5% (cross-session drift up to 11%, explained by a follow-up: weight values 0.991-1.001, normalised ratios agree across sessions within 3.5%); suite 1,707 / 0; predictions 15 / 18 |
| 2026-11-08 | Queue 51 (D19, research/n26-d19-decode, 774b534): d19blk is carthage_cost's default (held out by shape worst token 3.71% -> 2.20%, mean 0.98%) and A20's first check (the 3B's o / down pick nc2 where PF is 6.1% faster) ride this merge; CPU area 218 / 0; E89 (2): warm decode runs at the 1,785 MHz boost in 34 / 36 busy samples, the other two are the idle ramp with no event reason (prediction missed, explained: reasons flag only limiters); suite 1,710 / 0; predictions 2 / 3 |
| 2026-11-08 | Queue 52 (A20, research/n27-a20-gemv-select, 2b986f0): launch_qlinear's one-row GEMV selection by waves (PF unless it adds a wave; NC 1 wherever PF is taken): the 3B's o / down move to qgemv2_pf_kernel grid 64; **the 3B decode x0.9825 (11.150 -> 10.955 ms, -195 us per token) vs the toy's 0.982** [measured]; carthage_cost predicted 1.000 (no PF term: D19 open); byte_identical (release gate 38 / 38, GEMV reference 78 / 0); EC1 validated; suite 1,710 / 0; predictions 5 / 5 |
| 2026-11-08 | Queue 53 (research/n29-d20-g168, 5c4432a): E76 (launch_table's steady bound from the capture's own token-to-token noise: q43/0.5b_r16 gets its table, every other table unchanged) and G168 step 1 (CARTHAGE_LONG_MIN_POS, default 1,024 unchanged): the crossover measured at 10 cells: 1.5B / 3B 7 / 7 within the q46 lines (switching later saves up to 2.1% per token below ~1,500 / ~2,900) [measured], the 0.6B 0 / 3 (MODEL BUG, traced in queue 54); release gate r2 --sanitize PASS, EC1 validated, suite 1,713 / 0; predictions 11 / 14. Also: D20's M > 1 stage measured offline (held out by shape mean 4.5%, worst 9.9%); the 32-agent H3 / portability audit (154 confirmed: G170-G179); **the plan reordered at the user's request** (FIXES Order: G168 -> D12 scoreboard -> Track A -> ranked levers -> quality -> long context) |
| 2026-11-08 | Queue 54 (research/n30-g168-d12, e9e68b7): G168 step 2's reassociation gates all PASS (GSM8K C +0.0 pts, CI [+0.0, +0.0] on the 1.5B and 3B; the NLL over exactly the changed positions within +/- 0.0015 nats; release gate r2 --sanitize PASS; EC1 validated; suite 1,716 / 0) and its A/B confirmed 5 / 5 (auto / default 0.980-0.996): auto becomes the default with the r3 freeze (G180, queue 55). The 0.6B's miss explained by trace (G183: the o projection after the long-class attention +5-6%, a fixed 0.7%; keeps 1,024). D12's scoreboard (G184): Carthage 70-85% of the ceiling on every cell, attention's context part 48-75%, so rule (d) puts D20's attention stage next; the llama.cpp rows ran fa off (G181: the anchor 0.902) and are rerun at the tuned config in queue 55 | research/n5/FIXES.md G168, G180-G184 |
