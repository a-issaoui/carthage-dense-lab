# Roadmap: a complete dense inference engine

Status 2026-10-26. Revised the same day after a read-only review of the historical tree (`/home/anarchy/Dev/gpu`
at `deea3db`) covering its serving stack, quantization research, kernels, model coverage, test infrastructure and
plans. Priors from that tree are cited as `gpu:<path>`; the small evidence files the plan relies on are copied into
[reports/imported/gpu-deea3db/](../reports/imported/gpu-deea3db/README.md). Historical numbers come from older engine
builds: they set priors and targets, never claims, until re-measured here.

This file is the single plan and stays the active view: closed items are removed from it, but every change is
logged in the append-only changelog at the end (date, item, amendment, commit, preregistration, raw result,
disposition), and results go to [RESEARCH_LOG.md](RESEARCH_LOG.md) or a report.

## 0. Scope and definition of done

**In scope:** dense decoder-only transformers on the GTX 1650 first, then other NVIDIA GPUs. Inference only
([INFERENCE_ONLY_SCOPE.md](INFERENCE_ONLY_SCOPE.md)): calibration-only PTQ and static transforms folded into weights
are allowed; training, fine-tuning, distillation, learned draft heads and pretrained draft models are not.

**Frozen (kept compiling and tested, not developed):** MoE, MLA, Mamba / hybrid models, MoE expert offload, the
historical planner / cost-model / economics programme, the C++ HTTP daemon prototype. Dense models larger than VRAM
(CPU-resident weight planes, BPTS) are Track L (unfrozen 2026-10-28).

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
  register / L2 prefetch (x0.71-0.90), tail redistribution, 4-column GEMV.
- Residual-to-consumer megakernel (closed by the global RMSNorm / per-64 A8 dependency; gaps + fusable work only
  0.43 ms of a 0.6B token, `gpu:PREREG_DG1.md`).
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
  column's K order (byte-identical; estimated x1.46 on the weight portion at 16 users), (b) 16-row graphs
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

Measured there on this GTX 1650, Qwen2.5-7B (GPTQ + Hadamard W4, WikiText-2 ppl 6.896 vs Q4_K_M 6.928): the BPTS
engine (3 high bit-planes in VRAM, the low plane in pinned RAM, the 3-bit model as its own exact draft, the CPU adding
the low-bit residual at verify) decoded **24.16 tok/s vs llama.cpp 10.56** (`-ngl 20`, certified LC1, ratio 2.29),
28.9 tok/s in the last uncertified build, TTFT 1.58 s vs 5.65 s at 512 tokens, peak 3,334 MiB, 0.82 GB pinned RAM,
4.9 GiB file. Single-channel DDR4 (14.5-21 GB/s) is the CPU-side limit; a second DIMM was priced as the largest
remaining lever (hardware, the user's call).

- **L1. Port the 7B BPTS engine** (`gpu:native/bpts.cu`, `engine_bpts.cu`, `capi_bpts.cpp`, `bpts_main.cpp`,
  `tools/convert_bpts.py`, `runtime/native_bpts.py`) with only its kept features: pipelined drafting (depth 2),
  zero-copy residual, 6 threads on physical cores, CS1 (fp16 group scales in the residual, +6.3%, byte-identical),
  draft gating `tau 0.4` (R7b2p, x1.042), exact speculative sampling (chi-square tested), multi-user batched
  drafting, the 240 MB low-plane cache, PF-B prefill attention, O18a / O18b split-context and shared-K/V verify
  attention, AG1-PC prompt-prefix reuse (256-row aligned; TTFT 9.38 -> 2.23 s). Not ported (measured dead ends):
  PCIe layer streaming, fitted low bit, LS1 layer-skip, DE1a, EAGLE-3, the Python layer-streaming path. Gates: the
  port reproduces the historical outputs token for token; speculative = plain greedy; V-track determinism cells;
  perplexity and GSM8K D at the section 3 rules against llama.cpp Q4_K_M 7B; speed against llama.cpp with **both**
  sides tuned (ngl and thread sweep on llama.cpp first: the historical tuning was one-sided, `gpu:docs/FOUND_ISSUES.md`
  H3), same prompts and templates (an early 1.52x compared chat-templated against raw prompts). RAM / disk budget
  stated before the conversion (the 7B checkpoint and a 4.9 GiB artifact).
- **L2. 7B prefill and TTFT:** PF-B, prefix reuse in the server (P4), then the qgemm2 headroom (PF2 priced <= ~8%).
- **L3. Max-VRAM profile** (opt-in, never default): a 460 MB low-plane cache gave +7.7% (24.61 tok/s) at 3,606 MiB,
  above this repo's 3,400 MiB cap; shipped only as a labelled profile once the cap policy names it.
- **L4. Contexts beyond 4,096:** today's artifacts store RoPE tables for at most 4,096 positions (re-convert with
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

| Phase | Items | Exit criterion |
| --- | --- | --- |
| 0 | done 2026-10-27: V1, V2, V3, V7, minimal V5, S1, Q1, the baseline report (W5 / W6 tier rows, ISO1 bits per weight), `docs/GATES.md` | gate, determinism matrix and loader fuzzer in CI; gates frozen; both budgets written; the KV8V multi-row contract decided |
| 1 | Q2 tiers for Qwen3-0.6B; S2; S6 lookup | C5 / C6 rows in the baseline table; lookup measured and shipped opt-in |
| 2 | R1 (first), P1, P2, R2a, P7 (single-slot hardening, on both servers), M0 | native tokenizer token-exact; single-slot OpenAI server, Python reference and `carthage-server`, both passing hardening; serving needs no PyTorch; Qwen2.5-1.5B / 3B rows at ≤ Q4_K_M quality |
| 3 | P3, P4, P6, R2b, P8; S5 | continuous batching in `carthage-server`, measured against llama-server and vLLM under load |
| 4 | V4, Q5, M1 (first four models), M2; L1, L2 | autoquant tiers and full rows for four more dense models; Qwen2.5-7B on GPU + CPU with a full row against llama.cpp |
| 5 | Q3, Q4, S3, S4, P5; M1 (remaining); L3, L4, L5 | each research item shipped or closed with a written result; eight models; 8K-32K contexts gated |
| 6 | M3, M4, M5, R3, V5 (full), P7 rerun | `carthage run` from a clean machine, no Python at serving time (conversion included) |
| 7 | H | rows on another GPU generation |

Phases 0-1 are mostly GPU time (gates take hours); engineering for the next phase proceeds while gates run.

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
