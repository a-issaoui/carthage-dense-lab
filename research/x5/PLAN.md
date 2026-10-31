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
