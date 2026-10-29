# Frozen quality gates

Frozen 2026-10-26 (ROADMAP rule 5). Every numerics-changing candidate and every tier claim is judged by these gates
exactly as written. A change to a dataset, slice, scorer or threshold is a dated amendment at the end of this file
and re-runs every row it affects. Thresholds are on the bootstrap CI bound unless stated; bootstraps use 10,000
resamples, seed 0, paired by item / window / chunk.

## 1. Datasets (all local, never fetched at gate time)

| Gate | File | SHA-256 | Revision / source |
| --- | --- | --- | --- |
| Prose LM text | `data/wikitext2-test.raw` | `bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a` | WikiText-2 raw test |
| Prose llscore 128 x 128 | `data/wikitext2-test-128x128.llscore` | `ec0a5ac49073b4c5197758aadf54202c549a42d36b38608ce2b5e9b5b91a56ce` | from the text above |
| Code LM text | `data/carthage-source-eval.raw` | `ef301bfb8c669e9718e6d26ef6ab97e8d4ae8d2fa4a732b9e8c3bf93bcaa3f5c` | `tools/make_source_corpus.py` |
| Code llscore 32 x 128 | `data/carthage-source-32x128.llscore` | `0edc064ebc6344fd994d8496d42520855573ba7f08f8565a22f231d2ae5be19c` | from the text above |
| Tasks: ARC-Easy | `data/tasks/arc_easy.json` | `8976a6a062b5fbf0b4492479059fe1adc3c4027fda0003ac1f04b9a019feb5fc` | `data/tasks/manifest.json` |
| Tasks: HellaSwag | `data/tasks/hellaswag.json` | `f9af7fb7e003776c6180742c47e7a0a15cc65807eeabedbfa301b617c63e101d` | same |
| Tasks: LAMBADA | `data/tasks/lambada.json` | `a3054641a90c76989ef8bd7b3ffbd6ce7808145bd051065dfce97931b2f26e02` | same |
| Task manifest | `data/tasks/manifest.json` | `1f2c876ea9d2c487d4ec1c63f53c7286cdc5b97791ecbe0c53aa78b2d2956f15` | |
| GSM8K set D (619, amendment 2026-10-27) | `data/quality/gsm8k_d.json` | `dcca9704d40d887a3a120ac43a73749a33524be6878e275fe44c75ab1e19af76` | same commit: every test item not in A, B or C (`tools/gsm8k_eval.py build-d`) |
| GSM8K set C (500) | `data/quality/gsm8k_ext.json` | `cfbb50885ef379bede0cd3b8fd0dbf15642122a1b5838b4714e21713e5b4f7ff` | `openai/gsm8k` main, seed 20261025 (`tools/gsm8k_eval.py build_ext`) |
| Baseline fp32 reference | `reports/baselines/reference/qwen3-0.6b/manifest.json` | recorded per run (`reference_manifest_sha256`) | `bench/baselines/make_reference.py` |

Tokenizers: the model's own `tokenizer.json` under `models/hf/`; its SHA-256 is recorded by the gate runs.

## 2. Gates for a candidate against the current default (same model)

| Gate | Tool | Slices | Pass rule |
| --- | --- | --- | --- |
| G1 LM NLL (prose) | `tools/quality.py` | set A while searching, set B confirms the final candidate (document-disjoint; 120 windows x 256 context x 16 continuation tokens per set) | upper 95% CI of Δ mean NLL ≤ +0.05 nats |
| G2 Tasks | `tools/quality.py` | ARC-Easy + HellaSwag + LAMBADA, sets A / B as above | lower 95% CI of Δ accuracy ≥ −2.0 points |
| G3 Perplexity (prose, code) | llscore 128 x 128 prose, 32 x 128 code | whole files | reported; Δ ppl ≤ +2.0% prose and ≤ +2.5% code for a C4 candidate (the accepted artifact's values: +1.01% / +1.77% vs shipped) |
| G4 Long context | `tools/longctx_gate.py` | items in `reports/quality/longctx/items.json`, both corpora | upper 95% CI of Δ per-window mean NLL ≤ +0.05 nats on each corpus |
| G5 GSM8K | `tools/gsm8k_eval.py` / `bench/baselines/gsm8k.py` | set C, 500 items, 4-shot, greedy, 256 tokens, `gsm8k_eval.extract` | point estimate ≥ −3.0 points **and** lower 95% CI ≥ −5.0 points |

Noise floor: the same artifact run twice gives Δ = 0 on G1-G5 (deterministic engine); a candidate within the CI
rules above is "level". GSM8K never decides on fewer than 500 items.

## 3. Tier claims against llama.cpp (ROADMAP section 0)

Same tokens: the baseline harness (`bench/baselines`, 40 x 512 WikiText-2 chunks, second half scored).

- **Perplexity:** paired per-chunk bootstrap of Δ mean NLL (Carthage − llama.cpp tier). The tier is "at or below"
  when the upper 95% CI ≤ +0.005 nats (≈ +0.5% perplexity, the non-inferiority margin).
- **GSM8K:** set C through both engines; Δ accuracy (Carthage − tier) lower 95% CI ≥ −3.0 points.
- **Tasks:** both engines through G2's items once an adapter exists for llama.cpp; until then the claim states
  "tasks not compared".
- A missed gate means the tier is not claimed; the row is still reported.

## 4. Speed matrix for "faster" (ROADMAP section 0)

Single-user greedy decode after 128 / 512 / 2,048 / 4,096-token prompts (128 generated tokens), TTFT at the same
lengths, closed batches of 4 and 8 users, sampled decode at 512 (temperature 0.7, top-p 0.9), and under load
(ROADMAP P8). Each cell WIN by the Phase 3 classes (outside ±3% with non-overlapping ranges) against the matched
tier; any TIE or LOSS cell is reported and blocks "faster" for that tier.

## Amendments

| Date | Change | Rows re-run |
| --- | --- | --- |
| 2026-10-26 | Frozen. G5 adds the CI condition (lower bound ≥ −5.0) to the earlier point rule (≥ −3.0). Tier rules (section 3) are new. | Phase 1 Q2 re-checks the accepted artifacts under G5 |
| 2026-10-27 | **Tier GSM8K rule (section 3) is decided on set D**, written before any run on D: D = the 619 GSM8K test items of the pinned commit not in A, B or C (SHA-256 above), same prompts, scorer, 256 greedy tokens and paired 10,000-resample bootstrap; the rule is unchanged (lower 95% CI of Δ accuracy ≥ −3.0 points). Each Carthage-vs-llama.cpp pair is decided on D alone: set C's results (already seen) are never pooled with D and stay descriptive; no further GSM8K items or retries are added after D is seen; a pair that misses on D is not claimed and its numbers are reported. Pairs: carthage and carthage-down6 vs Q4_K_M; all5h6, v6d6k6h6 and all6h6 vs Q5_K_M; all6h6 vs Q8_0. Each claim is per pair (no joint "all tiers" claim). Chosen with an outside review panel (pooling C would be optional stopping; train items risk contamination effects pairing does not cancel). | the six pairs on D |
| 2026-10-27b | **Tier perplexity rule: llama.cpp's per-chunk NLL is its own unclipped estimate.** A measurement defect, found and quantified *after* the set-D tier results: the per-token NLL read from llama.cpp's `--kl-divergence-base` file is clipped at a 16-nat window (27-34 of 10,200 targets), so it runs low; the F16 GGUF reads −0.82% vs the fp32 reference through it and +0.04% through llama-perplexity's own final estimate, a bias of about 8.5 mnats toward llama.cpp, above the 5-mnat threshold. From this date the rule uses the per-chunk NLL derived from llama-perplexity's running estimates (`score_llamacpp.py` `chunk_nll`, checked against its final estimate; the per-token file is unchanged). Because the change was made after the results and moves every pair toward Carthage, (a) the clipped and unclipped deltas are both reported for every pair; (b) the verdicts published before it stay the record; (c) a pair whose verdict flips under it (carthage-down6 vs Q4_K_M) is **provisional**, not claimed, until it passes the same rule, unclipped, on held-out text fixed now: the first 40 × 512-token chunks of the WikiText-2 (raw) *validation* split (`data/wikitext2-valid.raw`, SHA-256 `8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f`: `wiki.valid.raw` of ggml-org/ci `wikitext-2-raw-v1.zip` with blank lines dropped, the transform that reproduces this repository's test and train files byte for byte), same chunking, scoring and bootstrap, never used for any development decision here; it stays unclaimed if it misses there. Decided with an outside review panel. | the six pairs re-analysed; the flipped pair on WikiText-2 validation |
| 2026-10-28 | **New pair, preregistered before the candidate exists: `carthage-c4a5` vs Q4_K_M.** Recipe fixed now, with no screening and no alternatives: every layer linear W5 g64 from the act-order + MSE GPTQ file (`scripts/gptq_dense.py --group 64 --w8 "" --hadamard --act-order --mse --bits 5 --stream`, the recipe of `all5h6`), the head and the W8 lookup table kept byte for byte from the default artifact (production-calibrated W4 g256 head), built with `tools/make_hb_cbin.py` (`{"*": "a5", "head": "keep"}`) and run with the accepted flags. Claimed only if all three hold: the section 3 perplexity rule (unclipped) on the test chunks, the same rule on the WikiText-2 validation chunks of amendment 2026-10-27b, and the set-D GSM8K rule. It is the third candidate decided against Q4_K_M on set D, so the held-out condition is added rather than optional. If the artifact fails the engine's own validation (simulator vs native within 0.5%, greedy smoke) it is reported and not run on D. | `carthage-c4a5` vs Q4_K_M on test, validation and D |
| 2026-10-28b | **M0, preregistered before either candidate exists: `carthage-m0` on Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct vs llama.cpp Q4_K_M** (Qwen's official files `qwen2.5-1.5b-instruct-q4_k_m.gguf` SHA-256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` and `qwen2.5-3b-instruct-q4_k_m.gguf` `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`; the local HF checkpoints, byte-identical to the archive's). One recipe per model, the historical S15 recipe (ppl 9.31 / 8.27 there), with no screening and no alternatives: `scripts/gptq_dense.py MODEL --group 64 --w8 v --hadamard --allow-bias --stream --head` (defaults: 128 x 512 WikiText-2 *train* calibration sequences, fp16, non-sequential), converted by `tools/convert.py MODEL OUT --bits 4 --group 64 --bits-overrides '{"v": 8}' --head-bits 4 --prequant FILE --hadamard` (every linear W4 g64 GPTQ except V at W8, the tied head GPTQ W4, the W8 embedding lookup), run with the engine's default flags. Cells: the same 40 x 512 WikiText-2 test chunks (second half scored) and the WikiText-2 validation chunks of amendment 2026-10-27b, tokenized by each model's own tokenizer; fp32 references by `bench/baselines/make_reference.py`. **M0 passes for a model** when the section 3 perplexity rule (unclipped) holds on both the test and the validation chunks. **The C4 tier is claimed for a model** only if M0 passes and the set-D GSM8K rule holds as well. Before any gated run the artifact must pass a greedy smoke against its fp32 reference; a failure is reported and stops that model. A missed gate is reported; no other recipe is tried under this amendment. | `carthage-m0` vs Q4_K_M on qwen2.5-1.5b / 3b: test, validation, D |
| 2026-10-28c | **M0b, preregistered before either candidate exists: `carthage-m0h8` on Qwen2.5-1.5B and 3B vs the same Q4_K_M files as 2026-10-28b.** Motivation, written after the 1.5B M0 set-D result (Δ −2.1 [−6.1, +1.9], missed) and the verified finding that Qwen's Q4_K_M keeps a Q6_K head: one recipe per model, no screening. Body: M0's own GPTQ file with its `model.embed_tokens` entry removed (every layer linear byte-identical in meaning: same file, same conversion flags); head and embedding lookup: one tied W8 table, the engine's standard W8 head (`tools/convert.py MODEL OUT --bits 4 --group 64 --bits-overrides '{"v": 8}' --head-bits 8 --prequant BODY --hadamard`), default flags. Cells, smoke, perplexity rule (test and validation, unclipped) and set-D GSM8K rule exactly as 2026-10-28b; the C4 tier is claimed for a model only if all hold; speed is reported, not gated. It is the second candidate decided on each model's set D, so no further recipe may be decided on set D for Qwen2.5 without a new held-out GSM8K set. | `carthage-m0h8` vs Q4_K_M on qwen2.5-1.5b / 3b: test, validation, D |
| 2026-10-28d | **M0b decided at a Bonferroni-split level, amended before any M0b result exists** (no `carthage-m0h8` run had started; Codex plan review): M0b is the second candidate on the same Qwen2.5 cells, so its perplexity rule (both texts) and its set-D GSM8K rule use 97.5% intervals (bootstrap percentiles 1.25 / 98.75, same 10,000 resamples, seed 0) in place of 95%; M0 keeps its 95% decision as the first candidate. Family-wise error over the two candidates per model per rule stays at the 5% of a single decision. What was visible when M0b was specified (2026-10-28c): Qwen2.5-1.5B M0's perplexity (test and validation) and set-D GSM8K, its decode and TTFT; Qwen2.5-3B M0's test perplexity only; the historical repository's head-sensitivity measurements. | `carthage-m0h8` on qwen2.5-1.5b / 3b |
