# Speculation plan (outside review via the user, 2026-11-06): "useful exact tokens per full weight read"
Correction: the GEMVs are 87.8% of the 1.5B token (2,470 + 2,298 + 402 = 5,170 of 5,886 us, q27), not 81% (I left out the q/k/v kernel).

## What already exists (verified in the repo)
- **S6, prompt lookup:** CPU n-gram drafting from the prompt + exact multi-row GPU verification; shipped opt-in per request (cdense_set_lookup, lookup=-8); token-identical to plain greedy (tests/test_dense_lookup.py).
  - Measured on Qwen3-0.6B only (reports/speculation/S6_RESULT.md): quote 2.19x (3.51 tokens per pass), code edit 2.03-2.09x, JSON 1.25x, summarise 1.10x, chat 0.99x (4% of passes propose; a rejected multi-row verify costs more than the plain step: -0.9%); aggregate 1.41x.
  - NOT measured on the Qwen2.5 1.5B / 3B.
- **Multi-row verifier:** GEMV paths for 2-16 rows (CARTHAGE_GEMV, NC variants); DT1R attention 2-16 rows, each row bit-identical to one-row DT1, so greedy parity holds by construction, not only near ties. Speculative == plain greedy is a standing gate. CUDA graphs stop at 8 rows (A8).
- **Neural draft:** the 0.5B RTN draft for the 1.5B (tests/test_dense_draft.py). 7B: copy drafts (KC3), TAU-gated drafts.
- **Batching across requests:** w2 / batchprof decode_agg (queues 15 / 16).
- **Lossless W4 compression (Idea F): CLOSED by measurement** (reports/ARCHITECTURE_500_FALSIFICATION.md, 2026-10-20): Shannon entropy 3.687 bits per weight over every W4 code, so <= ~8% fewer bytes even with an ideal decoder; no kernel justified.
- **Also closed there:** a trained low-rank speculative transition (29-37% one-step agreement: training, out of scope anyway) and depth pruning.

## New, to register (after queue 28)
- **A18 (next GPU queue, cheap, existing code):**
  - the verifier cost curve T(M) / T(1) for M = 1..8 rows on the 1.5B / 3B (profile_decode --mode vprof --rows M; nsys);
  - S6 lookup on the 1.5B / 3B over the P06 prompts plus agent-like prompts (tool-call JSON, code edits, repeated traces).
  - [calc] break-even: speculation wins when E[tokens per pass] > T(M) / T(1) + draft cost / T(1).
  - The decisive number for everything below.
- **G157:** a suffix index across the ongoing output, the prompt AND earlier requests / sessions of the same tenant (SuffixDecoding, NeurIPS 2025; SAM decoding, ACL 2025; REST, NAACL 2024) [literature, to read in full], plus an acceptance-aware controller that chooses K (or 0) per step from the expected useful tokens per verify ms (S6's chat -0.9% is exactly the case it must refuse). Agent loops repeat structure, which raises the proposal rate beyond prompt-only n-grams. Tenant isolation is required.
- **G158:** tree speculation (2-3 branches from the suffix index), compared to a chain at equal measured verify cost. Needs per-row ancestor masks in DT1R / the multi-row path; rows stay bit-identical to one-row. After A18.
- **G159:** lookahead decoding (Fu et al., ICML 2024) [literature]: target-only n-gram discovery. After A18; the 14-SM / 4 GB economics are unproven.
- **G160:** an exact completion cache for identical effective requests (key: model sha, quantization, tokenizer, template, all output-affecting flags; tenant-isolated). Workload-dependent: agent / eval loops.
- **Kept:** A15 / A16 (cheap or exact fusions, single-digit %), D18e (long-context attention). Reweighted: speculation is the larger lever on predictable workloads; the fusions help every workload, including chat (where speculation does nothing).

## Refinements (second outside review, 2026-11-06) and code facts (native/capi_dense.cpp:484-514)
- **The verify pass emits the bonus token:** rows = [cur, d1..dk]; the target's argmax comes back for every row; the accepted prefix + the target's own next token are emitted (k + 1 on full acceptance). So E[N_k] = 1 + sum_j P(first j accepted) applies.
- **Existing controller (auto K):** doubles K up to the cap after a full acceptance, else acc + 1; it never chooses K = 0, hence chat -0.9%.
- **Existing hybrid:** prompt n-gram, a longest-repeat mode (2..16), the draft model's prediction (it wins ties).
- **Not recorded:** acceptance by draft position (only totals: passes, drafted, accepted).
- **KEY (saves GPU time):** with exact verification a draft token is accepted iff it equals the greedy continuation, so acceptance is computable OFFLINE from one plain greedy stream per prompt, for ANY predictor and K, including conditional acceptance by position. The GPU is needed only for T(M) and the streams.
- **A18 (short queue, ~15 min, no suite, no sanitizer gate):**
  1. vprof T(M), M = 1..8, on the 1.5B / 3B;
  2. plain greedy streams for P06 + agent-like prompts (tool-call JSON, code edits, repeated traces), both models (+ the 0.5B draft's streams);
  3. one real lookup run on 2-3 prompts to check the offline model against the engine (a >15% miss fixes the model first);
  4. the S6 exactness contract (tests/test_dense_lookup.py) on the 1.5B / 3B before any speedup claim. DT1R's bit-identity covers attention only; parity rests on the end-to-end token tests.
- **G157a (CPU):** score each predictor with R(k) = E[N_k] / (T_verify(k) + T_draft(k) + T_overhead(k)) against the 1.5B's 5.886 ms plain token; break-even E[N_k] > T_spec(k) / 5.886 ms.
- **G157b:** a controller choosing K (0 included) from match length / frequency, recent acceptance by position, run lengths and the measured T(M); conservative with little history; it adapts from the token stream, not from a request class.
- **Order:** A18 -> G157a (offline) -> G157b -> only then G158 (trees) / G159 (lookahead).

## Result: G157c (queue 35b, 2026-11-06) [measured]
- The hybrid through the C ABI: 3B held-out x1.380 at draft K 3 (K 4 x1.292; lookup alone x1.128); 3B development x1.592 (lookup alone x1.601); 1.5B held-out x1.027 (lookup alone x1.098). Every prediction within 5%.
- Policy: 3B lookup + draft K 3; 1.5B lookup alone. The held-out set is now development data (G157d freezes its priors before a fresh workload).
- Next: G162 (verifier statistics: max rows, graph / eager passes), G163 (serving), G157d (per-request policy), G157e (low-confidence lookup yields to the draft by expected cost).

## Result: G162 (queue 36d, 2026-11-06) [measured]
- cdense_verify_stats (ABI 11): max_verify_rows, graph_verify_passes, eager_verify_passes; RECOMMENDED_DRAFT_K = 3 under the <= 8-row rule. Its cost: 3B held-out plain 89.0 tok/s, -7:0:3 x1.374 (queue 35b: 89.2 / x1.380), within noise.
- The release gate now sanitizes the C ABI's stream / reuse / warm / lookup + draft / 9-row paths (E53): clean.
- G157d / G157e deprioritised [calc, research/n5/g157e_headroom.py on the G163 branch]: per-step hindsight choice between lookup and the draft +2.2-5.4%, adaptive draft K -1.7 to +2.1%, both within the simulator's error; the fresh workload (research/n5/a18/fresh_texts.json) checks the shipped policy instead.
- Next: G163 (serving: --spec-policy, queue 37), then G161 (T(8) = 20.2 ms against T(1) = 11.16 ms on the 3B: the verify pass's occupancy).

## Result: G163 (queue 37, 2026-11-06) [measured]
- carthage-server --spec-policy serves the recorded per-GPU-and-model policy: 3B held-out through /v1/completions plain 89.6 tok/s, policy 124.7 tok/s (x1.391; the C ABI's x1.380), every served answer equal to plain greedy's.
- The fresh set (out of sample): 3B -7:0 x1.258, -7:0:3 x1.425; 1.5B -7:0 x1.298, -7:0:3 x1.192. The per-model decision holds on both; the ratios are set-dependent (E60: the 1.5B copies heavily on summarize x4.0 and table_sort x2.8).
- Per prompt, the hybrid loses on free prose (3B story x0.89, held-out free_prose x0.98): the case a cost gate would cover (G157d), within the deprioritised headroom on these sets.
- Next: G161 (T(8) = 20.2 ms against T(1) = 11.16 ms on the 3B; +4% end to end needs T(8) ~17.8 ms).

## Result: queue 38 (2026-11-06) [measured]
- E60: the simulator on the fresh streams within 2% of queue 37's four measured ratios.
- G164: the 0.5B draft's decode token 2.994 ms under nsys (61% of the ceiling); its narrow shapes cost ~370 us (research/n5/FIXES.md G164). Each lever is priced in 3B-hybrid tok/s before CUDA: the draft at the 85% floor is worth +7.6% on the held-out 3B hybrid [calc].
- Next: D19 (the per-launch cost model, every dense family), then G165.
