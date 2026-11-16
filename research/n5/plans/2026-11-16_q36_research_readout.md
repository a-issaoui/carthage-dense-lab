# Research read-out: hybrid Gated DeltaNet + fine-grained MoE (qwen3_5_moe) on a 4 GB GPU

2026-11-16. Source depth: abstracts read for every paper below (isearch); no paper read in full. Each lever is a
hypothesis until Carthage measures it. Numbers from papers are theirs, on their hardware.

## What the literature says, by lever

| # | Lever | Evidence | Numerics tier | Fit for Carthage |
|---|---|---|---|---|
| 1 | Recurrent-state snapshots for prompt reuse | llama.cpp issue 22746: Qwen3.6 forces a full prompt re-process when the cache lacks state checkpoints; a fork later added "recurrent state shrink/expand for prompt cache". One checkpoint is tens of MiB (49 MiB quoted for the 4B; ours 62.8 MiB [calc]) | byte_identical | Already in the plan (host snapshot ring). Largest E2E lever: a DeltaNet state cannot be rolled back like KV rows |
| 2 | Eviction by next use, routing untouched | 2611.15842: farthest-next-use eviction copies 2.1x fewer experts than LRU at zero quality loss, within 3.5% of optimal; 16 tokens of future demand recover 96%, past counts only 27%. Every policy that pins an expert set costs >= 0.067 nats | byte_identical | Prefill: a group's routing is known before its experts run, so exact next-use is free. Decode: needs lookahead (draft tokens, lever 5) |
| 3 | Measure routing locality before sizing the cache | 2505.16056: local routing consistency varies widely across 20 MoE models (metrics SRP, SCH); 2608.18261: training routers for locality is a pre-registered negative result, decode matches a byte model | none (study) | Offline study on the oracle with tools/moe_route_stats.py, before any cache code |
| 4 | Static mixed precision per expert | DynaExq 2511.15015 (hot experts high precision, cold low); GEMQ 2605.23078 (global LP on quantisation error, router fine-tune); MoPEQ 2509.02512; QuantMoE-Bench 2406.08155 | precision | Converter picks widths from a sensitivity table + routing hotness. HOBBIT's (2411.01433, up to 9.93x) swap-on-cache-miss is rejected: numerics would depend on cache state |
| 5 | Speculative decoding, exact under greedy | 2610.38981: fine-grained sparse MoEs speed up more than predicted at low batch (routing overlap across draft tokens, L2 absorbs co-routed reads); 2607.12696: pick drafts that reuse experts, up to 1.62x | byte_identical output (greedy verify) | KAT has no MTP head, so the drafter is prompt-lookup / n-gram (code edits repeat file text). DeltaNet state needs a pre-draft copy and a replay of accepted tokens |
| 6 | Token-adaptive expert skipping | ACE 2609.05228: training-free, calibration-free, evaluated on Qwen3.6-35B-A3B itself, offline tables + router gates, top-1 always kept; MoBiLE 2510.12357: half the experts for unimportant tokens, 1.60-1.72x on a consumer GPU | precision (deterministic: tables + gates) | Cuts expert bytes per token directly, which is what bounds decode. Gated by perplexity and E2E-2 |
| 7 | Recurrence is the quantisation-sensitive part | Quamba 2410.13229: the linear recurrence has highly sensitive feature maps and large output outliers; PTQ4VM, QMamba agree for vision | supports plan | State stays fp32; DeltaNet projections and gates get more bits; a long-context perplexity gate catches accumulated error |
| 8 | Chunkwise-parallel delta rule for prefill | 2406.06484 (the training-time algorithm), 2412.06464 | reassociation vs token-by-token | Plan draft says one rule for prefill and decode. Open: A/B the chunkwise form for prefill speed against exact state equality |
| 9 | Trained expert predictors / prefetch | ExpertFlow 2410.17954, ProMoE 2410.22134, pre-attention 2511.10676, APEX 2608.11688; MoBiLE reports predictors weaken on fine-grained experts | byte_identical | Low priority: 256 experts is the fine-grained case, and lever 2 gets most of the gain without a predictor |

## Ranking for this hardware (experts in host RAM, PCIe copies, single-channel DDR4)
1. Snapshots (1): correctness of reuse, removes whole re-prefills.
2. Locality study (3) then next-use eviction in prefill (2): cheap, exact.
3. Converter sensitivity table with per-class and per-expert widths (4, 7): quality at the same bytes, or fewer bytes.
4. Prompt-lookup speculative decoding (5): exact, and it supplies the lookahead that lever 2 needs in decode.
5. Expert skipping (6): largest possible decode gain, but it changes numerics; last, behind its gates.
6. Chunkwise prefill (8): decided by its A/B.

## Not adopted
- Pinning or retraining routing for locality (2611.15842, 2608.18261: costs quality or does not work).
- HOBBIT-style precision swaps on a cache miss (transient-state numerics).
- Expert pruning / merging (2402.14800, 2407.00945, EMNLP 2025.820): removes capacity for all tasks; skipping is the reversible form.
