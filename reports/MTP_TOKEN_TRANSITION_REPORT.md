# Token-conditioned low-rank MTP feasibility

Date: 2026-10-20  
Status: **NO-GO; no speculative CUDA runtime implemented**

## Question

Can a small EAGLE-like transition use the production residual and the exact next input token's embedding to predict the
next production residual well enough to serve as a speculative proposer?

This is stronger than the earlier rank-256 MTP screen, which predicted future hidden states from the current hidden
state alone and achieved 15.3% first-horizon agreement.

## Exact data and head semantics

- Model: `models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin`
- Model SHA-256: `cc172c26572135bd24ae15bd34c105d1f9e91c4e96f9cc148f364885c128ef34`
- Native dumps contain every layer residual from the promoted quantized engine.
- Inputs are the final residual at position `t` and the exact serialized W8 embedding of input token `t+1`.
- Targets are the final residual at `t+1` and the argmax from the exact serialized CUDA W4 head.
- Every dump file, model hash, layout and finite-value invariant is revalidated by the consumer.
- The differentiable dequantized-head surrogate matched the exact CUDA head argmax on 128/128 checked rows.

Calibration consists of 4,080 WikiText transitions plus 4,080 source/code transitions. Source evaluation uses item
rows 16-19 while source calibration uses rows 0-15, enforced by the new deterministic `--skip` capture option.

## Model and training

The transition is:

`h[t+1] ~= h[t] + Down(SiLU(Up([LayerNorm(h[t]), LayerNorm(embed(token[t+1]))])))`

At rank 256 it has 786,432 weights (1.5 MiB at FP16). It was trained for 20 epochs with exact future-head argmax
cross-entropy plus 0.1 times relative hidden-state MSE. This is an optimistic teacher-forced one-step screen. It is
not autoregressive prefix acceptance and it is not a speed measurement.

## Result

| Held-out domain | Copy-current-hidden baseline | Rank-256 transition | Required region |
| --- | ---: | ---: | ---: |
| WikiText-2 | 7.84% | **29.02%** | roughly 75-80% first draft |
| Source/code, document-disjoint | 4.61% | **37.16%** | roughly 75-80% first draft |

The final training cross-entropy is 0.1705, but held-out hidden cosine is only 0.542 on WikiText and 0.574 on source.
The transition learned calibration labels without reconstructing a transferable future state.

Using the previously measured roughly 3.7 ms two-row verifier, even 37.16% acceptance and **zero proposer cost** imply
only about `(1 + 0.3716) / 0.0037 = 371 tok/s`. A real proposer is slower. Therefore this model cannot reach 500
tok/s and does not justify runtime integration, sanitizer, Nsys or NCU work. No inference kernel was created.

## Debug controls

Before the real run, a rank-32/one-epoch smoke test exercised the complete serialized path and produced finite results.
The real mixed-domain run preserved deterministic seeds and exact model/dataset hashes. Data-only/training work does
not receive a meaningless NCU pass; NCU is required if a proposer kernel survives this offline gate.

## Raw artifacts

- `research/mtp/production_transition.py`
- `research/mtp/results/prod_transition_rank256_mixed_ce.json`
- `research/mtp/results/prod_transition_rank256_mixed_ce.pt`
- `reports/performance/speculation/prod_transition_rank256_mixed_ce.txt`
- `research/mtp/prod_gu128/{cal,cal_source,eval_wt2,eval_source_disjoint}/meta.json`
- `reports/debug/mtp_prod_transition_smoke.txt`

## Reproduction

```bash
python3 research/mtp/production_transition.py \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin \
  research/mtp/prod_gu128/cal \
  --cal-extra research/mtp/prod_gu128/cal_source \
  --eval wt2=research/mtp/prod_gu128/eval_wt2 \
  --eval source=research/mtp/prod_gu128/eval_source_disjoint \
  --rank 256 --epochs 20 --batch 64 --lr 0.001 --mse-weight 0.1 \
  --seed 20261020 \
  --out research/mtp/results/prod_transition_rank256_mixed_ce.json
```

## Decision

Do not implement this low-rank transition in CUDA and do not tune it on the same small calibration set. A future
speculative branch would require a materially stronger architecture and much larger target-greedy rollout training,
plus a compact output head. The next high-information experiment should remove repeated transformer work directly:
structured layer/width pruning with recovery distillation, screened before runtime integration.

