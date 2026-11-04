# N5-Q: the quality model (2026-11-03, user: "can we model quality mathematically ... do it")

The quality half of the Carthage model. The same rule applies as for speed: predict [calc], measure [measured],
compare, and the gates decide. Code: tools/quality_model.py; tests: tests/test_quality_model.py (CPU).

## Level 3: gate power (BUILT, validated)
- **Model:** a paired 0 / 1 gate (GSM8K) over n items, with discordance rate p_d (the share of items the two arms score
  differently).
  - The mean difference has SE = sqrt((p_d - delta^2) / n).
  - The 95% CI half-width is 1.96 SE.
  - The minimum detectable effect at 80% power is MDE80 = 2.80 sqrt(p_d / n).
- **Validation (19 measured comparisons, `quality_model.py power`):** the analytic CI half-width is within 6% of the
  bootstrap's in every row.

  | comparison | n | p_d | delta (pts) | CI half, analytic / bootstrap | MDE80 |
  |---|---:|---:|---:|---|---:|
  | 1.5B PA1 vs PA2, A | 100 | 0.050 | -3.0 | 4.34 / 4.50 | 6.3 |
  | 1.5B PA1 vs PA2, B | 100 | 0.060 | +2.0 | 4.78 / 5.00 | 6.9 |
  | 1.5B PA1 vs PA2, A+B | 200 | 0.055 | -0.5 | 3.25 / 3.25 | 4.6 |
  | 0.6B accepted vs safe13, A | 100 | 0.210 | -3.0 | 8.96 / 9.00 | 12.8 |
  | 0.6B accepted vs safe13, C | 500 | 0.208 | +0.8 | 4.00 / 4.00 | 5.7 |
  | 0.6B shipped vs accepted, A+B+C | 700 | 0.220 | -2.3 | 3.47 / 3.43 | 5.0 |
  | 0.6B shipped vs safe13, A+B+C | 700 | 0.181 | -2.4 | 3.15 / 3.14 | 4.5 |
  | 0.6B stage1_head vs stage2_v4, A+B | 200 | 0.095 | -2.5 | 4.26 / 4.25 | 6.1 |

- **What it shows:**
  - A numerics change (PA2 reassociation) flips about 5% of GSM8K answers; a different quantization recipe flips
    about 20%.
  - **Finding (gate design), for the user's decision:** the declared GSM8K rule is a point estimate >= -3.0 points.
    On a 100-item set and a recipe change (p_d ~0.21), SE ~4.6 points [calc]:
    - a truly neutral recipe fails it P(Z < -0.65) = ~26% of the time;
    - a recipe that truly costs 5 points passes P(Z < 0.43) = ~67% of the time.
  - On a numerics change (p_d ~0.05), the false-fail rate is ~9%.
  - Only set C (500 items) or the pooled 700 resolve ~5 points. Proposed (not applied): judge recipe changes on
    A+B+C (or C) with the CI, and keep 100-item sets for numerics changes. The declared gates are unchanged until the
    user decides.

## Level 1: recipe quality from the weights (BUILT; valid for rotated recipes; queues 03 / 07)
- **Error term:** each linear's relative output-error energy on calibration activations,
  e = tr(dW H dW^T) / tr(W H W^T), with H = X^T X at the linear's input.
  - H comes from the fp16 reference on 32 x 512 tokens of the source corpus, disjoint from the WikiText-2 scoring items.
  - The basis is unrotated: the block Hadamard is its own inverse.
  - The embedding's error is weighted by token frequency.
- **Prediction:** dNLL_weights ~ sum over roles of s_role x E_role, where E_role is the role's e summed over layers.
  - One sensitivity per role (q k v o gate up down head embed), fitted from the Q1 restoration budget of the
    recommended artifact (reports/quality/Q1_ERROR_BUDGET.md: the per-role restorations sum to 108% of the gap, so
    additivity is a fair first assumption).
- **The test (out of sample):** the other 16 Qwen3-0.6B artifacts cbin_sim emulates (W4 / W5 / W6 / W8, GPTQ and RTN,
  with and without Hadamard; groups 64 / 128 / 256).
  - Measured cost = 1000 log(cbin_sim ppl / reference ppl), the reference having every weight type at fp16 with int8
    activations kept.
  - Target: median error <= 15% and the right ranking (Spearman).
- **If it holds:** recipes can be ranked before they are built, by their predicted millinats against their bytes and
  speed. Only the top ones get converted and gated.
- **Result (queue 03, research/n5/results/quality/validate.txt and validate2.txt, measured):**
  - The 15 Hadamard-rotated artifacts out of sample: Spearman 0.986, median |error| 1.61 mnats.
  - The 11 with a measured cost >= 5 mnats: median |error| 4.5%, within the 15% target. The ranking is right.
  - Two misses beyond 15%, model bugs not yet explained:
    - qwen3-0.6b-r52d-v6d6k6h6: predicted 24.4, measured 19.6 (+24%);
    - the r52d family as a whole is over-predicted by 1.4-4.8 mnats (6-bit, GPTQ). My scale hypothesis (a sensitivity
      fitted at W4's error scale overstates small errors) was weakly supported (corr 0.38).
    - **Queue 09 measured r52d-v6d6k6h6's per-role restoration budget** (research/n5/results/q09/d1_*.json). The
      single restorations sum to 20.73 mnats against a total of 19.59, so the roles add within 6%. Per role,
      measured / predicted is q 0.32, k 5.0, v 0.94, o 0.72, gate 1.00, up 1.06, down 0.86, head 2.5, embed 0.32.
      A role's sensitivity per unit E is therefore not a constant across recipes: the k's is ~210 here and 42 on the
      fitted artifact. E, weighted on the input side by H only, does not carry the error direction. The fix is planned
      in FIXES.md D1: D2's output-side e', and a layer-location test.
  - Below 5 mnats (the W8 recipes) the absolute error is <= 1.9 mnats, the resolution of this measurement.
  - **The outlier, qwen3-0.6b-gptq-w4** (predicted 53.5, measured 98.2, -46%), is the only unrotated artifact. My first
    explanation was that its cost was measured against the rotated reference, so it included extra int8-activation
    loss. **Queue 07 refuted that:** its own unrotated reference has ppl 20.993, against 20.972 rotated (+1 mnat).
    The miss is a real model bug.
    - New hypothesis, untested: e weighs the output error the same in every direction. That holds after the rotation,
      which spreads the error, but not without it: the error then concentrates in outlier channels that later layers
      amplify.
    - The test: an output-side factor, e' = tr(G dW H dW^T) / tr(G W H W^T), with G the covariance of the loss
      gradient at the linear's output (a few backward passes on the calibration text). See FIXES.md D2.
    - Until then the predictor is valid for rotated recipes only.
  - **Use:** rank rotated recipes before building them, to about 5% or 2 mnats. The gates still decide.

## Level 2: greedy flips (BUILT, validated given s)
- **Model:** a greedy token flips when the perturbation of its top-2 logit gap exceeds the reference's margin m.
  P(flip) = Phi(-m / s), with s the spread of the gap perturbation.
- **Test:** predicted vs measured teacher-forced agreement with the fp16 reference, for every artifact on 64 items.
  Next link, if it holds: s from level 1's error energy, so that agreement is predicted with no run at all.
- **Result (queue 03, 17 artifacts, 64 items each, measured):** the predicted flip rate (1 - agreement) is within a
  median 5.1% of the measured one, max 11.6% (<= 0.8 points), slightly high (+3.9% on average). The margin
  distribution plus a Gaussian gap perturbation explains which tokens flip.
  - **Caveat:** s was measured on the same run (gap_noise_sd), so this validates the flip mechanism, not a prediction
    from the weights.
- **s from E (N5 D3, research/n5/quality_validate.py, validate3.txt; a fit, out of sample by leave-one-out):** over
  the 13 rotated artifacts with a predicted cost >= 5 mnats, s = 0.0782 pred^0.569 (pred = level 1's
  sum s_role E_role). The exponent is near the 1/2 that s^2 proportional to the cost implies. Leave-one-out: median
  |error| 2.5%, max 15.1% (r52d-all6h6, pred 6.9). The set counts r52d-all5h6 and its -nonseq twin, whose numbers are
  identical; without the twin, the max is 17.5%, beyond 15%.
  - **Below 5 mnats the law fails:** the W8 recipes have s 0.13-0.14 at 0.7-0.8 mnats, above it (-11% to -17% at
    b = 0.39 over all). A noise floor s^2 = s0^2 + c pred was tested and refuted (W8 misses of 24-38%).
  - **Not yet end to end:** predicting agreement from E needs the reference's per-token margins, and the flip files
    store only their median. The plan is in FIXES.md D3.

## Limits (unchanged)
- Task accuracy is not reliably predictable from NLL: multi-step generation amplifies small errors. The GSM8K gate
  stays.
- The model ranks and sets expectations; the measured gates decide.
- Calibrated for Qwen3-0.6B first. Qwen2.5 needs cbin_sim's emulation extended (biases, an untied head).
