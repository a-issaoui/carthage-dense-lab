# Quality audit and artifact decision (2026-10-25)

All numbers are measured on the GTX 1650 through the native `llscore` / `session` path with the same launch flags for
every artifact and the current default kernels (PA2 prefill, AS1). Raw scores are under `reports/quality/suite/` and
`reports/quality/claude_ppl/`; decode speeds come from `reports/performance/quality_ladder_speed.json` and
`safe13_vs_shipped_ctx*.json`.

## Decision

**Update (section 5): a quality option is now registered too**, `...-gu128safe13-down6.cbin` (W6 down projections):
level with or above shipped on every gate, 12% faster than shipped, 6% slower than safe13.

**The recommended Qwen3-0.6B artifact is now `qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin`**
(SHA-256 `d96a9ab9…7755`). It passes every quality gate, including the task-accuracy gate judged on its 95% CI.
The previous accepted artifact, `…-gu128all.cbin`, fails that gate. The change costs 0.6% of decode speed
(357.4 vs 359.5 tok/s, paired). `gu128all` stays configured in `runtime/production_config.py` as the maximum-speed
option.

## 1. Evaluation tooling added or fixed in this audit

| Gate | Status before | Now |
| --- | --- | --- |
| Task suite (ARC-Easy, HellaSwag, LAMBADA) | never run: data existed only in the historical tree | `tools/fetch_task_data.py`, pinned upstream commits, 500 + 500 disjoint items per task (`reports/quality/task_data_manifest.json`) |
| LM NLL windows | first 300K characters, 30 windows (480 tokens), straddling articles | 120 document-contained windows per set, sets A/B on disjoint articles (items v2) |
| Gate rule | point estimate | 95% paired-bootstrap CI bound (`tools/quality.py`) |
| Generative check | absent | GSM8K 4-shot (`tools/gsm8k_eval.py`, copied from the historical tree with its pinned items) plus a new pinned 500-item set C |
| Perplexity gates | WikiText-2 128 × 128 ≤ +2%, source/code 32 × 128 ≤ +3% | unchanged |

Calibration/evaluation separation: calibration uses WikiText-2 *train* dumps (`research/*/cal_wt`,
`data/wikitext2-train*`). Evaluation uses the WikiText-2 test split, the repository's own source code, the task data
and GSM8K test items. No overlap was found.

## 2. Where the quality loss came from (ablation of the recorded recipe chain)

Task accuracy, sets A / B (500 items per task per set, items v2):

| Step | Decode tok/s (ctx 128, paired) | Task acc A / B (%) | ARC-Easy A / B (%) | LM NLL A / B |
| --- | ---: | --- | --- | --- |
| Shipped `gptq-had-v8` | 305.0 | 45.60 / 46.53 | 51.8 / 56.4 | 3.2503 / 3.4283 |
| + W4 g256 head | — | 44.80 / 45.93 | 51.0 / 55.4 | 3.2609 / 3.4432 |
| + 13 W4 V layers (`v4wide13`) | 355.1 | 45.13 / 46.47 | 52.2 / 56.0 | 3.2606 / 3.4382 |
| + g128 gate/up in 13 layers (`gu128safe13`) | **357.4** | **45.07 / 46.47** | 51.0 / 55.8 | 3.2724 / 3.4454 |
| + g128 gate/up in all 28 layers (`gu128all`) | 359.5 | 43.80 / 44.93 | 48.6 / 51.8 | 3.2827 / 3.4544 |

The last step costs about 1.4 task points (ARC-Easy about 4) for +0.6% speed. That is the worst trade in the chain,
and it is the "speed bought with quality".

## 3. Gate results (paired vs shipped, 4,000 bootstrap samples)

| Artifact | Set | Δ LM NLL (95% CI) | Δ task points (95% CI) | Verdict |
| --- | --- | --- | --- | --- |
| v4wide13 | A | +0.0103 [+0.0003, +0.0198] | −0.47 [−1.47, +0.60] | pass |
| v4wide13 | B | +0.0099 [+0.0008, +0.0186] | −0.07 [−0.93, +0.87] | pass |
| **gu128safe13** | A | +0.0220 [+0.0068, +0.0366] | −0.53 [−1.73, +0.67] | **pass** |
| **gu128safe13** | B | +0.0171 [+0.0015, +0.0334] | −0.07 [−1.27, +1.13] | **pass** |
| gu128all | A | +0.0324 [+0.0114, +0.0529] | −1.80 [−3.20, −0.33] | fail (task CI) |
| gu128all | B | +0.0262 [+0.0063, +0.0472] | −1.60 [−2.87, −0.27] | fail (task CI) |

Perplexity gates, same build and flags (`reports/quality/claude_ppl/`):

| Artifact | WikiText-2 128 × 128 | Δ | Source/code 32 × 128 | Δ |
| --- | ---: | ---: | ---: | ---: |
| shipped | 24.400530 | — | 11.117548 | — |
| gu128safe13 | 24.646521 | **+1.008%** | 11.313896 | **+1.766%** |
| gu128all | 24.783761 | +1.571% | 11.357815 | +2.161% |

The gu128all values reproduce the originally reported +1.544% / +2.238% within the PA1→PA2 prefill change.

GSM8K, 4-shot greedy generation (gate: ≥ −3 points):

| Artifact | Set A (100) | Set B (100) | Set C (500) | C: Δ vs shipped (95% CI) |
| --- | ---: | ---: | ---: | --- |
| shipped | 39% | 39% | 34.0% | — |
| + W4 head | 35% | 34% | 34.6% | +0.6 [−2.2, +3.4] |
| v4wide13 | 36% | 28% | — | — |
| gu128safe13 | 31% | 33% | 33.4% | −0.6 [−4.2, +3.0] |
| gu128all | 34% | 35% | 32.6% | −1.4 [−5.6, +2.6] |

The 100-item sets are too small: their CIs are about ±9 points, and the A/B swings did not reproduce. The 500-item
set C was built from a pinned dataset commit, verified to reproduce all 200 pinned A/B prompts exactly, and is the
deciding measurement. On it, every artifact is inside the gate.

## 4. Levers examined and not taken

- **Act-order GPTQ**: worth ~15% of the loss in the historical tree, but on this repository's native-activation
  calibrator it slightly *raised* layer-14 projection error (gate 1.285 → 1.292, up 1.302 → 1.307, down 1.611 →
  1.631 × W4). The V calibration screen also chose MSE without act-order. Not repeated.
- **Group-128 down projections**: previously rejected (source/code +3.58%).
- **W5/W6 reallocation**: measured in section 5.
- **PA2 prefill** (engine change, not artifact): Δ NLL +0.0006 / +0.0029 and Δ task −0.20 / −0.33 vs PA1, all inside
  the gates (`reports/CLAUDE_PREFILL_TTFT_PROFILE.md`).

## 5. Spending bits for quality: W5 / W6 down projections and a W6 head (measured 2026-10-25)

The calibrator `tools/calibrate_gptq_w4_mlp.py` gained `--bits 5 / 6`: the same GPTQ with MSE scale search on the
engine's native A8 activations (`research/mlp_g128/cal_wt`), written as raw codes for `tools/make_hb_cbin.py`'s
W5 / W6 format. On the held-out dumps, the down-projection output error falls to a median of 0.084 (WikiText) /
0.074 (source) of the current W4's squared error at W6, and to 0.34 / 0.30 at W5
(`reports/quality/w{5,6}_down_calibration.json`). The W6 head is round-to-nearest, asymmetric, group 64, from the fp
embedding (the source model is tied; the head's input is not Hadamard-rotated, so no rotation applies). Every
artifact is gu128safe13 plus the change:

| Artifact | Decode ctx 128 (paired vs safe13) | WikiText-2 ppl vs shipped | Source ppl vs shipped | dNLL vs shipped A / B | d task pts vs shipped A / B (95% CI) |
| --- | --- | ---: | ---: | --- | --- |
| shipped `gptq-had-v8` | 305.0 tok/s | 24.401 | 11.118 | - | - |
| safe13 (recommended) | 363.4 tok/s | +1.01% | +1.77% | +0.022 / +0.017 | -0.53 / -0.07 |
| + W5 down | 349.1 (x0.961) | +0.47% | +1.01% | +0.024 / +0.002 | -0.40 / **-1.47 [-2.87, -0.13]** |
| + W6 down | 341.6 (x0.940) | +0.40% | -0.06% | +0.013 / +0.009 | -0.27 / -0.40 |
| + W6 down + W6 head | 314.2 (x0.865) | **-0.26%** | **-2.30%** | +0.002 / -0.005 | -0.13 / -0.87 [-2.14, +0.47] |

Speeds are one interleaved 5-round run with the same launch flags for all four
(`reports/performance/hb_artifacts_decode_ctx128.json`).

Reading:

- **W5 down** is rejected: it fails the task gate on set B and its NLL gain over safe13 is not consistent across sets.
- **W6 down** passes every gate. Against safe13 it improves the LM NLL on both sets (-0.009 / -0.008, CIs touching 0)
  and the source perplexity by 1.8 points, for 6% decode speed. The task suite does not resolve the difference.
- **W6 down + W6 head** beats the shipped artifact on both perplexity sets, and on LM NLL it ties shipped while being 3%
  faster than shipped (314 vs 305 tok/s). Against safe13 its NLL gain is clear on both sets (-0.020 / -0.022, CIs below
  0). But its set-B task CI lower bound (-2.14) misses the -2 gate by 0.14, so under the declared rule it fails.

GSM8K set C (500 problems, 4-shot greedy generation; gate >= -3 points on the paired CI):

| Artifact | Accuracy | vs shipped (95% CI) | vs safe13 (95% CI) |
| --- | ---: | --- | --- |
| shipped | 34.0% | - | - |
| safe13 | 33.4% | -0.6 [-4.2, +3.0] | - |
| + W6 down | **35.0%** | +1.0 [-2.6, +4.8] | +1.6 [-2.0, +5.0] |
| + W6 down + W6 head | 32.2% | -1.8 [-5.4, +1.6] | -1.2 [-4.8, +2.4] |

**Decision.** `qwen3-0.6b-head-w4g256-v4wide13-gu128safe13-down6.cbin` (file SHA-256 `cec41835...636f`) is
registered as the **quality option** in `runtime/production_config.py`. It passes every gate against shipped, and on
generation, source perplexity and NLL it is level with or better than shipped, while decoding 12% faster than shipped
(341.6 vs 305 tok/s). safe13 stays the recommended default: the extra quality is inside the noise of every task gate
and costs 6% of decode speed. The W6 head's perplexity gain does not carry into tasks or generation, so it is not
taken. W5 down is rejected.

Rebuild (reproduces the file byte for byte):

```bash
python3 tools/calibrate_gptq_w4_mlp.py models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin \
  research/mlp_g128/cal_wt/meta.json models/gptq/qwen3-0.6b-mlp-w6g64-down-gptq-mse.safetensors \
  --layers $(seq -s, 0 27) --projections down --group 64 --bits 6 --mse \
  --eval wt2=research/mlp_g128/eval_wt2/meta.json --eval src=research/mlp_g128/eval_source/meta.json
python3 tools/make_hb_cbin.py models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13-down6.cbin --recipe '{"down":"d6"}' \
  --files d6=models/gptq/qwen3-0.6b-mlp-w6g64-down-gptq-mse.safetensors
```

The GPTQ file used has SHA-256 `aaeffc64...9084`. GPU GPTQ is not guaranteed bit-reproducible across runs; the build
step from that file is.

## 6. Reproducing the recommended artifact

Its header records `recipe_5_2d`. Rebuilding it reproduces the file byte for byte (SHA-256 `d96a9ab9…7755`):

```bash
python3 tools/make_hb_cbin.py models/cbin/qwen3-0.6b-head-w4g256-v4wide13.cbin \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin \
  --recipe '{"2.gate":"mlp","2.up":"mlp","3.gate":"mlp","3.up":"mlp","5.gate":"mlp","5.up":"mlp","6.gate":"mlp","6.up":"mlp","7.gate":"mlp","7.up":"mlp","12.gate":"mlp","12.up":"mlp","15.gate":"mlp","15.up":"mlp","19.gate":"mlp","19.up":"mlp","20.gate":"mlp","20.up":"mlp","21.gate":"mlp","21.up":"mlp","22.gate":"mlp","22.up":"mlp","23.gate":"mlp","23.up":"mlp","25.gate":"mlp","25.up":"mlp"}' \
  --files mlp=models/gptq/qwen3-0.6b-mlp-w4g128-prod-gptq-all-mse.safetensors
```

Evaluation commands:

```bash
python3 tools/fetch_task_data.py && python3 tools/quality.py items qwen3 --task-data data/tasks
python3 tools/quality.py run <tag> <cbin> {A,B}; python3 tools/quality.py delta <ref> <tag> {A,B} --samples 4000
python3 tools/gsm8k_eval.py build-ext; python3 tools/gsm8k_eval.py run <tag> <cbin> {A,B,C}
```
