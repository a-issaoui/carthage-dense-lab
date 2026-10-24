# Fixed-codebook W3-LUT screen and four-idea audit

Date: 2026-10-20  
Hardware: GTX 1650 TU117, SM 7.5  
Baseline candidate: `qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin`

## Decision

**NO-GO on fixed scalar W3-LUT and no CUDA kernel implementation.**

The format meets the storage target at 3.5002 serialized bits/weight, and a
Gaussian/empirical LUT improves over uniform W3. It remains far from the exact
serialized shipped-W4 reconstruction error across representative layers and
projection types. Full-Hessian GPTQ does not close the gap on the representative
layer-14 down projection.

No NCU profile was run for W3-LUT because no W3-LUT CUDA inference kernel was
built after the offline quality gate failed. Profiling the existing uniform-W3
kernel or the W4 engine would not measure this rejected representation.

## Audit of the proposed four-step blueprint

### 1. W4 group-128 body: already completed

The current promoted artifact already uses production-activation GPTQ group-128
for every gate/up projection. It measures 359.6 tok/s versus 304.1 tok/s shipped,
with +1.544% WikiText-2 perplexity and +2.238% source/code perplexity.

The proposed all-MLP conversion was also measured. Adding group-128 down
projections increased source/code perplexity by 3.58%, above the 3% gate, so the
accepted artifact keeps down projections unchanged. `make_hb_cbin.py` already
reads and validates the group value from safetensors metadata; the stated
hardcoded-group defect is stale.

Evidence: `reports/W4_GROUP128_BODY_REPORT.md`.

### 2. Head chunk-split/active-warps: already implemented and measured

`CARTHAGE_HEAD_CHUNK_SPLIT` implements the proposed 16-chunk/eight-warp path and
is checked against the normal head in the reference suite. Its paired results:

| Head group | Normal | Chunk-split | Outcome |
| ---: | ---: | ---: | --- |
| 256 | 362.5 tok/s | 315.1 tok/s | -13.1%, reject |
| 512 | 360.9 tok/s | 346.6 tok/s | -4.0%, reject |
| 1,024 | 351.7 tok/s | 358.2 tok/s | +1.8%, locally useful |

The simpler active-warp specialization also exists. It is neutral at group 256
(355.3 versus 355.4 tok/s) and helps larger groups, but the best quality-safe
group-1024 composition still measures 358.4 tok/s versus 359.6 tok/s for the
promoted group-256 artifact. Therefore no large-head-group variant replaces the
current model.

Raw data:

- `reports/performance/ha2_largegroup_screen_128_256.json`
- `reports/performance/ha3_active_warps_paired_128_512.json`
- `reports/performance/head1024_safe13_vs_head256_guall_paired_128_512.json`

The suggested TRI mixed-group change is not needed by the promoted artifact:
Q/K/V retain compatible group sizes. The current launcher correctly refuses a
mixed-group fusion and falls back to separately correct kernels. Adding a new
fusion before a quality-passing Q/K group-128 candidate exists would expand the
tested surface without improving the accepted model.

### 3. Prompt/context n-gram verification: already falsified

Measured R=4 verification needs at least 2.317 output tokens per pass to reach
500 tok/s with a zero-cost proposer. The prompt-lookup test produced roughly
1.05 tokens/pass on six code prompts. The larger global n-gram feasibility
screen produced at best 1.0145 tokens/pass for 2-grams; 3-grams produced 1.0026,
and longer n-grams produced 1.0. This is insufficient even before lookup cost.

Evidence:

- `reports/W4_VPROJ_TRI2_PHASE_REPORT.md`
- `reports/performance/speculation/global_ngram_feasibility.json`

### 4. Fixed-codebook W3-LUT: newly measured here

## W3-LUT serialized format and correctness

`research/w3/w3c/lut_format.py` implements:

- 32 three-bit indices per 12 logical bytes using the existing coalesced
  six-word-per-64 CUDA layout;
- a global eight-entry signed-int8 codebook in the artifact header;
- FP16 scale and offset per output-row/input-group;
- deterministic atomic serialization/deserialization;
- exact code/metadata roundtrip checks;
- activation-diagonal alternating affine fitting; and
- full-Hessian GPTQ error feedback with static groups under act-order.

The fixed header is charged in reported storage. Five unit tests cover Gaussian
and empirical codebook determinism, exact serialization, all metadata
constraints, constant groups, activation weighting, and deterministic
full-Hessian GPTQ.

One implementation claim in the proposal is incomplete: CUDA `PRMT` can select
four LUT bytes after four indices occupy selector nibbles, but extracting
arbitrary three-bit indices spanning a 96-bit packed unit still requires shifts,
masks, and cross-word handling. A future kernel would have to measure that cost;
it cannot count LUT expansion as one instruction total.

## Five-layer real-weight screen

Evaluation layers: 0, 7, 14, 21, 27.  
Codebook-training layers: 1, 8, 15, 22, 26.  
Projections: gate, up, down (15 tensors, 47,185,920 weights).  
Calibration: 4,096 exact production A8 rows per stage.  
Evaluation: document-disjoint WikiText-2 and source/code production A8 dumps.

All candidates were serialized, read back, and evaluated using the recovered
codes and FP16 metadata. The empirical codebook learned from 1.5 million
normalized rotated weights was `[-127,-80,-45,-15,15,45,80,127]`.

| Candidate | Serialized bpw | Source error / W4 | WikiText-2 error / W4 | Median tensor ratio | Worst tensor ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform W3 affine | 3.5002 | 6.11x | 23.13x | 9.84x | 62.36x |
| Gaussian W3-LUT | 3.5002 | **5.52x** | 20.67x | **9.00x** | 56.54x |
| Empirical W3-LUT | 3.5002 | 5.54x | **20.64x** | 9.01x | **56.11x** |

The LUT improves the uniform candidate by roughly 9-11%, but the remaining gap
is an order of magnitude too large for a credible complete-model integration.

Raw report: `reports/artifacts/w3_lut_mlp5_screen.json`  
Raw log: `reports/artifacts/w3_lut_mlp5_screen.log`  
Serialized artifacts: `research/w3_lut/mlp5/`

## Full-Hessian GPTQ-LUT check

The strongest candidate was then tested on layer 14 `down_proj` with the full
3,072 x 3,072 calibration Hessian, static-group activation ordering, six affine
fit iterations, and GPTQ cross-column error propagation.

Artifact:

- path: `research/w3_lut/gptq_l14_down_empirical.w3lut`;
- SHA-256: `b83ee17fc9c4897a3ec8576ca4943c5a4cf0f5981a24dc52554cf1b49529cfc0`;
- serialized bytes: 1,376,336;
- effective storage: 3.50020 bpw.

| Domain | W3-LUT relative squared error | Shipped W4 relative squared error | Ratio |
| --- | ---: | ---: | ---: |
| WikiText-2 | 0.018536 | 0.003239 | **5.72x** |
| Source/code | 0.051219 | 0.010141 | **5.05x** |

Full-Hessian feedback helps the WikiText-2 result relative to the diagonal LUT
fit, but it does not approach the 1.5x W4 screening gate and worsens the source
result. The candidate therefore stops before kernel implementation.

Raw report: `reports/artifacts/w3_lut_gptq_l14_down.json`  
Raw log: `reports/artifacts/w3_lut_gptq_l14_down.log`

## Decision gates

| Gate | Target | Result | Verdict |
| --- | ---: | ---: | --- |
| Serialized storage | <=3.75 bpw | 3.5002 bpw | PASS |
| Aggregate held-out error | <=1.5x shipped W4 | 5.52-20.67x | FAIL |
| Worst tensor/domain error | <=2x shipped W4 | 56.11x | FAIL |
| Full-Hessian representative error | <=1.5x shipped W4 | 5.72x | FAIL |
| CUDA correctness/performance | only after quality screen | not built | NOT RUN |
| Complete-model perplexity/tasks | only after projection screen | not integrated | NOT RUN |

## Conclusion

The four-item proposal contains one successful direction, two already measured
negative directions, and one newly falsified direction:

1. Group-128 gate/up W4 is already promoted.
2. Chunk split/active warps do not beat the promoted composition.
3. N-gram proposal acceptance is far too low.
4. Fixed scalar W3-LUT is better than uniform W3 but still far worse than W4.

Further work should not tune another scalar W3 codebook. A sub-W4 direction now
needs a fundamentally richer representation—block/vector quantization with
recovery training—or the project should move to a trained in-family speculative
proposer/regular distilled model. Either must pass an offline quality or
acceptance screen before receiving a CUDA implementation.

## Reproduction

```bash
python3 -m pytest -q tests/test_w3_lut_format.py

CUDA_LAUNCH_BLOCKING=1 python3 tools/screen_w3_lut_mlp.py \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin \
  research/mlp_g128/cal_wt/meta.json research/w3_lut/mlp5 \
  --eval wt2=research/mlp_g128/eval_wt2/meta.json \
  --eval source=research/mlp_g128/eval_source/meta.json \
  --layers 0,7,14,21,27 --projections gate,up,down \
  --codebook-layers 1,8,15,22,26 --samples 1500000 --iterations 6 \
  --report reports/artifacts/w3_lut_mlp5_screen.json

CUDA_LAUNCH_BLOCKING=1 python3 tools/screen_w3_lut_gptq.py \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin \
  research/mlp_g128/cal_wt/meta.json \
  research/w3_lut/gptq_l14_down_empirical.w3lut \
  --eval wt2=research/mlp_g128/eval_wt2/meta.json \
  --eval source=research/mlp_g128/eval_source/meta.json \
  --layer 14 --projection down --iterations 6 --damp 0.01 \
  --report reports/artifacts/w3_lut_gptq_l14_down.json
```
