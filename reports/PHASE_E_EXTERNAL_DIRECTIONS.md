# Carthage Dense Lab — Phase E external-direction audit

Date: 2026-10-23 (Africa/Tunis)  
Repository: `/home/anarchy/Dev/nvidia`  
Production checkout `/home/anarchy/Dev/gpu`: read-only and unchanged

> Scope update: the project is an inference-only, reusable dense-model engine.
> Training, fine-tuning, QAT, recovery, distillation, and learned auxiliary
> models are excluded. Earlier training-oriented recommendations in historical
> reports are superseded by `docs/INFERENCE_ONLY_SCOPE.md`.

## Decision

**NO-GO on ADMM-Q W3 and oracle dynamic group sparsity.** Neither candidate
passes the projection-level falsification gate, so no new CUDA kernel or
complete-model artifact was built.

The current accepted Qwen3-0.6B artifact remains:

`models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin`

The new work confirms the Phase D diagnosis: body-weight traffic is the
bottleneck, but the proposed external methods do not yet provide a
quality-preserving, directly transferable way to remove those bytes on TU117.

## Evidence audit

The cited projects mix three fundamentally different evidence types. Their
headline numbers are not interchangeable.

| Direction | What the public artifact establishes | What it does not establish for Carthage/TU117 | Decision |
| --- | --- | --- | --- |
| [EVA](https://github.com/dbw6/Eva) | AQLM-checkpoint quality evaluation plus a hardware simulator for a specialized VQ architecture | No GTX 1650 CUDA kernel and no speed comparison with Carthage's DP4A W4 path; the documented optional algorithm run recommends a 24 GB+ GPU | Do not port; a new target-model VQ quality screen would have to pass first |
| [MicroScopiQ](https://github.com/gt-synergy-lab/MicroScopiQ-LLM-Quantization) | Public algorithm/format and RTL material for outlier-aware microscaling | No directly transferable SM75 W2A8 kernel or Qwen3-0.6B result under the present quality gates | Offline-only representation reference; training-dependent recipes are out of scope |
| [ADMM-Q](https://arxiv.org/abs/2605.11222) | Better Qwen3 W3/W2 PTQ than GPTQ in the paper, with explicit ADMM equations and hyperparameters | No public LLM implementation found; published W3A16 results are on models starting at 1.7B, not this 0.6B W3A8 engine | Implemented as a paper-derived projection screen; failed |
| [MagnumQuant MQ3](https://github.com/warpfront/hipfire/blob/master/docs/QUANTIZATION.md) | AMD wire formats and HIP execution paths | The project's own documentation says historical MQ3 quality was gibberish at 0.8B; AMD wave/WMMA details do not transfer to SM75 | Closed for Qwen3-0.6B |
| ET-VK vector loading | Demonstrates a Vulkan-backend load-layout improvement | Carthage already issues `uint4` 128-bit weight loads; Phase D's geometry experiment gained only 0.513% end to end | Already exhausted |
| [Pipeline-Native Transformers](https://arxiv.org/abs/2608.23841) | CPU-first architecture/runtime co-design on newly trained pipeline-native/MoE models | Not a layout transformation of an existing dense Qwen3 model and not GPU evidence | Out of scope for this engine; architecture-training research only |
| “SQUIZD”/Squish FFN sparsity | A third-party repository describes dynamic sparse ideas | No identified primary paper or independently established Qwen3-0.6B quality result | Tested the underlying oracle premise directly; failed |

An independent six-provider review was requested through the repository's
`ai-chat` panel (excluding ChatGPT and including Claude). Five providers
returned usable responses across four model families; Kimi timed out and
Gemini returned no technical answer. The substantive agreement was that EVA's
speed is hardware-co-design evidence, ET-VK is redundant, Pipeline-Native is a
different CPU/model architecture, Magnum MQ3 has adverse small-model evidence,
and ADMM-Q is the only proposed quantizer worth a bounded offline screen. The
measurements below, rather than panel opinion, determine the decisions.

## E1 — ADMM-Q group-64 W3 screen

### Implementation and debug contract

`research/admmq/admmq.py` reproduces equations 7–10 from the ADMM-Q paper with
the published `T=300`, `rho0=0.1`, `gamma=1.1`, Hessian damping, diagonal
preconditioning, eigenspace update, and one optional consistency-preserving
grid refresh. The quantization set is deliberately changed from the paper's
per-channel experiment to the only deployable format relevant here:

- group size 64 along K;
- asymmetric codes 0–7;
- FP16 scale and offset per group;
- exact existing six-word/64-weight W3 packing;
- deterministic serialization and deserialization.

This is a paper-derived reproduction, **not** the authors' unreleased code.
Pair-swap local search is omitted because the paper's Qwen3 W3A16 ablation did
not improve WikiText-2 perplexity with it (9.93 without versus 10.06 with). The
omission is explicit in the machine-readable report.

Every stage checks dimensions and finiteness. The run records Hessian symmetry,
ADMM residual and objective history, FP16 metadata, code bounds, exact packed
round-trip equality, reconstructed-weight equality, calibration objective,
held-out metrics, peak quantizer memory, commands, hashes, versions, and GPU.

### Measured 64-row result

Rows were selected deterministically at integer midpoints across all 1,024
outputs. Calibration used 262,144 tokens; code and WikiText-2 each used 8,192
held-out activation rows. All candidate calculations use the production CUDA
Hadamard+A8 activation path.

| Metric | ADMM-Q W3 | Prior full-Hessian GPTQ W3 | Shipped W4 | ADMM-Q / W4 |
| --- | ---: | ---: | ---: | ---: |
| Calibration Hessian objective | 0.153661 | 0.175201 | 0.070829 | **2.169×** |
| Code squared output error | 0.016690 | 0.018887 | 0.009554 | **1.747×** |
| WikiText-2 squared output error | 0.015566 | 0.017731 | 0.003863 | **4.030×** |

ADMM-Q improves the sampled calibration objective by **12.3%** versus the
previous GPTQ W3 result, code error by **11.6%**, and WikiText-2 error by
**12.2%**. This confirms that the solver is materially different and stronger.
It still misses the predeclared `<=1.5× shipped-W4` credibility gate in both the
calibration objective and worst held-out domain.

The artifact is 86,080 bytes for 64×3,072 weights: **3.5000 payload bpw** and
**3.502604 serialized bpw**, with zero round-trip reconstruction difference.
Quantization took 1.173 s and peaked at 376,336,384 allocated CUDA bytes.

Raw evidence:

- `research/admmq/results/l14_down_rows64_t300.json`
- `research/admmq/results/l14_down_rows64_t300.log`
- `research/admmq/results/l14_down_rows64_t300.w3a`
- `research/admmq/results/smoke_rows8.json`

Conclusion: the better optimizer narrows the gap but does not rescue scalar W3
for this small model. No kernel or complete-model integration is justified.

## E2 — oracle structured FFN group sparsity

`research/sparsity/screen_ffn_blocks.py` gives dynamic sparsity an intentionally
unrealistic advantage:

1. observe the actual held-out post-SwiGLU input to L14 `down_proj`;
2. rank all 48 contiguous 64-channel groups separately for every token;
3. skip the lowest-energy groups with perfect foresight;
4. charge zero predictor, routing, mask, launch, index, or scattered-load cost;
5. execute the remaining groups with the shipped W4 projection.

Whole-group energy is invariant under the existing 64-wide orthonormal
Hadamard transform, so the group ranking is compatible with the serialized
weight basis. The quality calculation uses every held-out row. Only the
descriptive element-quantile statistic uses a documented deterministic stride
sample because Torch's CUDA `quantile()` rejects a 25.2-million-element input.

| Weight groups skipped | Code error / dense W4 | WT2 error / dense W4 | Mean activation energy skipped (code / WT2) |
| ---: | ---: | ---: | ---: |
| 0% | 1.00× | 1.00× | 0% / 0% |
| 10.42% | **3.97×** | **8.87×** | 1.90% / 2.00% |
| 20.83% | 7.86× | 19.11× | 4.50% / 4.72% |
| 29.17% | 11.55× | 28.75× | 7.04% / 7.37% |
| 39.58% | 16.93× | 42.72× | 10.89% / 11.37% |
| 50.00% | 23.28× | 59.19× | 15.67% / 16.35% |

Even a 10.42% down-projection byte reduction catastrophically exceeds the
projection-error budget. No point at or above the predeclared 25% skip gate is
within 1.5× dense W4. A real sparse implementation can only add overhead and
prediction mistakes, so this dynamic group-sparsity path is closed.

Raw evidence:

- `research/sparsity/results/l14_down_oracle_group64.json`
- `research/sparsity/results/l14_down_oracle_group64.log`

## Validation and environment

- GPU: NVIDIA GeForce GTX 1650, compute capability 7.5, 4,096 MiB;
- NVIDIA driver: 610.57.04;
- CUDA compiler: 13.2 (`build 37434383_0`);
- Python suite: **224 passed, 23 skipped**;
- focused ADMM-Q/sparsity tests: **7 passed**;
- Python bytecode compilation: passed for all three new implementation files;
- ADMM-Q packed artifact: exact codes/FP16 metadata readback and zero
  reconstructed-weight difference;
- no NCU performance claim: neither representation passed the offline quality
  gate, so no inference kernel exists to profile.

The full JUnit record is `reports/tests/phase_e_pytest.xml`. GPU, Torch, and
CUDA runtime versions are also embedded in both machine-readable result JSONs.

## Reproduction

```bash
pytest -q tests/test_admmq.py tests/test_admmq_screen.py tests/test_ffn_sparsity_screen.py

python3 research/admmq/screen_l14_down.py \
  --rows 64 --iterations 300 --refresh-iteration 100 --mse-steps 100 \
  --artifact research/admmq/results/l14_down_rows64_t300.w3a \
  --report research/admmq/results/l14_down_rows64_t300.json

python3 research/sparsity/screen_ffn_blocks.py \
  --report research/sparsity/results/l14_down_oracle_group64.json
```

## Updated research priority

1. **Generic kernel scheduling and fusion, with a hard materiality gate.** The
   measured 4.49% total graph-gap share and +0.513% pair-geometry result bound
   the likely gain. Persistent/work-queue variants must first win a direct
   microbenchmark and then a paired end-to-end A/B; occupancy arguments alone
   are insufficient.
2. **Calibration-only W4 composition.** Per-tensor group size and W4/W8 choices
   remain deployable without training, but blanket group-128 `down_proj` and
   all-W4 V are already closed. Any new selection rule must be derived from
   calibration data and evaluated once on document-disjoint held-out data.
3. **Fixed-rate post-training block/vector quantization.** EVA/MicroScopiQ may
   inform a representation, but only a deterministic PTQ variant is in scope.
   It must first reach shipped-W4 reconstruction quality across representative
   gate/up, down, attention, and head tensors before a TU117 kernel is written.
4. **Exact zero-weight speculation as a workload feature, not the default
   engine path.** N-gram, token-transition, and the current chain/tree proposer
   are measured negative. A new non-learned source must clear the measured
   verifier break-even offline before runtime work.

The 500 tok/s target remains unachieved. Under the inference-only constraint,
there is currently no evidence-backed generic route to it. Phase E produced no
new performance claim because both candidates failed before runtime
implementation.
