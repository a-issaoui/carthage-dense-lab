# Architecture screens for the 500 tok/s objective

Date: 2026-10-20  
Current verified engine: **359.6 tok/s** short-context, quality-gated  
Target: **500 tok/s** at the same quality

The remaining latency reduction is 0.781 ms/token (28.1%). Four architecture-level candidates were screened before
runtime implementation.

## 1. Token-conditioned low-rank speculative transition: NO-GO

See `reports/MTP_TOKEN_TRANSITION_REPORT.md`.

The rank-256 transition consumes the current production residual and the exact next token's W8 embedding, and trains
against the exact serialized W4-head argmax. Mixed-domain, document-disjoint one-step agreement is only 29.0% on
WikiText-2 and 37.2% on source/code. Even at zero proposal cost it cannot reach 500 tok/s with the measured verifier.
No CUDA runtime was built.

## 2. Structured depth removal without recovery training: NO-GO

Layers were ranked by mean relative residual change from 4,096 rows captured from the promoted quantized engine. The
screen physically removed nested non-adjacent layer sets from the local BF16 Qwen3-0.6B reference and evaluated 1,024
held-out continuation tokens per domain.

| Removed layers | WikiText-2 PPL | Relative | Source/code PPL | Relative |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 31.5766 | baseline | 9.7706 | baseline |
| 2 | 34.9399 | +10.65% | 11.3631 | +16.30% |
| 4 | 58.6985 | +85.89% | 17.8785 | +82.98% |
| 6 | 91.9923 | +191.33% | 31.7211 | +224.66% |
| 8 | 337.7848 | +969.73% | 93.9815 | +861.88% |
| 10 | 1192.8486 | +3677.62% | 436.8132 | +4370.72% |

The ten-layer point is approximately the scale needed to remove the remaining short-context latency. Its quality is
catastrophic. A future depth-reduced model would require genuine recovery distillation/pretraining; simple layer
selection is closed. This BF16 screen is an architecture sensitivity measurement, not native-runtime speed or
quantized quality.

Raw data: `research/pruning/depth_screen_8items.json` and `reports/quality/depth_screen_8items.txt`.

## 3. Exact/lossless W4 entropy compression: impossible bound fails

The accepted serialized artifact contains 580,255,744 W4 weights and 290,127,872 W4 payload bytes. Histograms are read
directly from every packed nibble and code counts are checked against matrix shapes.

| Bound | Result |
| --- | ---: |
| Global W4 Shannon entropy | 3.68740 bits/weight |
| Optimistic per-tensor Shannon executed bytes | 306.436 MB/token |
| Ideal proportional throughput at that bound | 387.04 tok/s |
| W4 payload needed for 500 under proportional scaling | 2.72315 bits/weight |

This already-impossible bound excludes block tables, offsets, padding, random access, decoder instructions and loss of
coalescing. Since it reaches only 387 tok/s, no variable-rate W4 CUDA decoder is justified.

Raw data: `reports/artifacts/w4_lossless_entropy_screen.json`.

## Why no NCU was run for these rejected screens

NCU is required for every inference kernel that survives offline feasibility. These screens introduced no promoted
inference kernel: one is training-only, one is a BF16 architecture simulation, and one is a calculated Shannon lower
bound. Profiling unrelated kernels would not measure the rejected mechanisms. The accepted W4 group-128 inference
change has full Compute Sanitizer, Nsys and NCU evidence in `reports/W4_GROUP128_BODY_REPORT.md`.

## 4. Fixed scalar W3-LUT: projection quality gate fails

The later fixed-codebook screen used exact serialized 3-bit codes, a global
Gaussian or empirically learned int8 LUT, FP16 affine metadata, production A8
calibration, and document-disjoint evaluation. Across five representative MLP
layers and all gate/up/down projections, the best aggregate squared error was
5.52x shipped W4 on source/code and 20.64x on WikiText-2. Full-Hessian
GPTQ-LUT still measured 5.05-5.72x W4 error on layer-14 down projection.
Storage passed at 3.5002 bpw, but the quality screen failed, so no CUDA kernel
was built or profiled. See `reports/W3_LUT_SCREEN_REPORT.md`.

## Remaining credible directions, ranked

1. **A genuinely distilled in-family speculative proposer**, trained on large target-greedy rollouts. It must use a
   materially stronger architecture than the rejected low-rank transition and a compact output head; exact target
   verification preserves output. Before CUDA integration it must show prefix acceptance high enough to exceed 500
   after measured proposal plus verification cost.
2. **Recovery-trained regular width/depth reduction.** This is effectively model training, not kernel tuning. Preserve
   DP4A-friendly dense shapes and require the complete perplexity/task suite before building specialized artifacts.
3. **Fixed-rate block/vector codebooks with full-model retraining**, only if an offline rate-distortion screen beats the
   conventional and fixed-scalar-LUT W3 failures while remaining regularly decodable on SM 7.5. Lossless W4, uniform
   W3, and fixed scalar W3-LUT are closed.

None is a small patch. With the available pretrained checkpoint and calibration corpora, the evidence-backed stopping
point is the 359.6 tok/s W4 engine, not a fabricated 500 tok/s claim.
