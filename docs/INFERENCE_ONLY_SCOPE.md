# Inference-only scope contract

This repository builds a reusable inference engine for dense and MoE models (MoE in scope since
2026-11-12/13; the served model is Qwen3-Coder-30B-A3B, G402).  Its runtime must not depend on
retraining a model.  A per-checkpoint auxiliary model (predictor, draft head) is allowed only under
the 2026-11-14 mandate below, with its own gates.

## Hard exclusions

The research and production roadmaps exclude:

- pretraining, continued training, recovery training, fine-tuning, QAT,
  LoRA/QLoRA, and distillation;
- learned speculative heads, learned routers, learned shortlists, or learned
  token predictors, except as small auxiliary modules under the mandate below;
- architecture changes whose quality depends on updating the model weights;
- performance claims from a simulator or a different accelerator presented as
  GTX 1650 measurements.

Historical reports retain earlier experiments and recommendations for
provenance.  Those recommendations do not override this contract.

## Breakthrough mandate (2026-11-14)

For the agent workload the user allows small auxiliary training (predictors, draft heads, calibration)
and model-file edits (expert precision, pruning) when they uplift the engine or the model (the user's
instruction of 2026-11-14; the register rows it produced start at G372).
Exact greedy decoding and the numerics-tier gates still hold. Every idea is judged by E2E-2 (G371).
Pretraining and full fine-tuning stay excluded (a reading of 'small', not a quoted rule).

## Allowed offline preparation

The following are part of an inference-engine deployment workflow and remain
in scope:

- deterministic post-training quantization (RTN, GPTQ, MSE range search, and
  other calibration-only solvers);
- activation collection on a fixed calibration set, with document-disjoint
  held-out evaluation;
- tensor-by-tensor precision and group-size selection;
- packing, layout conversion, serialization, and kernel autotuning;
- static, non-learned transforms that are folded into serialized weights;
- exact speculative verification driven by a non-learned, zero-weight
  proposal source, provided measured acceptance exceeds measured verifier
  break-even;
- kernel, graph, scheduling, fusion, and memory-layout changes whose numerical
  contract is independently tested.

Calibration may choose quantization parameters.  It must not update the dense
model with gradient descent or introduce a checkpoint-specific neural module.

## Portability requirement

"Any dense or MoE model" means that the engine and file format accept supported dense and MoE
architectures and tensor shapes.  It does not mean that one quantization recipe
is safe for every checkpoint.  Each artifact still requires held-out quality
validation, and each hardware/shape combination may require measured kernel
selection.  Model-specific hard-coded layer lists are research artifacts, not
the generic deployment interface.

## Performance decision rule

For the agent workload the decision metric is E2E-2: successful hidden-test tasks per hour of agent
wall time (G371, G382). Tokens per second and TTFT are its components and do not decide alone.
Every speed claim must be labelled measured, calculated, or estimated.  A new
runtime path is promoted only after:

1. serialized-format and CPU/Python/CUDA numerical checks pass;
2. Compute Sanitizer passes for affected kernels;
3. paired, thermally interleaved end-to-end timing beats the current path by a
   predeclared material margin; and
4. all available held-out quality and VRAM gates pass.

An offline format that fails its rate-distortion gate does not receive a CUDA
kernel.  A microkernel win that does not survive paired end-to-end measurement
is preserved as a negative result rather than promoted.

## Current physical boundary

For the accepted Qwen3-0.6B artifact, the measured short-context time is
2.781 ms/token (359.6 tok/s). Nsys attributes 95.51% of the covered timeline
to kernels and only 4.49% to within/inter-token gaps. The executed linear
stream is 329.817 MB/token.

The matched NCU/Nsys audit (reports/DENSE_WEIGHTED_NCU_400.md) found the dense
qGEMVs at 75.43% time-weighted DRAM overall and 71.38% excluding the
vocabulary head; the head itself is at roughly 94--97%. The fused W4 residual
O/down projection is the main limiter at roughly 62--69% DRAM. (An earlier
version of this paragraph quoted 83--97% for "the important dense kernels";
that figure described only the head and pair kernels and is superseded.)

Consequently:

- eliminating every measured graph gap is only a calculated upper bound of
  about 376.5 tok/s, before accounting for the impossibility of eliminating all
  dependencies;
- every non-residual dense family at 95% DRAM models 389.3 tok/s, and even an
  impossible 100% for those families with residual/head frozen models
  396.5 tok/s;
- 400 tok/s therefore needs a residual-path or byte-count lever. Every bounded
  residual candidate (RB1/RB2, SK1, RI2, RP3, GP1) and the residual-to-consumer
  megakernel failed a locked gate, so no measured or preregistered path to
  400 tok/s remains (README "Limits and research summary"; detail in docs/RESEARCH_LOG.md);
- 500 tok/s requires 2.000 ms/token, a 28.1% reduction, and is not credible for
  generic R=1 execution with the current representation;
- 500 tok/s is not a model-independent goal: throughput necessarily scales with
  the serialized bytes and dimensions of each dense model.

The live program optimizes the generic engine without claiming an unmeasured
result. The 2026-10-24 audit (reports/CLAUDE_FULL_REPO_AUDIT.md) lists the open items.
