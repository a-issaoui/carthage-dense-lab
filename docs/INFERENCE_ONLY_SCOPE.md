# Inference-only scope contract

This repository builds a reusable dense-model inference engine.  Its runtime
must not depend on retraining a model or learning an auxiliary model for each
checkpoint.

## Hard exclusions

The research and production roadmaps exclude:

- pretraining, continued training, recovery training, fine-tuning, QAT,
  LoRA/QLoRA, and distillation;
- learned speculative heads, learned routers, learned shortlists, or learned
  token predictors;
- architecture changes whose quality depends on updating the model weights;
- performance claims from a simulator or a different accelerator presented as
  GTX 1650 measurements.

Historical reports retain earlier experiments and recommendations for
provenance.  Those recommendations do not override this contract.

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

"Any dense model" means that the engine and file format accept supported dense
architectures and tensor shapes.  It does not mean that one quantization recipe
is safe for every checkpoint.  Each artifact still requires held-out quality
validation, and each hardware/shape combination may require measured kernel
selection.  Model-specific hard-coded layer lists are research artifacts, not
the generic deployment interface.

## Performance decision rule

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
2.781 ms/token (359.6 tok/s).  Nsys attributes 95.51% of the covered timeline
to kernels and only 4.49% to within/inter-token gaps.  NCU shows the important
dense kernels at roughly 83--97% of DRAM throughput while using much less SM
compute.  The executed linear stream is 329.817 MB/token.

Consequently:

- eliminating every measured graph gap is only a calculated upper bound of
  about 376.5 tok/s, before accounting for the impossibility of eliminating all
  dependencies;
- the tested gate/up launch-geometry change improved end-to-end throughput by
  only 0.513%;
- 400 tok/s remains unmeasured, but the matched NCU/Nsys dense-kernel audit
  identifies a credible quality-neutral kernel path: body qGEMVs are 71.38%
  time-weighted DRAM, and a production-normalized common 83.83% target estimates
  400 tok/s; the first exact split-K implementation failed its 80% NCU gate;
- 500 tok/s requires 2.000 ms/token, a 28.1% reduction, and is not credible for
  generic R=1 execution with the current representation;
- 500 tok/s is not a model-independent goal: throughput necessarily scales with
  the serialized bytes and dimensions of each dense model.

The live program therefore optimizes the generic engine without claiming an
unmeasured result.  The first target is the fused residual/body qGEMV family,
followed by bounded scheduling/fusion experiments, calibration-only W4
composition, and fixed-rate post-training block/vector formats that first match
W4 quality offline.
