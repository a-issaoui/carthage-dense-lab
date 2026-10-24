# Deterministic block/vector PTQ screen — preregistration

Date: 2026-10-23  
Status: protocol only; no candidate has passed and no CUDA kernel is authorized

## Scope

This is the last open material byte-reduction hypothesis under the
inference-only contract. It permits deterministic calibration-only quantizer
parameter selection. It forbids gradient updates, QAT, fine-tuning,
distillation, LoRA, recovery, learned auxiliary modules, and task-label fitting.

The representation must be a fixed-rate block/vector format. Entropy coding or
logical rates that require wider serialized storage do not satisfy the gate.

## Locked calibration-search budget

At most **12 quantizer configurations** may be fitted or scored on calibration
data. The complete grid is declared before any candidate result exists:

- vector dimension: `{4, 8}`;
- codebook entries: `{64, 256}` (6-bit or 8-bit indices respectively);
- metadata scheme: `{FP16 symmetric scale/group-64, FP16 symmetric
  scale/group-128, FP16 affine scale+offset/group-128}`.

The codebook is tensor-local but deterministic, and every stored centroid byte
counts toward serialized bpw. One fixed seed and one fixed iteration budget are
used for all 12 cells. Configurations that exceed 3.50 serialized bpw are
recorded as rate failures rather than silently replaced. The calibration set
may select among these cells; held-out data may only accept or reject the one
selected configuration. No new block size, codebook size, scale scheme, seed,
iteration count, outlier path, or tensor-specific exception may be introduced
after held-out metrics are inspected.

Before executing the first grid, the remaining deterministic fit constants are
locked as follows: seed **20261024**, **20** Lloyd iterations, at most **262,144**
codebook-fit vectors selected by an evenly spaced deterministic index over the
complete tensor, and batches of 4,096 vectors for assignment. Codebooks are
stored as FP16 vectors. After codebook fitting, group scale/offset metadata is
refitted for **four** alternating assignment/weighted-least-squares iterations
using the calibration Hessian diagonal. These constants apply to all 12 cells
and may not be changed after calibration or held-out results are observed.

The calibration-selected cell is the one with minimum activation-diagonal
weighted reconstruction SSE among cells satisfying the serialized-rate gate;
ties are resolved lexicographically by `(vector dimension, entries, metadata
scheme)`. Only that cell may be evaluated on held-out activations. This avoids
using held-out domains to select among the 12 cells.

## Locked representation gate

- Complete serialized storage: **at most 3.50 bits/weight**, including indices,
  codebooks, scales, offsets, alignment, headers, and any outlier data.
- Deterministic serialization and deserialization.
- Exact index/codebook/metadata round trip.
- No full-matrix FP16 expansion in the intended runtime.
- Rate is computed from actual artifact bytes, not a formula alone.

## Stage A — mandatory projection falsification

The first anchor is real Qwen3-0.6B `model.layers.14.mlp.down_proj`, evaluated
with the existing production RMSNorm/Hadamard/A8 activation semantics, the same
document-disjoint calibration set, and the same held-out source/code and
WikiText-2 activation manifests as W3 Phase B/E.

To prevent overfitting the anchor, the same frozen quantizer settings are then
screened on representative early/middle/late tensors:

- layers 2, 14, and 26: MLP gate, up, and down;
- layers 2, 14, and 26: attention Q, V, and O where shapes permit;
- fixed row subsets of the vocabulary head, with rows selected before fitting.

For every tensor/domain, compare against BF16 and the exact shipped
GPTQ+Hadamard W4 tensor. Record maximum absolute error, relative L2 p50/p99,
mean cosine, squared output error, and candidate/W4 squared-error ratio.

**Stage-A pass rule:**

1. serialized effective rate is <=3.50 bpw;
2. candidate/W4 squared output error is **<=1.30x on every tensor and every
   held-out domain**, not merely on the best tensor or pooled average;
3. calibration and held-out metrics are finite and the serialized CPU/Python
   simulations agree exactly.

Any failure stops the experiment. No CUDA decoder is written.

## Stage B — complete-model fake-quant quality

Only after Stage A passes, decode the exact serialized representation into a
fake-quant model while retaining the production activation-quantization
boundary. Evaluate against the shipped W4 engine using paired token NLL records
and document-level bootstrap on:

- WikiText-2: <=2% relative perplexity increase versus shipped W4;
- held-out source/code: <=3% relative perplexity increase versus shipped W4;
- existing task suite: no more than two percentage points absolute degradation,
  when that suite is available.

The calibration documents remain disjoint from every held-out document.
Passing projection reconstruction alone is not a model-quality pass. If the
complete-model simulator cannot reproduce production activation semantics, the
candidate is **blocked/unmeasured**, not promoted.

## Stage C — runtime authorization

Only a Stage-A and Stage-B pass authorizes a minimal TU117 decoder
microbenchmark. That benchmark must include real serialized metadata and defeat
L2 reuse. It must report CUDA-event median/p95, achieved DRAM throughput,
compute throughput, register count, occupancy, physical bytes, and comparison
against the exact Carthage W4 kernel.

Complete-model integration requires a measured latency model supporting at
least 400 tok/s before integration work begins. Final promotion still requires
paired end-to-end throughput, all quality gates, and peak VRAM below 3,400 MiB.

## Stop rule

The <=1.30x W4 projection threshold and <=3.50 serialized bpw limit are locked
before candidate results exist. They must not be relaxed after inspecting the
held-out set. A failure closes that representation; it does not trigger a CUDA
kernel or a search on held-out documents.
