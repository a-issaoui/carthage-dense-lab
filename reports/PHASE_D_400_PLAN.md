# Carthage Dense Lab — Phase D 400+ tok/s execution plan

Date: 2026-10-21 (Africa/Tunis)

Status: **completed 2026-10-22**. No candidate passed every integration gate;
the current production-default model/kernel remains unchanged. See
`reports/PHASE_D_400_RESULTS.md` for measurements and raw evidence.

## Objective and frozen baseline

Improve the quality-gated Qwen3-0.6B short-context engine beyond the final Phase C baseline without modifying
`/home/anarchy/Dev/gpu`.

- executable SHA-256: `22bff6daa702f0b42a01645d072848077c23f9a06cdffd8bf72df827655f8ce2`;
- model SHA-256: `cc172c26572135bd24ae15bd34c105d1f9e91c4e96f9cc148f364885c128ef34`;
- measured baseline: 361.8 tok/s, 2.764 ms/token, context 128;
- model: `models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin`;
- quality versus shipped: +1.544% WikiText-2 and +2.238% source/code perplexity;
- executed serialized linear bytes: 329,817,120 bytes/token;
- GPU: GTX 1650 TU117, SM 7.5, 14 SMs, 1 MiB L2, 192.032 GB/s nominal bandwidth.

The nominal byte-floor residual is not treated as recoverable time. A matched earlier trace measured only 0.092 ms
between wall time and summed GPU kernels. Final Nsys percentages are used for attribution only because profiling made
that run 3.4% slower than the paired production benchmark.

## Mandatory gates

Every kernel candidate must pass, in order:

1. byte-identical defined-order CUDA reference tests for every affected row count and tensor shape;
2. Compute Sanitizer memcheck, initcheck, synccheck and racecheck on the affected harness;
3. paired, thermally interleaved end-to-end improvement of at least 1.0%;
4. no regression outside the paired run's observed noise band;
5. NCU explanation consistent with the measured end-to-end change.

Every representation candidate must additionally pass:

1. WikiText-2 perplexity no more than +2% relative to shipped W4;
2. source/code perplexity no more than +3% relative to shipped W4;
3. a document-disjoint selection/evaluation split (selection results are not final evidence);
4. task-suite status explicitly reported as unrun until a dataset/evaluator is supplied;
5. peak VRAM below 3,400 MiB.

Speculative candidates must beat 361.8 tok/s after measured proposer cost. CUDA tree integration is forbidden until an
offline fixed-node-budget simulation clears that gate on both domains.

## Execution order

### D1 — exact graph-gap accounting

Parse the Nsys CUDA activity timeline, group kernels into token iterations, and report actual idle intervals between
successive kernels. Validate the parser against the Nsys kernel-summary duration. This separates graph-node gaps from
kernel execution and prevents the nominal-bandwidth floor from being mislabeled as idle time.

### D2 — gate/up kernel geometry

Benchmark existing NC=2 against a genuinely different NC=1 geometry and any new geometry justified by counters.
Do not repeat RB1/RB2 column redistribution. Stop unless an affected-kernel win survives paired full-model testing.

### D3 — quality-aware W4 composition

Reuse the calibrated group-128 head, group-64 W4 V tensors and group-128 MLP tensors. Screen:

- group-128 head plus additional V layers;
- group-128 head plus selected group-128 down projections;
- combinations only when their net executed bytes are below the current artifact.

The group-128 head adds 2,430,976 bytes/token, so a composition must save more than that elsewhere before performance
testing. Full all-V and all-down variants remain closed negative controls.

### D4 — offline speculative tree

Using saved held-out proposer outputs, simulate chain and tree layouts at fixed verifier-node budgets of 2, 4 and 8.
Report prefix acceptance and emitted tokens/pass per document and domain. Combine with measured R=2/R=4/R=8 verifier
latency and draft cost. Tree attention alone is not assumed to improve proposal quality.

### D5 — integration and release audit

Only candidates clearing D2–D4 gates may enter the final binary/model. Run the full native/Python suite, sanitizers,
five-run paired benchmarks, Nsys and bounded NCU. Record commands, hashes, versions and raw paths. Update the README
with measured outcomes, including negative results.
