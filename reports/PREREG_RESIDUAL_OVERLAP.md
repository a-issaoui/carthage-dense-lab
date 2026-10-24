# Residual-successor overlap screen — preregistration and dependency audit

Date: 2026-10-24  
Status: CUDA implementation not authorized by the dependency gate

## Proposed gates

Any residual-to-next-projection overlap candidate must pass, in order:

1. **Defined-order equality:** 0/180 differences against the production fused
   path, including eager and CUDA-graph execution.
2. **Safety:** Compute Sanitizer memcheck, initcheck, synccheck, and racecheck
   clean. Any documented last-arrival warning must be reproduced and explained.
3. **Kernel screen:** combined residual plus consumer NCU DRAM at least 83%, and
   combined CUDA-event duration below the current sum, before end-to-end timing.
4. **Promotion:** at least +1% in thermally interleaved paired decode, with no
   model or quality change.

## Dependency audit

The proposed tile producer/consumer schedule cannot satisfy Gate 1 with the
current numerical contract. Both residual consumers require the normalized and
per-64 INT8-quantized activation:

- O-residual is followed by gate/up;
- down-residual is followed by the next layer's QKV, not gate/up.

The residual epilogue first waits for all 32 GEMV output tiles, forms all 1,024
residual values, reduces their global RMS statistic, rounds normalized values
to FP16, and only then computes each 64-value activation scale and INT8 codes.
Consequently no consumer GEMV can use a published output tile while the
residual tail is still running. Starting before the global RMS reduction would
change FP16 normalization and A8 boundary rounding, violating the 0/180
defined-order gate that SK1 preserved.

Speculatively loading consumer weights is also not a weight-traversal overlap:
TU117 has no asynchronous-copy path, the consumer activation is unavailable,
and the multi-megabyte projection cannot be retained in the 1 MiB L2 or the
register/shared-memory budget while residual finishes. It would instead reserve
SM resources and memory bandwidth from the already short residual grid.

## Decision

The large layer megakernel is stopped before CUDA implementation. This is not a
performance rejection; it is a dependency/defined-order rejection. Reopening it
requires a new numerical contract that is allowed to change the production
FP16/A8 boundary, which is outside the bit-exact kernel program.

Residual remains open only to designs that preserve the current global
normalization dependency while retaining at least eight useful memory-latency-
hiding warps and avoiding a separate epilogue launch.
