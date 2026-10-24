# Residual ILP / persistent-shape preregistration

Date: 2026-10-24  
Target: TU117 (`sm_75`), fused W4 O/down projection + residual + RMSNorm + A8 quantization  
Production path: unchanged unless every gate below passes

## Geometry correction

The proposed `96 columns/CTA, 14 CTAs` arithmetic is inconsistent for an output
width of 1024:

- `ceil(1024 / 96) = 11` CTAs, not 14;
- 11 CTAs cover 1056 columns (3.125% inactive columns), but occupy only 11 of
  14 SMs in the first wave;
- 14 CTAs at 96 columns have capacity for 1344 columns, so 320/1344 = 23.81%
  of the launched column capacity is inactive (31.25% relative to useful
  columns).

The experiments therefore isolate the two actual hypotheses instead of
combining them under an impossible launch description.

## RI2: regular two-output instruction-level parallelism

- 16 CTAs, 8 warps/CTA, 64 columns/CTA.
- Each lane computes two regular output columns (`lane`, `lane + 32`) and thus
  carries two independent packed-weight streams through the existing ordered
  DP4A loop.
- The fused last-arriver residual/RMSNorm/A8 epilogue remains in the same
  launch.
- Environment switch: `CARTHAGE_RES_ILP=2`.

This directly tests whether independent per-thread weight streams reduce the
measured load-to-use long-scoreboard chain. It is distinct from RB1/RB2: those
redistributed only the 128-column tail across 28 CTAs, whereas RI2 is a regular
two-stream mapping for every output column.

## RP3: realizable 96-column / 24-warp candidate

- 11 CTAs, 24 warps/CTA, 96 columns/CTA.
- Three eight-warp groups independently compute 32-column tiles; the existing
  defined-order eight-slice reduction is retained per output.
- One CTA can reside per SM at 768 threads before register/shared-memory limits;
  therefore only 11/14 SMs can be active. This is an ILP/latency-hiding screen,
  not a claimed 14-SM full-wave launch.
- Environment switch: `CARTHAGE_RES_ILP=3`.

RP3 proceeds only if compilation reports no spills/local-memory traffic and
the device admits the requested launch. A literal 14-CTA/24-warp launch is not
implemented because its 320 inactive output slots make it a different, heavily
padded experiment.

## Locked gates

For each candidate, in order:

1. Defined-order equality: 0 differing bytes across the full 180-case residual
   reference matrix, including graph replay.
2. CUDA launch/resource checks and Compute Sanitizer memcheck, initcheck and
   synccheck must report zero errors.
3. No compiler spills/local-memory loads attributable to the candidate.
4. NCU on the production model: measured DRAM utilization >= 80%, candidate
   latency below the production fused residual kernel, and no regression hidden
   by replay-count mismatch.
5. Only after gates 1-4, thermally interleaved paired end-to-end timing must
   improve by >= 1.0%.

Failure stops that candidate before production integration. Neither switch is
enabled by default.
