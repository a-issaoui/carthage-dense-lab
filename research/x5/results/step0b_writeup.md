# X5 step 0b: closed multi-user batches (write-up, N5 G48, 2026-11-04)

**What ran (research/x5/results/s0b.log, s0b_carthage.log):**
- Workloads `w2` (closed batches of 4 and 8 requests) and `w2n16` (one batch of 16: the 8 W2 passages twice).
- 128 generated tokens per request; greedy; prefix reuse off.
- Qwen2.5-1.5B / 3B: Carthage M0 artifacts against llama.cpp Q4_K_M (`llama-server -np N`, flash attention on / off,
  `-ub` 512 / 256, 1,024 context per slot).
- Three runs per cell; medians below.

**Metrics** (bench/baselines/driver.py):
- aggregate = all tokens / batch wall time;
- decode agg = tokens emitted after every request has its first token / that interval;
- p50 / max = request completion times.

## Results [measured]

The Carthage rows are **ungated**: build af60e2fe was not in reports/release/gated.json, and the runs were labelled by
`BASELINE_UNGATED`. They are measured, not claimable (ROADMAP P8 wants preregistered thresholds and a gated build).

| model | users | Carthage aggregate tok/s | best llama.cpp aggregate (setting) | ratio | Carthage p50 / llama.cpp p50 (s) |
|---|---:|---:|---|---:|---|
| 1.5B | 4 | 399.9 | 145.3 (fa on, ub 512) | 2.75x | 1.28 / 3.52 |
| 1.5B | 8 | 562.4 | 163.7 (fa on, ub 512) | 3.44x | 1.82 / 6.24 |
| 1.5B | 16 | 643.4 | 166.7 (fa on, ub 256) | 3.86x | 3.18 / 12.25 |
| 3B | 4 | 210.1 | 77.1 (fa on, ub 512) | 2.73x | 2.44 / 6.64 |
| 3B | 8 | 273.6 | 87.3 (fa on, ub 256) | 3.13x | 3.74 / 11.73 |
| 3B | 16 | 316.5 | 85.4 (fa on, ub 256) | 3.71x | 6.47 / 23.92 |

Every llama.cpp setting is in the computation (fa on / off x ub 512 / 256); fa on is best at every size.

## Reading

- **llama.cpp barely scales past 4 users:** about +15% from 4 to 16. Carthage's multi-slot rounds scale by about 1.6x
  (1.5B) and 1.5x (3B) over the same range.
- **Completion times:** Carthage's p50 equals its max (one synchronous closed batch), and both are 3.5-4x lower.
- **Caveats:**
  - A closed batch of identical-length requests is not a serving workload: no arrivals, no mixed lengths, no
    prefix reuse.
  - The batched path is greedy only; sampled requests wait for the batch to drain (FIXES G124).

## Status

- Recorded as an ungated observation.
- The claimable comparison is P8 (FIXES G81): a gated build, preregistered thresholds, a Poisson / agent arrival
  trace, p50 / p95 / p99 against llama-server and vLLM (fp32 at batch >= 2, G42).
- These rows set its prediction: Carthage >= 2.7x aggregate at 4-16 users on a closed batch [measured, ungated].
