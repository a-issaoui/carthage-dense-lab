# Preregistration: CARTHAGE_DT1F default (auto), release r2 (2026-11-04)

Written before the first timed run of queue 19 (research/n5/gpu_queue19.sh). Later changes are dated amendments,
marked when written after seeing data.

- **Item:** N5 A1 / A2 / A14 stage 2. CARTHAGE_DT1F unset = auto: DT1 / DT1R on the FP16 cache where
  native/engine_load.cu kDt1fShort lists the GPU and shape (Qwen2.5-1.5B 12 / 2 and 3B 16 / 2 on the GTX 1650),
  the previous chain elsewhere; =0 is the rollback flag.
- **Commit:** the flip commit on research/n6-model (its hash is in queue 19's stamps); binaries build/carthage-native,
  build/libcarthage_dense.so (sha256 in the stamps). The previous binary: 7623ab3's build (queue 18's validated
  default), sha256 in the preflight line.
- **Artifacts:** models/cbin/qwen2.5-1.5b-m0.cbin, models/cbin/qwen2.5-3b-m0.cbin.
- **Workload:** tools/bench_models.py decodebench, prompt 128 / 1,024 / 4,096 tokens, 256 decoded tokens, 5 inner
  repetitions, 1 warm-up process, 10 rounds, both models in one invocation per context, variants in randomised order
  within each round (seed 20261019): `prev` (CARTHAGE_DT1F=0) first (the baseline), `default` (CARTHAGE_DT1F empty = auto).
- **Decision rule (ROADMAP rule 9, no regression):** for each model and context, the paired per-round ratio
  default / prev, median, percentile-bootstrap CI95 of the median, 10,000 resamples (tools/bench_stats.py
  paired_summary, seeded with the bench's seed 20261019; ROADMAP rule 2 says seed 0: FIXES E28). PASS when the CI's
  lower bound is >= 0.99 (within -1% of the previous release's path). FAIL when the CI's upper bound is < 0.99. Else
  one rerun of that context with 10 fresh rounds, pooled with the first (stated now), then UNRESOLVED, which counts
  as FAIL for a default (ROADMAP rule 2).
- **Pair count:** queue 18's speed cells repeat within +-0.1% (3 runs per cell); with a per-round ratio spread of about
  0.2%, 10 rounds give a CI half-width of about 0.13%, so the minimum detectable effect is about 0.3%, well inside the
  1% margin [estimate].
- **Predictions** (research/n5/predictions/q19.json): 128 tokens 0.985-1.0 (1.5B, D18's residual) and 0.99-1.015
  (3B); 1,024: 1.0-1.04 (the long class); 4,096: 1.11-1.17 / 1.10-1.15 [measured in queue 18 or calculated from it].
- **Risk stated in advance:** the 1.5B at 128 tokens measured 0.9924 in queue 18's speed cells (3 runs), close to the
  0.99 bound. If its CI's lower bound falls below 0.99, the flip fails ROADMAP rule 9 at short context, and D18
  (locate the 1.6 us per layer) comes before the default.
