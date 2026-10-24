# Carthage Dense Lab — Milestone 1 (W3+C)

Controlled research experiment: 3-bit weights + activation-aware selective correction (W3+C) for Qwen3-0.6B on the
GTX 1650 (SM 7.5), measured against the shipped Carthage W4A8 engine.

**Isolation rule:** all code and default inputs resolve within the standalone repository. Caches, activations and
results stay under this research directory; no sibling checkout is imported or compiled.

## Layout

| Path | Purpose |
| :--- | :--- |
| `w3c/budget.py` | Per-token byte budget of a `.cbin` and the bandwidth ceiling on end-to-end speedup |
| `w3c/paths.py` | Repository-local model/data inputs and this project's output directories |
| `w3c/data.py` | Deterministic mixed-domain corpus, split calibration / evaluation **by document** |
| `w3c/capture.py` | Runs the BF16 reference model, captures the input of one projection |
| `w3c/quant.py` | W3 / W4 / W8 quantizers, engine-matching INT8 activations, correction formats, bit accounting |
| `w3c/experiment.py` | Phase A sweep: quality vs effective bits on one projection |
| `w3c/asym_format.py` | Deterministic serialized asymmetric-W3 format and packer |
| `w3c/phaseb_debug.py` | Deep real-data invariants for every Phase-B transformation |
| `w3c/phaseb_full_gptq.py` | Full-Hessian W3 GPTQ/act-order false-negative check |
| `bench/bench_w3a_real.cu` | Production activation parity, CUDA stage trace, and paired real-weight timing |
| `artifacts/` | Generated data (gitignored) |
| `results/` | Reports and raw JSON |

## Phase A (current): does W3+C reconstruct well enough to be worth a kernel?

```bash
python3 w3c/budget.py ../../models/cbin/qwen3-0.6b-gptq-had-v8.cbin --tok-s 274.02
python3 w3c/data.py                    # -> artifacts/corpus/*.jsonl  (one-off; Wikipedia is streamed)
python3 w3c/capture.py --layer 14 --proj down
python3 w3c/experiment.py --layer 14 --proj down
```

## Phase B: serialized asymmetric W3 (completed research screen)

Phase B adds a deterministic asymmetric-W3 artifact, a matching SM 7.5 DP4A kernel, real-weight correctness and
paired CUDA benchmarks, calibrated/local-GPTQ quality ablations, and an explicit stop decision. Phase A artifacts
are unchanged. See `results/phaseB/REPORT.md`, `results/phaseB/DEBUG_AUDIT.md`, and
`results/phaseB/REPRODUCIBILITY.md`.
