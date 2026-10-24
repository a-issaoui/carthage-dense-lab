# Deterministic block/vector PTQ — Stage-A anchor report

Date: 2026-10-24  
GPU: NVIDIA GeForce GTX 1650, TU117, SM 7.5, 14 SMs  
Scope: post-training calibration only; no training and no CUDA decoder

## Decision

**REJECTED AT THE FIRST PROJECTION ANCHOR.** The calibration-selected fixed-rate
format is 2.2555 serialized bits/weight, but its squared output error is
11.05x--27.64x the exact shipped GPTQ+Hadamard W4 reference across five
document-disjoint held-out domains. The locked gate is at most 1.30x on every
domain. On layer-14 `down_proj`, even the smallest failure is code at 11.049x;
WikiText-2 is the largest at 27.637x. Stage A therefore stops there; no additional tensors,
fake-quant model, microbenchmark, CUDA decoder, or integration are authorized.

This rejection is about the preregistered low-rate vector-codebook family. It
does not imply that all possible VQ algorithms fail, but it closes this bounded
12-configuration hypothesis without turning it into an open-ended search.

## Locked experiment

The protocol was fixed in `research/vector_ptq/PREREGISTER.md` before the final
run:

- vector dimensions 4 and 8;
- 64- and 256-entry tensor-local FP16 codebooks;
- FP16 symmetric group-64, symmetric group-128, or affine group-128 metadata;
- seed 20261024, 20 Lloyd iterations, four metadata-refit iterations;
- 262,144 evenly selected fit vectors;
- selection by calibration Hessian-diagonal weighted SSE only;
- held-out data loaded only after the selected artifact was serialized;
- maximum 3.50 serialized bpw and maximum 1.30x W4 squared error per domain.

The actual format includes a 128-byte header, 64-byte section alignment and
padding, packed six- or eight-bit indices, FP16 codebook vectors, and FP16
scale/offset metadata. The rate below is from file size, not a formula.

## Calibration grid

| Configuration | Serialized bpw | Calibration weighted SSE | Artifact SHA-256 prefix |
| --- | ---: | ---: | --- |
| d4_e64_sym_g64 | 1.7516 | 33.231322 | 073dfeb5a0ca |
| d4_e64_sym_g128 | 1.6266 | 33.867420 | e981af2f1eeb |
| d4_e64_affine_g128 | 1.7516 | 33.501363 | 14ad8039a579 |
| **d4_e256_sym_g64** | **2.2555** | **17.130673** | **6f8ada4310cc** |
| d4_e256_sym_g128 | 2.1305 | 17.659907 | ce8e5d60e63e |
| d4_e256_affine_g128 | 2.2555 | 17.440112 | 7bfd715b7b87 |
| d8_e64_sym_g64 | 1.0029 | 80.807181 | 1f3d5542b02a |
| d8_e64_sym_g128 | 0.8779 | 81.288165 | 58e9e6f3b3d1 |
| d8_e64_affine_g128 | 1.0029 | 80.976040 | 0cccb18dcd03 |
| d8_e256_sym_g64 | 1.2607 | 58.236125 | 5e5b43b360ac |
| d8_e256_sym_g128 | 1.1357 | 58.841936 | 1f6053c9289a |
| d8_e256_affine_g128 | 1.2607 | 58.789197 | 44a00c3d0774 |

Every cell passed exact serialization/reload and independent NumPy/Torch CPU
reconstruction. All 12 Lloyd histories were monotonic. Calibration selected
`d4_e256_sym_g64`; held-out metrics did not participate in selection.

## Held-out anchor result

Both candidate and W4 use the production CUDA input-FP16, Hadamard, per-64 A8
activation boundary. BF16 weights with FP32 accumulation are the reference.

| Domain | Candidate cosine | Candidate rel-L2 p50 | Candidate rel-L2 p99 | W4 rel-L2 p99 | Candidate/W4 squared error |
| --- | ---: | ---: | ---: | ---: | ---: |
| code | 0.947814 | 0.3199 | 0.3554 | 0.1431 | **11.049x** |
| math | 0.948111 | 0.3188 | 0.3534 | 0.1183 | **13.257x** |
| multilingual | 0.947195 | 0.3220 | 0.3586 | 0.0941 | **21.249x** |
| prose | 0.947113 | 0.3224 | 0.3582 | 0.0852 | **25.706x** |
| WikiText-2 test | 0.947470 | 0.3215 | 0.3581 | 0.0796 | **27.637x** |

The smallest failure is 11.049x versus the 1.30x limit. This is not a marginal
calibration miss and does not justify a decoder experiment.

## Debugging and determinism audit

The first implementation exposed a real harness bug: CUDA atomic
`scatter_add` made centroid accumulation vary across runs. Those preliminary
artifacts are retained only as debug evidence and are not used above. Centroid
updates were replaced with fixed-input-order NumPy float64 reductions while GPU
nearest-neighbor search remained deterministic.

Two independent post-fix runs (`l14_down_det1` and `l14_down_det2`) then
produced identical SHA-256 hashes for all 12 serialized artifacts, the same
selected configuration, identical calibration SSE values, and bit-identical
held-out metrics. The canonical run matches them. Unit tests cover six- and
eight-bit index packing, corrupt headers, exact round trips, deterministic file
bytes, independent reconstruction, the exact 12-cell grid, and calibration-only
selection.

Environment recorded in the result JSON: Python 3.12.13, PyTorch 2.11.0+cu130,
CUDA runtime 13.0, GTX 1650 compute capability 7.5, 14 SMs.

## Evidence and reproduction

- canonical result: `reports/quality/vector_ptq_stage_a_l14_down.json`
- canonical raw log: `reports/quality/vector_ptq_stage_a_l14_down.log`
- determinism reruns: `reports/quality/vector_ptq_stage_a_l14_down_det{1,2}.json`
- artifacts: `research/vector_ptq/artifacts/l14_down/*.vptq`
- format: `research/vector_ptq/vector_format.py`
- fitter: `research/vector_ptq/vector_quant.py`
- driver: `tools/screen_vector_ptq_stage_a.py`
- tests: `tests/test_vector_ptq_format.py`, `tests/test_vector_ptq_screen.py`
- current complete Python suite: **255 passed, 23 skipped**
  (`reports/tests/final_residual_ilp_pytest.xml`)

```bash
pytest -q tests/test_vector_ptq_format.py tests/test_vector_ptq_screen.py
python3 tools/screen_vector_ptq_stage_a.py \
  > reports/quality/vector_ptq_stage_a_l14_down.log 2>&1
```

## Consequence

The residual-frozen W4 ceiling remains unchanged: 389.3 tok/s at a modeled 95%
DRAM rate for every other dense family, and 396.5 tok/s even at an impossible
100%. This vector family does not supply the missing byte lever. Under the
no-training, generic-dense-model constraint, neither 400 nor 500 tok/s is now a
measured or currently authorized development claim.
