# Phase B reproducibility record

## Environment

- Original run 2026-10-18; stage-debug rerun 2026-10-19, Africa/Tunis.
- GPU: NVIDIA GeForce GTX 1650, device `0x1F9910DE`, subsystem `0x8742103C`.
- Driver 610.57.04; 4096 MiB; 14 SMs; 1 MiB L2; 128-bit bus; max memory clock 6001 MHz.
- `nvcc` 13.2.51, target `-arch=sm_75`, `-O3 -std=c++17 -lineinfo`.
- Python 3.12.13; PyTorch 2.11.0+cu130; CUDA runtime reported by PyTorch 13.0; Transformers 4.56.2;
  NumPy 2.4.6; safetensors 0.7.0.
- Random seed: 0 for preparation/quantization; CUDA benchmark uses no random weight data.

## Data and inputs

- BF16 checkpoint: `/home/anarchy/Dev/gpu/models/Qwen3-0.6B` (read-only).
- Shipped baseline: `/home/anarchy/Dev/gpu/models/cbin/qwen3-0.6b-gptq-had-v8.cbin` (read-only).
- Calibration: existing Phase-A document-disjoint 262,144-token statistics, seed 0, equal prose/code/math/multilingual
  sequence counts. Evaluation: 8192 rows each from held-out prose, code, math, multilingual and WikiText-2 test.
- CUDA benchmark activations: first eight projection inputs captured from a 64-token BF16 forward pass over the first
  cached held-out prose document. Details and per-file SHA-256 values are in
  `artifacts/phaseB/real_l14/manifest.json`.

## Commands executed

```bash
python3 -m pytest -q
python3 w3c/phaseb_prepare.py --out artifacts/phaseB/real_l14 --rows 8 --seq-len 64 --seed 0
make -j4
./build/bench_w3a_real artifacts/phaseB/real_l14 1 1
./build/bench_w3a_real artifacts/phaseB/real_l14 9 100 results/phaseB/w3a_real_bench_debugged.txt
compute-sanitizer --tool memcheck --error-exitcode 99 ./build/bench_w3a_real artifacts/phaseB/real_l14 1 1
python3 w3c/phaseb_debug.py --rows-per-domain 256 --seed 20261019
python3 w3c/phaseb_quality.py
python3 w3c/phaseb_compare.py results/phaseB/pre_debug/phaseB_quality_L14_down_before_exact_act.json results/phaseB/phaseB_quality_L14_down.json results/phaseB/debug/activation_fix_delta.json
python3 w3c/phaseb_full_gptq.py
python3 w3c/phaseb_analyze.py --bench results/phaseB/w3a_real_bench_debugged.txt --baseline-tok-s 274.02
```

## Raw output paths and hashes

- `artifacts/phaseB/real_l14/manifest.json` — `fd0ed393a76d6318f6efb0a4b32c54f706648eb6f27d77817e0f143770ff229b`
- `results/phaseB/debug/phaseb_debug.json` — `58b227c1c78ee40ef6e88966b76ca579a59b5526bec76bfc1165b4d80ffd9c1a`
- `results/phaseB/debug/pytest.txt` — `72c1be6d1ef5bf2a9fe1e8edfa174c90ec81eecfadecf6abb603a574fc492f10`
- `results/phaseB/debug/activation_fix_delta.json` — `1323b8140f5a6cd45183786ff622f781debb3c3ee97fb950e25ef40b2e4923f0`
- `results/phaseB/phaseB_quality_L14_down.json` — `5dd1cf210a53f2fe11fa87716536b8b76ad74ae9f4365ea57951effa00da0d10`
- `results/phaseB/phaseB_full_gptq_L14_down.json` — `1ecb82e6276e5867fc32783d32e3da50491f71fea9adbe68631fed6e30f67465`
- `results/phaseB/w3a_real_bench_debugged.txt` — `ab1a27d21781437a324b1f1b510cb53e00987c54458402639db6dff926d0dd77`
- `results/phaseB/phaseB_latency_model.json` — `ed9eeaf0c3cb423422b03835e3bb46d3587970ab7c124d56d711d218e8533d5a`

Hashes above apply to the corrected stage-debug run. Pre-debug Phase-B result files are in
`results/phaseB/pre_debug/`. Re-running scripts replaces the current Phase-B generated results but never Phase-A results.
