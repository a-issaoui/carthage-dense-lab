#!/bin/bash
# N5 queue 57 (2026-11-10): G204 R1 gate 4 - GSM8K D (619 items, the pinned set) on the GPTQ-head candidate
# (carthage-bpts-r1gh-q25-7b = qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin at the served config). Queue 56 passed gate 3
# (ppl 0.9721 [0.9694, 0.9749] vs Q4_K_M); the head's -2.7% is ~7x its estimate and may be WikiText domain fit, so this
# domain-neutral set decides the promotion: paired vs llamacpp d2, lower bound >= -3 points; also paired vs the served
# file's d1 (reports/baselines/runs/carthage-bpts-q25-7b/qwen2.5-7b/gsm8k/d1). Accuracy only (no timed rows).
# After: bench/baselines/gsm8k.py score --set D (CPU).
# Invalidated by: a native source or build change (the stamps), the model.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q57; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 57 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }

preflight --models "qwen2.5-7b-bpts-gptq-had-ao-mse-gh"

# run.py takes the measuring lock itself; the served file's D run took 6,249 s
step "gsm8k D r1gh" gsm8k_d_r1gh.log bash -c 'cd bench/baselines && exec python3 run.py carthage-bpts-r1gh-q25-7b \
  qwen2.5-7b gsm8k:../../reports/baselines/gsm8k_D_ids.json d1 "{\"timeout_s\": 12600}" 1'
idle || busy
stamp "queue 57 done (rc $st)"
