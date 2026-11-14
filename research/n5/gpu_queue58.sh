#!/bin/bash
# N5 queue 58 (2026-11-10): G204 Stage 2 Decision 1, the FROZEN serve rule (research/n5/plans/2026-11-10_7b_requant_stage2.md,
# committed before this queue): GSM8K C (500 items, reports/baselines/gsm8k_C_ids.json, never run on a 7B file) on the
# served file S0 (carthage-bpts-q25-7b) and the candidate C1 (carthage-bpts-r1gh-q25-7b), same served config, one queue.
# C1 replaces S0 iff the paired delta C1 - S0 (bench/baselines/gsm8k.py score --set C: bootstrap, seed 0, 95%) has a lower
# bound >= -3 points (exactness and throughput already measured in queue 56). No retry. Accuracy only (no timed rows).
# Invalidated by: a native source or build change (the stamps), the models.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q58; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 58 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }

preflight --models "qwen2.5-7b-bpts-gptq-had qwen2.5-7b-bpts-gptq-had-ao-mse-gh"

# run.py takes the measuring lock itself; 500 items at ~10 s each [measured on D: 6,020-6,249 s / 619]
for e in carthage-bpts-q25-7b carthage-bpts-r1gh-q25-7b; do
  step "gsm8k C $e" "gsm8k_c_$e.log" bash -c 'cd bench/baselines && exec python3 run.py "$1" qwen2.5-7b \
    gsm8k:../../reports/baselines/gsm8k_C_ids.json c1 "{\"timeout_s\": 10800}" 1' _ "$e"
  idle || busy
done
stamp "queue 58 done (rc $st)"
