#!/usr/bin/env bash
# The quality-option row (2026-10-26): Carthage's W6-down artifact through the same workloads as campaign.sh
set -u
cd "$(dirname "$0")"
export VRAM_KILL_MB=3400
IDS=../../reports/baselines/gsm8k_C_ids.json
PPL=../../reports/baselines/ppl
# a GPU test or another job holding the lock: wait and retry (run.py refuses to start, writing no result)
run() { local o; for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1 | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; return;; esac; done; echo "$o"; }
# retry while the lock is taken (a check followed by a run is racy: the lock can be taken in between)
lock() { local o rc; for i in $(seq 240); do o=$(python3 ../../tools/measuring_lock.py run -- "$@" 2>&1); rc=$?
  case "$o" in *"GPU BUSY"*) sleep 30;; *) echo "$o"; return $rc;; esac; done; echo "$o"; return 1; }
run carthage-down6 qwen3-0.6b smoke s1 '{}'
run carthage-down6 qwen3-0.6b w1 r1 '{}' 3
for n in 2048 4096; do run carthage-down6 qwen3-0.6b "wlong:$n" "r1-$n" '{}' 3; done
run carthage-down6 qwen3-0.6b w2 r1 '{}' 3
cbin=$(python3 -c "import engines;print(engines.CBIN_DOWN6)")
envs=$(python3 -c "import engines;print(' '.join(f'{k}={v}' for k,v in engines.ENGINES['carthage-down6'][3]['env'].items()))")
lock python3 score_carthage.py "$cbin" qwen3-0.6b "$PPL/carthage-down6.json" $envs 2>&1 | tail -1
run carthage-down6 qwen3-0.6b "gsm8k:$IDS" r1 '{}' 1
echo "down6 done"
