#!/usr/bin/env bash
# Higher-precision Carthage tiers (2026-10-26): the r52d W5 / W6 recipes through smoke, W1, perplexity and GSM8K
set -u
cd "$(dirname "$0")"
export VRAM_KILL_MB=3400
IDS=../../reports/baselines/gsm8k_C_ids.json
PPL=../../reports/baselines/ppl
# a GPU test or another job holding the lock: wait and retry (run.py refuses to start, writing no result)
run() { local o; for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1 | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; return;; esac; done; echo "$o"; }
lock() { until python3 ../../tools/measuring_lock.py check >/dev/null 2>&1; do sleep 30; done; python3 ../../tools/measuring_lock.py run -- "$@"; }
for r in all5h6 all6h6 v6d6k6h6; do
  e=carthage-$r
  run $e qwen3-0.6b smoke s1 '{}'
  python3 -c "import json,sys;sys.exit(json.load(open('../../reports/baselines/runs/$e/qwen3-0.6b/smoke/s1/run.json'))['rc'])" || { echo "$e smoke failed"; continue; }
  run $e qwen3-0.6b w1 r1 '{}' 3
  cbin=$(python3 -c "import engines;print(engines.ENGINES['$e'][2])")
  envs=$(python3 -c "import engines;print(' '.join(f'{k}={v}' for k,v in engines.ENGINES['$e'][3]['env'].items()))")
  lock python3 score_carthage.py "$cbin" qwen3-0.6b "$PPL/$e.json" $envs 2>&1 | tail -1
  run $e qwen3-0.6b "gsm8k:$IDS" r1 '{}' 1
done
echo "tiers done"
