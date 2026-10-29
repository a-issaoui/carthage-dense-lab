#!/usr/bin/env bash
# Higher-precision Carthage tiers (2026-10-26): the r52d W5 / W6 recipes through smoke, W1, perplexity and GSM8K
set -u
cd "$(dirname "$0")"
export VRAM_KILL_MB=3400
IDS=../../reports/baselines/gsm8k_C_ids.json
PPL=../../reports/baselines/ppl
# a GPU test or another job holding the lock: wait and retry (run.py refuses to start, writing no result)
# a failed run, or a lock still busy after the last retry, fails the script (status 1 at the end)
fail=0
run() { local o rc; for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || { echo "FAILED (rc $rc): $*"; fail=1; }; return;; esac
  done; echo "$o"; echo "FAILED (GPU still busy): $*"; fail=1; }
# retry while the lock is taken (a check followed by a run is racy: the lock can be taken in between)
lock() { local o rc; for i in $(seq 240); do o=$(python3 ../../tools/measuring_lock.py run -- "$@" 2>&1); rc=$?
  case "$o" in *"GPU BUSY"*) sleep 30;; *) echo "$o"; return $rc;; esac; done; echo "$o"; return 1; }
for r in all5h6 all6h6 v6d6k6h6; do
  e=carthage-$r
  f0=$fail; run $e qwen3-0.6b smoke s1 '{}'
  [ "$fail" -eq "$f0" ] || { echo "$e smoke run failed (a stale run.json must not pass)"; continue; }
  python3 -c "import json,sys;sys.exit(json.load(open('../../reports/baselines/runs/$e/qwen3-0.6b/smoke/s1/run.json'))['rc'])" || { echo "$e smoke failed"; continue; }
  run $e qwen3-0.6b w1 r1 '{}' 3
  cbin=$(python3 -c "import engines;print(engines.ENGINES['$e'][2])")
  envs=$(python3 -c "import engines;print(' '.join(f'{k}={v}' for k,v in engines.ENGINES['$e'][3]['env'].items()))")
  lock python3 score_carthage.py "$cbin" qwen3-0.6b "$PPL/$e.json" $envs 2>&1 | tail -1
  run $e qwen3-0.6b "gsm8k:$IDS" r1 '{}' 1
done
echo "tiers done"
exit $fail
