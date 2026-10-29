#!/usr/bin/env bash
# Q2 C4-class candidate carthage-c4a5 (docs/GATES.md amendment 2026-10-28, preregistered): smoke, single-user decode,
# perplexity on the test and held-out (WikiText-2 validation) chunks, GSM8K set D (decisive) and set C (descriptive),
# with the same commands and config as the other tier rows. A failed smoke stops the script before any gated run.
set -uo pipefail
cd "$(dirname "$0")"
export VRAM_KILL_MB=3400
B=../../reports/baselines
e=carthage-c4a5
fail=0
run() { local o rc; for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || { echo "FAILED (rc $rc): $*"; fail=1; }; return;; esac
  done; echo "$o"; echo "FAILED (GPU still busy): $*"; fail=1; }
# retry while the lock is taken (a check followed by a run is racy: the lock can be taken in between)
lock() { local o rc; for i in $(seq 240); do o=$(python3 ../../tools/measuring_lock.py run -- "$@" 2>&1); rc=$?
  case "$o" in *"GPU BUSY"*) sleep 30;; *) echo "$o"; return $rc;; esac; done; echo "$o"; return 1; }
# s1 (05:12) was rejected FOREIGN_GPU_PROCESS by the harness defect fixed in run.py (an engine shorter than the 1 s
# GPU poll, never attributed); its greedy 8/8 content is kept as recorded. s2 is the same row after the fix.
run $e qwen3-0.6b smoke s2 '{}'
[ "$fail" -eq 0 ] || { echo "$e smoke run failed (a stale run.json must not pass)"; exit 1; }
python3 -c "import json,sys;sys.exit(json.load(open('$B/runs/$e/qwen3-0.6b/smoke/s2/run.json'))['rc'])" || { echo "$e smoke failed"; exit 1; }
cbin=$(python3 -c "import engines;print(engines.ENGINES['$e'][2])")
envs=$(python3 -c "import engines;print(' '.join(f'{k}={v}' for k,v in engines.ENGINES['$e'][3]['env'].items()))")
lock python3 score_carthage.py "$cbin" qwen3-0.6b "$B/ppl/$e.json" $envs 2>&1 | tail -1 || fail=1
lock python3 score_carthage.py "$cbin" qwen3-0.6b-wt2val "$B/ppl_wt2val/$e.json" $envs 2>&1 | tail -1 || fail=1
run $e qwen3-0.6b "gsm8k:$B/gsm8k_D_ids.json" d1 '{}' 1
run $e qwen3-0.6b "gsm8k:$B/gsm8k_C_ids.json" r1 '{}' 1
run $e qwen3-0.6b w1 r1 '{}' 3
echo "c4a5 done"
exit $fail
