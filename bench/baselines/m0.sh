#!/usr/bin/env bash
# ROADMAP M0 (docs/GATES.md amendment 2026-10-28b, preregistered): for one Qwen2.5 model, the carthage-m0 artifact and
# Qwen's Q4_K_M file through the same commands as the other tier rows: smoke (carthage; a failure stops the model),
# perplexity on the test and held-out (WikiText-2 validation) chunks, GSM8K set D (decisive) and set C (descriptive),
# single-user decode. Usage: bench/baselines/m0.sh 1.5b|3b
set -uo pipefail
cd "$(dirname "$0")"
m=${1:?usage: m0.sh 1.5b|3b}
case "$m" in 1.5b|3b) ;; *) echo "unknown model $m"; exit 2;; esac
export VRAM_KILL_MB=3400
B=../../reports/baselines
cell=qwen2.5-$m
e=carthage-m0-q25-$m
l=llamacpp-q4km-q25-$m
fail=0
run() { local o rc; for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || { echo "FAILED (rc $rc): $*"; fail=1; }; return;; esac
  done; echo "$o"; echo "FAILED (GPU still busy): $*"; fail=1; }
# retry while the lock is taken (a check followed by a run is racy: the lock can be taken in between)
lock() { local o rc; for i in $(seq 240); do o=$(python3 ../../tools/measuring_lock.py run -- "$@" 2>&1); rc=$?
  case "$o" in *"GPU BUSY"*) sleep 30;; *) echo "$o"; return $rc;; esac; done; echo "$o"; return 1; }
run $e $cell smoke s1 '{}'
[ "$fail" -eq 0 ] || { echo "$e smoke run failed (a stale run.json must not pass)"; exit 1; }
python3 -c "import json,sys;sys.exit(json.load(open('$B/runs/$e/$cell/smoke/s1/run.json'))['rc'])" || { echo "$e smoke failed"; exit 1; }
cbin=$(python3 -c "import engines;print(engines.ENGINES['$e'][2])")
gguf=$(python3 -c "import engines;print(engines.ENGINES['$l'][2])")
mkdir -p "$B/ppl" "$B/ppl_wt2val"
lock python3 score_carthage.py "$cbin" $cell "$B/ppl/$e.json" 2>&1 | tail -1 || fail=1
lock python3 score_carthage.py "$cbin" $cell-wt2val "$B/ppl_wt2val/$e.json" 2>&1 | tail -1 || fail=1
lock python3 score_llamacpp.py ../../third_party/llama.cpp/build/bin "$gguf" $cell "$B/ppl/$l.json" -ngl 99 -fa on 2>&1 | tail -1 || fail=1
lock python3 score_llamacpp.py ../../third_party/llama.cpp/build/bin "$gguf" $cell-wt2val "$B/ppl_wt2val/$l.json" -ngl 99 -fa on 2>&1 | tail -1 || fail=1
for x in $e $l; do
  run $x $cell "gsm8k:$B/gsm8k_D_ids.json" d1 '{}' 1
  run $x $cell "gsm8k:$B/gsm8k_C_ids.json" r1 '{}' 1
done
run $e $cell w1 r1 '{}' 3
run $l $cell w1 r1 '{"fa":"on","ub":256,"threads":6}' 3
echo "m0 $m done"
exit $fail
