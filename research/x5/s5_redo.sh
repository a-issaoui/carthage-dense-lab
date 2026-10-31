#!/usr/bin/env bash
# S5 profiles again (the generated prof.sh / ncu.sh changed into research/ instead of the repo root, so every output
# path failed): pause the resumable best-of-8 run, profile, resume it.
cd "$(dirname "$0")/../.." || exit 1
for p in $(pgrep -f "^bash research/x5/bon_run.sh"); do kill "$p"; done
for p in $(pgrep -f "^/usr/bin/python3 research/x5/bon_gsm8k.py run"); do kill "$p"; done
sleep 10
S=research/x5/results/s5
lock() { for _ in $(seq 5000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?
  case "$o" in *"GPU BUSY"*) sleep 30;; *) echo "$o" | grep -v -E "^POWER|hwtune" | tail -5; return $rc;; esac; done; }
lock bash $S/prof.sh
ls $S/*kern_sum.csv | wc -l
lock bash $S/ncu.sh
for R in 1 4 8 16; do echo "ncu R$R: $(grep -c qgemv2 $S/ncu_R$R.csv 2>/dev/null) rows"; done
nohup bash research/x5/bon_run.sh > research/x5/results/bon_run.log 2>&1 &
echo "s5 redo done, bon resumed"
