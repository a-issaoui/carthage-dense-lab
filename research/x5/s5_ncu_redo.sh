#!/usr/bin/env bash
# ncu with the regex applied to demangled names (the default matches the bare function name, so nothing matched).
cd "$(dirname "$0")/../.." || exit 1
for p in $(pgrep -f "^bash research/x5/bon_run.sh"); do kill "$p"; done
for p in $(pgrep -f "^/usr/bin/python3 research/x5/bon_gsm8k.py run"); do kill "$p"; done
sleep 10
S=research/x5/results/s5
for _ in $(seq 5000); do o=$(python3 tools/measuring_lock.py run -- bash $S/ncu.sh 2>&1)
  case "$o" in *"GPU BUSY"*) sleep 30;; *) break;; esac; done
for R in 1 4 8 16; do echo "ncu R$R: $(grep -c qgemv2 $S/ncu_R$R.csv 2>/dev/null) rows"; done
nohup bash research/x5/bon_run.sh > research/x5/results/bon_run.log 2>&1 &
echo "ncu redo done, bon resumed"
