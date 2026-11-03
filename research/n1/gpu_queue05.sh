#!/bin/bash
# N1 queue 05 (2026-11-03): the long-context gates research/n1/PLAN.md still lacked, declared in long_gates.py before
# the run: speculative (lookup, predicted outputs) == plain greedy at 16k / 32k, and the needle sanity check; 1.5B, 3B.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/n1/results/gpu_queue.log; R=research/n1/results; M=models/cbin
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | $(sha256sum build/libcarthage_dense.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
for m in 1.5b 3b; do
  stamp "long gates $m"
  timeout 7200 python3 tools/measuring_lock.py run -- python3 research/n1/long_gates.py $M/qwen2.5-$m-m0.cbin $M/qwen2.5-$m-m0.rope32768.bin 32768 models/hf/Qwen2.5-${m^^}-Instruct $R/q05_long_gates_$m.txt > $R/q05_long_gates_$m.log 2>&1
  echo "   rc=$? $(grep -E '^\((1|2)\)' $R/q05_long_gates_$m.log | tr '\n' ' ')" >> $LOG
done
stamp "queue 05 done"
