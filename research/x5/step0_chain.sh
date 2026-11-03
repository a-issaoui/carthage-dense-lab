#!/usr/bin/env bash
# X5 PLAN step 0 and the S5a profile, in order, after stage 1 (s0a_run.sh) has finished.
cd "$(dirname "$0")/../.." || exit 1
while pgrep -f "^bash research/x5/s0a_run" > /dev/null; do sleep 60; done
bash research/x5/s0a_report.sh > research/x5/results/s0a/stage2.log 2>&1
bash research/x5/s0b_run.sh > research/x5/results/s0b.log 2>&1
lock() { for _ in $(seq 240); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?
  case "$o" in *"GPU BUSY"*) sleep 30;; *) echo "$o" | grep -v -E "^POWER|hwtune" | tail -20; return $rc;; esac; done; }
mkdir -p research/x5/results/s0c
for m in q15:1.5b q3b:3b; do t=${m%%:*}; s=${m##*:}
  lock python3 research/x5/s0c_bench.py carthage research/x5/results/b1_traces_${t}.json research/x5/results/s0c/ttft_${t}.jsonl
  lock python3 research/x5/s0c_bench.py llamacpp research/x5/results/b1_traces_${t}.json research/x5/results/s0c/ttft_${t}.jsonl \
    /models/carthage-archive/gguf/qwen2.5-${s}-instruct-q4_k_m.gguf
done > research/x5/results/s0c/s0c.log 2>&1
bash research/x5/s5_profile.sh > research/x5/results/s5_profile.log 2>&1
echo "chain done" > research/x5/results/chain.done
