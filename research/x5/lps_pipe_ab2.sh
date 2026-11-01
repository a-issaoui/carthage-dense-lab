#!/bin/bash
# X5 L-PS2 decision run, quiet rerun (tags pipe2_*; the first run, pipe_*, was contaminated by concurrent CPU work): net pipeline gain of the existing draft-ahead (CARTHAGE_PIPELINE depth 2 vs 0) on 7B W1
# decode. Two sessions with reversed order (A B B A, then B A A B), 3 runs x 3 passages per block, cap 3400 MiB;
# research/x5/lps_pipe_ab.py pairs adjacent blocks and reports the gain with a bootstrap 95% interval.
cd "$(dirname "$0")/../../bench/baselines" || exit 1
export VRAM_KILL_MB=3400
c=carthage-bpts-q25-7b
cfg() { echo "{\"K\": 3, \"env\": {\"CARTHAGE_PIPELINE\": $1, \"CARTHAGE_LO_CACHE_MB\": 240, \"CARTHAGE_DRAFT_TAU\": 0.4, \"OMP_WAIT_POLICY\": \"ACTIVE\", \"OMP_NUM_THREADS\": \"10\"}}"; }
run() { for i in $(seq 240); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || echo "FAILED (rc $rc): $*"; return;; esac; done; }
n=0
for order in "2 0 0 2" "0 2 2 0"; do
  for d in $order; do n=$((n + 1)); run $c qwen2.5-7b w1 "pipe2_d${d}_b${n}" "$(cfg "$d")" 3; done
done
echo "pipe ab done"
