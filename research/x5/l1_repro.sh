#!/bin/bash
# X5 L1 gate 1: the ported 7B BPTS engine reproduces the historical served result (RV1: 28.86 [26.15, 29.14] tok/s vs
# llama.cpp 10.58, peak 3318 MiB). W1 single-user greedy decode, A B B A blocks of 3 runs x 3 passages, cap 3400 MiB.
cd "$(dirname "$0")/../../bench/baselines" || exit 1
export VRAM_KILL_MB=3400
c=carthage-bpts-q25-7b; l=llamacpp-q4km-q25-7b
run() { for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || echo "FAILED (rc $rc): $*"; return;; esac; done; }
run $c qwen2.5-7b w1 l1a '{}' 3
run $l qwen2.5-7b w1 l1a '{}' 3
run $l qwen2.5-7b w1 l1b '{}' 3
run $c qwen2.5-7b w1 l1b '{}' 3
echo "l1 repro done"
