#!/bin/bash
# N1 queue 06 (2026-11-03): measure the grouped fp16 decode reader before building one (the fundamental rule). O19
# (CARTHAGE_O19=1, opt-in, tier 2) reads each K / V row once per KV head for all G query heads; the default AS1 /
# kv1_quant re-read it G times (audit finding 2). Same binary, harness and settings as queue 02b's Carthage rows.
# Prediction [calc], from queue 02b's fit: the KV slope falls from 0.56 G to 1.0-2.3x the single-read cost, so decode at
# 32k is 56-93 tok/s (1.5B; default 42.5) and 39-60 tok/s (3B; default 24.3). O19 is not fused with the o-proj
# quantiser, so the intercept may rise by one launch + quantiser per layer (~2-3% at 8k).
cd "$(dirname "$0")/../.." || exit 1
LOG=research/n1/results/gpu_queue.log; R=$PWD/research/n1/results; M=$PWD/models/cbin
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | $(sha256sum build/carthage-native build/libcarthage_dense.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
cd bench/baselines || exit 1
export VRAM_KILL_MB=3400
run() { for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || echo "FAILED (rc $rc): $*"; return;; esac; done; }
for m in 1.5b 3b; do
  for n in 8192 16384 32000; do
    cd ../.. && stamp "wlong:$n $m, CARTHAGE_O19=1" && cd bench/baselines
    run carthage-m0-q25-$m qwen2.5-$m wlong:$n n1_o19_long$n "{\"env\": {\"CARTHAGE_ROPE_TABLE\": \"$M/qwen2.5-$m-m0.rope32768.bin\", \"CARTHAGE_O19\": \"1\"}}" 3 >> $R/q06_o19.log
  done
done
unset VRAM_KILL_MB
cd ../.. && stamp "queue 06 done"
