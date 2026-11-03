#!/usr/bin/env bash
# X5 PLAN step 0b: closed batches of 4 / 8 (w2) and 16 (w2n16) requests, 128-token prompts, 128 generated each, both
# engines at the same concurrency on Qwen2.5-1.5B and 3B. llama.cpp tuned over flash attention (on / off) and the
# micro-batch (256 / 512); the best llama.cpp row per cell is its result. Rows land in reports/baselines/runs/*/x5b*.
set -uo pipefail
cd "$(dirname "$0")/../../bench/baselines" || exit 1
export VRAM_KILL_MB=3400
run() { local o rc; for _ in $(seq 240); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || echo "FAILED (rc $rc): $*"; return;; esac
  done; echo "FAILED (GPU still busy): $*"; }
for m in 1.5b 3b; do
  for w in w2 w2n16; do
    run carthage-m0-q25-$m qwen2.5-$m $w x5b '{}' 3
    for fa in off on; do for ub in 512 256; do
      run llamacpp-q4km-q25-$m qwen2.5-$m $w x5b-fa$fa-ub$ub "{\"fa\": \"$fa\", \"ub\": $ub}" 3
    done; done
  done
done
echo "step 0b done"
