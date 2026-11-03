#!/usr/bin/env bash
# The first ncu pass (s5_ncu.sh) gave up waiting for the GPU while step 0 ran; re-run after the chain, waiting as long
# as it takes, and check every CSV has rows.
cd "$(dirname "$0")/../.." || exit 1
while [ ! -f research/x5/results/chain.done ]; do sleep 60; done
for _ in $(seq 5000); do o=$(python3 tools/measuring_lock.py run -- bash research/x5/results/s5/ncu.sh 2>&1)
  case "$o" in *"GPU BUSY"*) sleep 30;; *) break;; esac; done
for R in 1 4 8 16; do echo "R$R $(grep -c qgemv2 research/x5/results/s5/ncu_R$R.csv 2>/dev/null) rows"; done
echo "ncu rerun done"
