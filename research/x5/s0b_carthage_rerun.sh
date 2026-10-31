#!/usr/bin/env bash
# X5 step 0b, Carthage cells only: the first pass was refused by run.py because the library (rebuilt for the X5
# proposer) is not a release-gated build. Re-run after the chain, timed anyway and labelled ungated by run.py.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
while [ ! -f research/x5/results/chain.done ]; do sleep 60; done
cd bench/baselines || exit 1
export VRAM_KILL_MB=3400 BASELINE_UNGATED=1
for m in 1.5b 3b; do for w in w2 w2n16; do
  for _ in $(seq 240); do o=$(python3 run.py carthage-m0-q25-$m qwen2.5-$m $w x5b '{}' 3 2>&1); rc=$?
    case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o" | grep -v '^POWER' | tail -1; [ $rc -eq 0 ] || echo "FAILED (rc $rc): $m $w"; break;; esac
  done
done; done
echo "carthage 0b done"
