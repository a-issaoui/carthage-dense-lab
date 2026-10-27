#!/usr/bin/env bash
# The r52d tiers' open cells (2026-10-27): batch (w2: 4 / 8 users) and long context (2,048 / 4,096), the same
# workloads, repeats and default launch flags as the `carthage` row. Run after tiers.sh (smoke must have passed).
set -u
cd "$(dirname "$0")"
export VRAM_KILL_MB=3400
# a GPU test or another job holding the lock: wait and retry (run.py refuses to start, writing no result)
# a failed run, or a lock still busy after the last retry, fails the script (status 1 at the end)
fail=0
run() { local o rc; for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || { echo "FAILED (rc $rc): $*"; fail=1; }; return;; esac
  done; echo "$o"; echo "FAILED (GPU still busy): $*"; fail=1; }
for r in all5h6 all6h6 v6d6k6h6; do
  e=carthage-$r
  run $e qwen3-0.6b w2 r1 '{}' 3
  run $e qwen3-0.6b wlong:2048 r1-2048 '{}' 3
  run $e qwen3-0.6b wlong:4096 r1-4096 '{}' 3
done
echo "tier cells done"
exit $fail
