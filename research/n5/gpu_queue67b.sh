#!/bin/bash
# N5 queue 67b (2026-11-13): queue 67's step 2 (the dense 1.5B and 3B arms) after G345's fix (their RoPE sidecar).
# Queue 67's 7B arms stand (same binaries, exact, 3 passes). Budget [estimate]: ~2 x 15 min.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/g271/q67; mkdir -p "$R"
LOG=research/n5/results/gpu_queue.log
exec >> "$R/queue.out" 2>&1
. research/n5/queue_lib.sh
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 67b stopped: $1 (rc 1)"; exit 1; }; }
L="python3 tools/measuring_lock.py run --"
stamp "queue 67b start (G271 dense arms)"
for e in 1.5b 3b; do
  [ -d "$R/$e" ] && mv "$R/$e" "$R/$e.failed-$(date +%H%M%S)"  # the refused start's records stay, out of the way
  step "Q1 arms $e" "arms_$e.log" $L timeout -k 60 3600 python3 research/n5/results/g271/q67_arms.py "$e" "$R/$e" --passes 3
  gate "arms $e"
done
stamp "queue 67b done"
