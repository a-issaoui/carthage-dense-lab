#!/usr/bin/env bash
# ROADMAP section 0 speed matrix, the open cells (2026-10-28): the 128-token prompt (w128) for every tier row and its
# llama.cpp opponent; c4a5's batch and long-context cells; Q5_K_M / Q8_0 closed batches (the opponents of all5h6 /
# all6h6); sampled decode at 512 (w1s: temperature 0.7, top-p 0.9; Carthage through the C library, the only sampled
# path); and w1 through the library for c4a5, so the library's timing is checked against the session's. Same
# repeats and launch flags as the existing rows. TTFT comes with every single-user cell (128 / 512 / 2,048 / 4,096).
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export VRAM_KILL_MB=3400
fail=0
run() { local o rc; for _ in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || { echo "FAILED (rc $rc): $*"; fail=1; }; return;; esac
  done; echo "$o"; echo "FAILED (GPU still busy): $*"; fail=1; }
for e in carthage carthage-down6 carthage-c4a5 carthage-all5h6 carthage-v6d6k6h6 carthage-all6h6 \
         llamacpp-q4km llamacpp-q5km llamacpp-q8_0; do
  run "$e" qwen3-0.6b w128 r1 '{}' 3
done
run carthage-c4a5 qwen3-0.6b w2 r1 '{}' 3
run carthage-c4a5 qwen3-0.6b wlong:2048 r1-2048 '{}' 3
run carthage-c4a5 qwen3-0.6b wlong:4096 r1-4096 '{}' 3
for e in llamacpp-q5km llamacpp-q8_0; do
  run "$e" qwen3-0.6b w2 r1 '{}' 3
done
run carthage-c4a5-lib qwen3-0.6b w1 r1 '{}' 3
for e in carthage-lib carthage-c4a5-lib carthage-all6h6-lib llamacpp-q4km llamacpp-q5km llamacpp-q8_0; do
  run "$e" qwen3-0.6b w1s r1 '{}' 3
done
echo "speed matrix done"
exit $fail
