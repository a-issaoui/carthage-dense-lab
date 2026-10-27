#!/usr/bin/env bash
# Q2 (docs/GATES.md amendment 2026-10-27): GSM8K set D through the six tier pairs' engines, same command and config
# as the set C runs (greedy, 256 tokens, batch 1). A failed or never-started run fails the script.
set -u
cd "$(dirname "$0")"
export VRAM_KILL_MB=3400
IDS=../../reports/baselines/gsm8k_D_ids.json
fail=0
run() { local o rc; for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || { echo "FAILED (rc $rc): $*"; fail=1; }; return;; esac
  done; echo "$o"; echo "FAILED (GPU still busy): $*"; fail=1; }
for e in carthage carthage-down6 carthage-all5h6 carthage-v6d6k6h6 carthage-all6h6 llamacpp-q4km llamacpp-q5km llamacpp-q8_0; do
  run $e qwen3-0.6b "gsm8k:$IDS" d1 '{}' 1
done
echo "gsm8k D done"
exit $fail
