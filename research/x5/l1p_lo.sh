#!/bin/bash
# X5 L1-P step 0: measured ceiling of the placement lever that spare VRAM allows at ctx 512 (W1): the low-plane cache
# at 240 (8 layers, the fixed build), 252 (9) and 280 MB (10), paired 240 / 252 / 280 / 240, 3 runs x 3 passages each,
# cap 3400 MiB. Also records the tokens for the token-identity check against the 240 build.
cd "$(dirname "$0")/../../bench/baselines" || exit 1
export VRAM_KILL_MB=3400
c=carthage-bpts-q25-7b
cfg() { echo "{\"K\": 3, \"env\": {\"CARTHAGE_LO_CACHE_MB\": $1, \"CARTHAGE_DRAFT_TAU\": 0.4, \"OMP_WAIT_POLICY\": \"ACTIVE\", \"OMP_NUM_THREADS\": \"10\"}}"; }
run() { for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || echo "FAILED (rc $rc): $*"; return;; esac; done; }
run $c qwen2.5-7b w1 lo240a "$(cfg 240)" 3
run $c qwen2.5-7b w1 lo252 "$(cfg 252)" 3
run $c qwen2.5-7b w1 lo280 "$(cfg 280)" 3
run $c qwen2.5-7b w1 lo240b "$(cfg 240)" 3
echo "l1p lo done"
