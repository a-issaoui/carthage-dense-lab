#!/usr/bin/env bash
# N32 queue b (2026-11-14, budget 10 min): the static hot-expert cache (NE1 + a placement from queue a's routing trace)
# against all experts on the CPU, one 128-token greedy generation each at an 8,192-token context allocation.
# Predictions [calc, tools/carthage_cost/moe.py with queue a's rates (DRAM 17.37 GB/s) and the device's usable VRAM,
# 3,723.5 MiB (cudaprops): 793 blocks of 2,506,752 B fit beside an 8,192-token fp16 KV, total 3,657.9 MiB]:
#   cpu       62.1 ms/token (16.1 tok/s), VRAM ~1,760 MiB
#   ne1_code  793 blocks chosen on the code trace, held-out hit 39.1%: 43.2 ms (23.1 tok/s), VRAM ~3,660 MiB
#   ne1_last  the same budget on the default placement (last layers whole), hit 12.9%: 55.0 ms (18.2 tok/s)
# The first run of this queue asked for 979 blocks (2,272 MiB) from a 4,096 MiB cap and symmetric experts: the KV
# allocation failed (queue.log, G357).
# Tokens must be identical in all three (placement invariance).
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32b.sh PROMPT_IDS.txt
set -u
cd "$(dirname "$0")/../.."
M=/models/carthage-archive/models/cbin/qwen3-coder-30b-a3b-w4g128.cbin
R=research/n5/results/n32/qb
mkdir -p "$R"
cp "$1" "$R/prompt_ids.txt"
head -793 research/n5/results/n32/qa/place_code.txt > "$R/place_code_793.txt"
echo "== start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"
python3 research/n5/n32_session_ab.py "$M" "$R/prompt_ids.txt" 128 8192 "$R" \
    cpu \
    "ne1_code:CARTHAGE_NE1=1,CARTHAGE_EXPERT_GPU_MB=1896,CARTHAGE_NE1_PLACEMENT=$R/place_code_793.txt" \
    "ne1_last:CARTHAGE_NE1=1,CARTHAGE_EXPERT_GPU_MB=1896" 2>&1 | tee -a "$R/queue.log"
echo "== end rc ${PIPESTATUS[0]} $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"
