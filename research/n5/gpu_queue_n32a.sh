#!/usr/bin/env bash
# N32 queue a (2026-11-14, budget 30 min): the 30B MoE baseline's split, its routing trace and its exactness smoke.
#   S1 bench 512 / 64 with CARTHAGE_MOE_PROF (the decode and prefill split that calibrates tools/carthage_cost/moe.py)
#   S2 routedump over 14,280 tokens of source code, 16-row passes, 2,040-token windows (G354's trace M0)
#   S3 the Python oracle (CPU policy, no expert cache) and carthage-native test: bit-exact or not
# Run under the lock: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32a.sh IDS.txt
set -u
cd "$(dirname "$0")/../.."
M=/models/carthage-archive/models/cbin/qwen3-coder-30b-a3b-w4g128.cbin
SRC=/models/carthage-archive/models/Qwen3-Coder-30B-A3B-Instruct
R=research/n5/results/n32/qa
mkdir -p "$R"
stamp() { echo "== $1 $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"; }
cp "$1" "$R/ids_code.txt"
stamp "S1 start"
CARTHAGE_MOE_PROF=1 timeout 600 ./build/carthage-native bench "$M" 512 64 > "$R/s1_bench.json" 2> "$R/s1_bench.err"
stamp "S1 rc $?"
CARTHAGE_MAX_LEN=2048 timeout 1500 ./build/carthage-native routedump "$M" "$R/ids_code.txt" "$R/route_code.bin" > "$R/s2.log" 2>&1
stamp "S2 rc $?"
timeout 1500 python3 tools/make_oracle.py "$SRC" "$R/oracle" --bits 4 --max-len 1024 --tokens 16 --no-graph \
    --expert-policy cpu --expert-cache-mb 0 > "$R/s3_oracle.log" 2>&1
stamp "S3 oracle rc $?"
CARTHAGE_EXPERT_GPU_MB=0 timeout 900 ./build/carthage-native test "$M" "$R/oracle" > "$R/s3_test.log" 2>&1
stamp "S3 test rc $?"
