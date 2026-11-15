#!/usr/bin/env bash
# N32 queue c (2026-11-14, budget 6 min): routing traces of two chat generations (a Python and a C++ / CMake / bash
# task, 768 greedy tokens each, all experts on the CPU) for G359's cache-policy simulation. Each generation is dumped by a
# teacher-forced `routedump` of its own tokens (session has no route dump, G361 b). No timed claim: the token times are
# kept as a third and fourth all-CPU sample [prediction: 62.1 ms/token, tools/carthage_cost/moe.py].
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32c.sh IDS_DIR   (IDS_DIR holds ids_p_py.txt, ids_p_cpp.txt)
set -u
cd "$(dirname "$0")/../.."
M=/models/carthage-archive/models/cbin/qwen3-coder-30b-a3b-w4g128.cbin
R=research/n5/results/n32/qc
mkdir -p "$R"
echo "== start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"
for n in py cpp; do
    cp "$1/ids_p_$n.txt" "$R/prompt_$n.txt"
    python3 tools/moe_session_ab.py "$M" "$R/prompt_$n.txt" 768 8192 "$R" "gen_$n" 2>&1 | tee -a "$R/queue.log"
    python3 -c "
import json, sys
ids = [int(x) for x in open('$R/prompt_$n.txt').read().split()] + json.load(open('$R/gen_$n.json'))['tok']
open('$R/ids_$n.txt', 'w').write(' '.join(map(str, ids)) + '\n'); print(len(ids))" > "$R/len_$n.txt"
    CARTHAGE_MAX_LEN=$(( $(cat "$R/len_$n.txt") + 8 )) timeout 600 ./build/carthage-native routedump "$M" "$R/ids_$n.txt" "$R/route_$n.bin" > "$R/routedump_$n.log" 2>&1
    echo "== $n routedump rc $? $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"
done
echo "== end $(date +%T)" | tee -a "$R/queue.log"
