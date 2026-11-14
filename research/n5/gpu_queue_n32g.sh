#!/usr/bin/env bash
# N32 queue g (2026-11-14, budget 12 min): G359, the session-adaptive expert cache on the 30B.
# Step 1 (fail fast, ~5 min): one 512-token greedy generation per placement at an 8,192-token allocation, 716 blocks
#   (the served budget, CARTHAGE_EXPERT_GPU_MB=1712): cpu, ne1_static (CARTHAGE_NE1_ADAPT=0, last layers), ne1_adapt
#   (margin 3, half-life 128, its routing dumped for the replay). Tokens must be identical in all three.
#   Predictions [calc, tools/carthage_cost/moe.py + tools/moe_route_stats.py on queue b / c's traces]:
#     cpu        16.3 tok/s (measured, queue b)
#     ne1_static hit ~12% (716 of 6,144 blocks, last layers): 18.0 tok/s
#     ne1_adapt  hit 42-44% over the generation: 24.05 tok/s at 0.42 less <= 1.5 ms of uploads: 23.2-24.7 tok/s median;
#                the engine's hits / picks / uploads equal the replay of its own route dump exactly
#     VRAM once loaded: 1,790 MiB (cpu) + 1,712 MiB of blocks = ~3,500 MiB for both NE1 runs (the adaptive cache
#     allocates the same budget)
# Step 2 (~5 min): Claude Code E2E-1 on the 30B with the adaptive cache (e2e1.py sets CARTHAGE_NE1=1), against queue f
#   (5 of 5 tasks, 227.5 s, server TTFT 2.24-2.39 s per 512-row pass, decode 15.8 tok/s, VRAM peak 3,322 MiB).
#   Predictions: 5 of 5 [estimate]; TTFT per pass 2.16-2.30 s [calc: 716 of 6,144 blocks not streamed, as the 5.6
#   whole layers before]; decode 19-22 tok/s [estimate: the model's 24 less the served 7%, less the ramp of each
#   answer after a prefill]; VRAM peak ~3,415 MiB [calc: 3,322 - 5 layers x 128 slots (1,620 MiB) + 1,712 MiB].
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32g.sh WORKDIR   (WORKDIR: fresh, outside the repo)
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.."
M=/models/carthage-archive/models/cbin/qwen3-coder-30b-a3b-w4g128.cbin
R=research/n5/results/n32/qg
mkdir -p "$R"
cp research/n5/results/n32/qb/prompt_ids.txt "$R/prompt_ids.txt"
echo "== start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"
python3 tools/moe_session_ab.py "$M" "$R/prompt_ids.txt" 512 8192 "$R" \
    cpu \
    "ne1_static:CARTHAGE_NE1=1,CARTHAGE_EXPERT_GPU_MB=1712,CARTHAGE_NE1_ADAPT=0" \
    "ne1_adapt:CARTHAGE_NE1=1,CARTHAGE_EXPERT_GPU_MB=1712,CARTHAGE_ROUTE_DUMP=$R/route_adapt.bin" 2>&1 | tee -a "$R/queue.log"
rc=${PIPESTATUS[0]}
echo "== ab rc $rc $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"
if [ "$rc" -ne 0 ]; then echo "== end (step 1 failed: no E2E)" | tee -a "$R/queue.log"; exit "$rc"; fi
( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 1; done ) > "$R/smi_e2e.txt" &
smi=$!
timeout 3900 python3 research/n5/results/claude_backend/e2e1/e2e1.py run --engine 30b --work "$W" \
    --out "$R/e2e_30b.json" > "$R/e2e.log" 2>&1
rc=$?
kill "$smi"; wait "$smi" 2>/dev/null
echo "== e2e rc $rc vram_peak_mib $(sort -n "$R/smi_e2e.txt" | tail -1) $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"
grep "^e2e1:" "$R/e2e.log" | tee -a "$R/queue.log"
echo "== end $(date +%T)" | tee -a "$R/queue.log"
