#!/usr/bin/env bash
# N32 queue h (2026-11-14, budget 7 min): G360 + G359 (2), the expert cache sized at load and NE1 the served default.
# Step 1 (fail fast, ~1 min): an explicit budget above the device (CARTHAGE_NE1=1 CARTHAGE_EXPERT_GPU_MB=4000) on the
#   30B. Prediction: the load refuses with "expert budget: ... exceed the ... MiB free" (before: a raw cudaMalloc out
#   of memory in the KV allocation), exit code non-zero, no cache allocated.
# Step 2 (~5 min): Claude Code E2E-1 on the 30B with no expert knob (e2e1.py sets the cap only), against queue g
#   (716 blocks by hand: 5 of 5, 147.5 s, decode 23.5 tok/s, TTFT 2.16-2.17 s per 512-row pass, 3,501.8 MiB after
#   load, peak 3,506). Predictions [calc, plans/2026-11-14_g360_expert_budget_at_load.md]:
#     expert_cache_blocks 750 = floor((3,600 - 16 - 1,789.8) MiB / 2,506,752 B); device after load 3,583 MiB;
#     peak ~3,587 MiB (<= 3,600); decode 23.5-24 tok/s; TTFT within 1% of queue g; 5 of 5; no <tool_call> tag in a
#     text block (G368 2).
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32h.sh WORKDIR   (WORKDIR: fresh, outside the repo)
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.."
M=/models/carthage-archive/models/cbin/qwen3-coder-30b-a3b-w4g128.cbin
R=research/n5/results/n32/qh
mkdir -p "$R"
echo "== start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"
CARTHAGE_NE1=1 CARTHAGE_EXPERT_GPU_MB=4000 timeout 300 build/carthage-native session "$M" 1 8192 \
    < /dev/null > "$R/over.out" 2> "$R/over.err"
rc=$?
echo "== over rc $rc $(date +%T): $(grep -m1 'expert budget' "$R/over.err" | cut -c1-240)" | tee -a "$R/queue.log"
if [ "$rc" -eq 0 ] || [ "$rc" -eq 124 ] || ! grep -q 'expert budget' "$R/over.err"; then
    echo "== end (step 1 failed: no E2E)" | tee -a "$R/queue.log"; exit 1
fi
( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 1; done ) > "$R/smi_e2e.txt" &
smi=$!
timeout 3900 python3 research/n5/results/claude_backend/e2e1/e2e1.py run --engine 30b --work "$W" \
    --out "$R/e2e_30b.json" > "$R/e2e.log" 2>&1
rc=$?
kill "$smi"; wait "$smi" 2>/dev/null
echo "== e2e rc $rc vram_peak_mib $(sort -n "$R/smi_e2e.txt" | tail -1) $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"
grep "^e2e1:" "$R/e2e.log" | tee -a "$R/queue.log"
echo "== end $(date +%T)" | tee -a "$R/queue.log"
exit "$rc"
