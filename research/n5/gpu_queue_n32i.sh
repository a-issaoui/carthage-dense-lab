#!/usr/bin/env bash
# N32 queue i (2026-11-14, budget 5 min): G366 d, a request's batched prefill pieces share one expert stream.
# One step: Claude Code E2E-1 on the 30B with no knob (CARTHAGE_MOE_SHARE defaults to 3), against queue h on the same
#   tasks (byte_identical: the same turns are expected). Predictions [calc, plans/2026-11-14_g366d_shared_stream.md,
#   tools/carthage_cost/moe.py prefill_group]:
#     TTFT [512, 512, 345] (first prompt) 7.14 -> 4.4-5.1 s; [512, 99] 4.29 -> 2.54 s; [512, 230] 4.30 -> 2.82 s;
#     one-piece turns 2.14 s and [512, <48] turns unchanged; session TTFT sum 62.4 -> 50-51 s; E2E 131 -> ~120 s;
#     expert_cache_blocks 750 -> 740-741; device after load 3,583 MiB, peak ~3,587 (<= 3,600); decode 23.7 tok/s
#     unchanged; 5 of 5. Also read: server_load_s (G370: 42.1 vs 49.6 s on the last two runs).
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32i.sh WORKDIR   (WORKDIR: fresh, outside the repo)
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.."
R=research/n5/results/n32/qi
mkdir -p "$R"
echo "== start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"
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
