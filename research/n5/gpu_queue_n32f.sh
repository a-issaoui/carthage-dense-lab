#!/usr/bin/env bash
# N32 queue f (2026-11-14, budget 10 min): Claude Code E2E-1 on the 30B again, same setup as queue n32e, with G364 (a
# call without its opening <tool_call> is parsed) and G365 (a warm that moves no reuse boundary is skipped).
# Prediction: [estimate] 5 of 5 tasks (n32e: 2 of 5; its 3 failures were one-turn answers whose only fault was the
# missing tag); [calc] the 2.13 s a request waited for the previous warm (6 of n32e's 14 turns) is gone wherever the
# previous turn's prompt and prompt + answer end in the same 512-row block: there the client's TTFT = the server's;
# server TTFT 2.29 s per 512-row pass, decode 16.5-17.0 tok/s, VRAM peak 3,322 MiB as n32e [measured].
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32f.sh WORKDIR   (WORKDIR: fresh, outside the repo)
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.."
R=research/n5/results/n32/qf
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
