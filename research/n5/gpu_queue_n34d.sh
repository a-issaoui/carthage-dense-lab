#!/bin/bash
# N34 queue d (2026-11-16, budget about 2 h 15: two 32-task E2E-2 rows of ~65 min on KAT through llama.cpp 5a4afd8).
# Questions folded in (queue n34c's read):
#   G461 / G473 row kat_nohdr = kat_off + CLAUDE_CODE_ATTRIBUTION_HEADER=0 only. Prediction [calc from n34c's
#     kat_lean]: first-turn time to first token 242 s -> about 70 s over the row, wall 3,802 s -> about 3,630 s
#     (+-5% row noise), tokens within 5% of 47,491. Passes: the first sample of the prompt-change band (G473):
#     22-30 would all be inside it; adopted on wall time if passes >= 24.
#   G464 row kat_k6 = kat_nohdr + 6 experts per token (--override-kv). Prediction [calc from the probe's 22.9
#     against 18.3 tok/s]: decode time x 0.80, wall about 3,050 s if turns stay; passes read against kat_nohdr and
#     the band, a drop of more than 4 closes the lever for this model.
# Run: python3 tools/measuring_lock.py run -- bash research/n5/gpu_queue_n34d.sh WORK
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QD34_OUT:-research/n5/results/n34/qd}
E2E=research/n5/results/claude_backend/e2e1/e2e1.py
SRV=/models/carthage-archive/build/llama.cpp-5a4afd8/bin/llama-server
G=/models/carthage-archive/gguf
KAT=$G/kat-coder-v2.5-dev/Kwaipilot_KAT-Coder-V2.5-Dev-Q4_K_M.gguf
CTX=24576
N=39
LIMIT=375
OFF='--chat-template-kwargs {"enable_thinking":false} --reasoning-budget 0'
mkdir -p "$R"
load() { cut -d' ' -f1-3 /proc/loadavg; }
echo "== start $(date +%T) git $(git rev-parse --short HEAD) load $(load) server $($SRV --version 2>&1 | grep commit)" | tee -a "$R/queue.log"
timeout --kill-after=30 300 python3 "$E2E" run --engine fake --suite e2e2 --tasks roman --variant run,short,terse,nohdr \
    --work "$W.dry" --out "$R/dry.json" > "$R/dry.log" 2>&1
r=$?
echo "== dry run rc $r $(date +%T)" | tee -a "$R/queue.log"
[ "$r" = 0 ] || { echo "== dry run failed: stop" | tee -a "$R/queue.log"; exit 2; }
[ "${QD34_DRY:-0}" = 1 ] && { echo "== QD34_DRY: stop after the dry run" | tee -a "$R/queue.log"; exit 0; }
row() {  # row NAME VARIANT SERVER_ARGS
    local name=$1 variant=$2 args="--n-cpu-moe $N $3"
    ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 1; done ) > "$R/smi_$name.txt" &
    local smi=$!
    E2E1_LLAMA_SERVER="$SRV" E2E1_GGUF="$KAT" E2E1_LLAMA_NGL=99 E2E1_LLAMA_ARGS="$args" E2E1_MAX_LEN_LLAMA30B=$CTX \
        timeout $((LIMIT * 32 + 900)) python3 "$E2E" run --engine llama30b --suite e2e2 --variant "$variant" \
        --task-timeout "$LIMIT" --work "$W.$name" --out "$R/e2e2_$name.json" > "$R/e2e2_$name.log" 2>&1
    local r=$?
    kill "$smi"; wait "$smi" 2>/dev/null
    echo "== e2e2 $name rc $r vram_peak_mib $(sort -n "$R/smi_$name.txt" | tail -1) $(date +%T) load $(load)" | tee -a "$R/queue.log"
    grep "^e2e1:" "$R/e2e2_$name.log" | tee -a "$R/queue.log"
    python3 -I -c 'import json, sys; s = json.load(open(sys.argv[1]))["score"]; print("== score", sys.argv[2], {k: s[k] for k in ("passed", "wall_s", "successful_tasks_per_hour", "turns", "output_tokens")})' \
        "$R/e2e2_$name.json" "$name" 2>/dev/null | tee -a "$R/queue.log"
}
row kat_nohdr run,short,terse,nohdr "$OFF"
row kat_k6 run,short,terse,nohdr "$OFF --override-kv qwen35moe.expert_used_count=int:6"
echo "== end $(date +%T)" | tee -a "$R/queue.log"
exit 0
