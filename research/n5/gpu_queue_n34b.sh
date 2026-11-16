#!/bin/bash
# N34 queue b (2026-11-16, budget about 2 h 20: a 1-min dry run, then two E2E-2 rows of the 32-task suite, ~66 min each).
# N5 G457: KAT-Coder-V2.5-Dev through llama.cpp 5a4afd8, one change at a time against queue n34a's kat_off row
#   (26 of 32 in 3,802.1 s, 24.62 successful tasks per hour, 219 turns [measured]); the fit is reused (--n-cpu-moe 39,
#   18.92 tok/s, 3,108 MiB [measured, same binary and file]: not re-measured).
# Questions folded in:
#   kat_keep: thinking on with the template's preserve_thinking (the model card's setup; queue n34a's kat_on row ran
#     without it: 24 of 32). llama.cpp maps the history's thinking blocks to reasoning_content (server-chat.cpp:459).
#   kat_verify: thinking off + the harness's 'verify' variant (one bounded check before finishing): 5 of kat_off's 6
#     failures were hidden-test failures, not timeouts.
# Prediction [estimate]: each within 24-28 passes; a one-task difference is inside the control's repeat spread
#   (20-21), so the decision rule (G457) adopts a setting only at +2 passes or more, and then only after a repeat.
# Run: python3 tools/measuring_lock.py run -- bash research/n5/gpu_queue_n34b.sh WORK (a fresh directory outside the
#   repo and not directly under /tmp: G383). Env: QB34_OUT (results/n34/qb); a dry run: QB34_DRY=1 (the fake engine).
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QB34_OUT:-research/n5/results/n34/qb}
E2E=research/n5/results/claude_backend/e2e1/e2e1.py
SRV=/models/carthage-archive/build/llama.cpp-5a4afd8/bin/llama-server
KAT=/models/carthage-archive/gguf/kat-coder-v2.5-dev/Kwaipilot_KAT-Coder-V2.5-Dev-Q4_K_M.gguf
CTX=24576
N=39
LIMIT=375  # queue n34a's limit for this model: 300 s scaled by 23.7 / 18.92 tok/s
OFF='--chat-template-kwargs {"enable_thinking":false} --reasoning-budget 0'
KEEP='--chat-template-kwargs {"preserve_thinking":true}'
mkdir -p "$R"
load() { cut -d' ' -f1-3 /proc/loadavg; }
echo "== start $(date +%T) git $(git rev-parse --short HEAD) load $(load) server $($SRV --version 2>&1 | grep commit)" | tee -a "$R/queue.log"
timeout --kill-after=30 300 python3 "$E2E" run --engine fake --suite e2e2 --tasks roman --variant run,short,terse,verify \
    --work "$W.dry" --out "$R/dry.json" > "$R/dry.log" 2>&1
r=$?
echo "== dry run rc $r $(date +%T)" | tee -a "$R/queue.log"
[ "$r" = 0 ] || { echo "== dry run failed: stop" | tee -a "$R/queue.log"; exit 2; }
[ "${QB34_DRY:-0}" = 1 ] && { echo "== QB34_DRY: stop after the dry run" | tee -a "$R/queue.log"; exit 0; }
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
row kat_keep run,short,terse "$KEEP"
row kat_verify run,short,terse,verify "$OFF"
echo "== end $(date +%T)" | tee -a "$R/queue.log"
exit 0
