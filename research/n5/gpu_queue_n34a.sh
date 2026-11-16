#!/bin/bash
# N34 queue a (2026-11-16, budget about 2 h 30: three fits of ~5 min, two E2E-2 rows of 12 tasks, then at most one).
# N5 G443: Qwen3.6-35B-A3B and KAT-Coder-V2.5-Dev (both qwen3_5_moe, Q4_K_M GGUFs, sha256 checked at download) through
# llama.cpp 5a4afd8 (its own prefix; the reference rows' 98e57ca stays), against the Qwen3-Coder-30B control.
# Questions folded in:
#   Speed: each model's --n-cpu-moe fit under the 3,600 MiB cap at -c 24,576 and the server's own decode rate on a
#     64-token completion; Qwen3-Coder-30B on the same build for a same-runtime comparison. Prediction [calc, G443]:
#     8-12 tok/s decode for the 35B (3 B active parameters, the experts that do not fit read from host RAM).
#   Quality per hour: E2E-2 (12 tasks) with thinking off for both 35B models; then thinking on for the better one only
#     (sequential gate: thinking on is run only if that model's row passes at least as many tasks as the other).
#   Control: Qwen3-Coder-30B on Carthage, queue n33a: 8 of 12 in 615.6 s (46.8 successful tasks per hour) [measured].
# Decision rule (G443): a model that beats the control on passed tasks per hour is a measured winner and opens the
#   engine plan (research/n5/plans q36: stages 1-8); otherwise the 35B family stays on llama.cpp only.
# Run: python3 tools/measuring_lock.py run -- bash research/n5/gpu_queue_n34a.sh WORK (a fresh directory outside the
#   repo and not directly under /tmp: G383). Env: QA34_OUT (results/n34/qa); a dry run: QA34_DRY=1 (the fake engine).
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QA34_OUT:-research/n5/results/n34/qa}
E2E=research/n5/results/claude_backend/e2e1/e2e1.py
SRV=/models/carthage-archive/build/llama.cpp-5a4afd8/bin/llama-server
G=/models/carthage-archive/gguf
Q36=$G/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
KAT=$G/kat-coder-v2.5-dev/Kwaipilot_KAT-Coder-V2.5-Dev-Q4_K_M.gguf
QC=$G/qwen3-coder-30b/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
CTX=24576
OFF='--chat-template-kwargs {"enable_thinking":false} --reasoning-budget 0'
mkdir -p "$R"
# shellcheck source=research/n5/llama_fit.sh
. research/n5/llama_fit.sh
load() { cut -d' ' -f1-3 /proc/loadavg; }
echo "== start $(date +%T) git $(git rev-parse --short HEAD) load $(load) server $($SRV --version 2>&1 | grep commit)" | tee -a "$R/queue.log"
timeout --kill-after=30 300 python3 "$E2E" run --engine fake --suite e2e2 --tasks roman --variant run,short,terse \
    --work "$W.dry" --out "$R/dry.json" > "$R/dry.log" 2>&1
r=$?
echo "== dry run rc $r $(date +%T)" | tee -a "$R/queue.log"
[ "$r" = 0 ] || { echo "== dry run failed: stop" | tee -a "$R/queue.log"; exit 2; }
[ "${QA34_DRY:-0}" = 1 ] && { echo "== QA34_DRY: stop after the dry run" | tee -a "$R/queue.log"; exit 0; }
declare -A N TOK
for m in q36 kat qc; do
    case $m in q36) f=$Q36; nmax=40;; kat) f=$KAT; nmax=40;; qc) f=$QC; nmax=48;; esac
    # shellcheck disable=SC2086
    if llama_fit_moe "$SRV" "$f" 3600 18592 "$R" "$CTX" "$nmax" --jinja $([ "$m" = qc ] || echo $OFF); then
        N[$m]=$fit_n; TOK[$m]=$fit_tok_s
    else
        N[$m]=-1; TOK[$m]=0
    fi
    for x in "$R"/fitmoe_n*; do mv "$x" "${x/fitmoe_/fitmoe_${m}_}"; done
    echo "== fit $m n_cpu_moe ${N[$m]} tok_s ${TOK[$m]} $(date +%T) load $(load)" | tee -a "$R/queue.log"
done
row() {  # row NAME GGUF N TOK_S THINK(off|on)
    local name=$1 f=$2 n=$3 tok=$4 think=$5 limit args
    [ "$n" -ge 0 ] || { echo "== row $name: no fit, skipped" | tee -a "$R/queue.log"; return 1; }
    # the task limit scaled by the decode rate against Carthage's 23.7 tok/s (the rule of queue n32k)
    limit=$(python3 -I -c 'import sys; print(int(max(300, 300 * 23.7 / float(sys.argv[1]))))' "$tok")
    args="--n-cpu-moe $n"
    [ "$think" = off ] && args="$args $OFF"
    ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 1; done ) > "$R/smi_$name.txt" &
    local smi=$!
    E2E1_LLAMA_SERVER="$SRV" E2E1_GGUF="$f" E2E1_LLAMA_NGL=99 E2E1_LLAMA_ARGS="$args" E2E1_MAX_LEN_LLAMA30B=$CTX \
        timeout $((limit * 12 + 900)) python3 "$E2E" run --engine llama30b --suite e2e2 --variant run,short,terse \
        --task-timeout "$limit" --work "$W.$name" --out "$R/e2e2_$name.json" > "$R/e2e2_$name.log" 2>&1
    local r=$?
    kill "$smi"; wait "$smi" 2>/dev/null
    echo "== e2e2 $name n_cpu_moe $n limit_s $limit rc $r vram_peak_mib $(sort -n "$R/smi_$name.txt" | tail -1) $(date +%T) load $(load)" | tee -a "$R/queue.log"
    grep "^e2e1:" "$R/e2e2_$name.log" | tee -a "$R/queue.log"
    python3 -I -c 'import json, sys; s = json.load(open(sys.argv[1]))["score"]; print("== score", sys.argv[2], {k: s[k] for k in ("passed", "wall_s", "successful_tasks_per_hour", "turns", "output_tokens")})' \
        "$R/e2e2_$name.json" "$name" 2>/dev/null | tee -a "$R/queue.log"
    return "$r"
}
row q36_off "$Q36" "${N[q36]}" "${TOK[q36]}" off
row kat_off "$KAT" "${N[kat]}" "${TOK[kat]}" off
passed() { python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["score"]["passed"])' "$1" 2>/dev/null || echo -1; }
pq=$(passed "$R/e2e2_q36_off.json"); pk=$(passed "$R/e2e2_kat_off.json")
if [ "$pq" -ge "$pk" ]; then row q36_on "$Q36" "${N[q36]}" "${TOK[q36]}" on; else row kat_on "$KAT" "${N[kat]}" "${TOK[kat]}" on; fi
echo "== end $(date +%T)" | tee -a "$R/queue.log"
exit 0
