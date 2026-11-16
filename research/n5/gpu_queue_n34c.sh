#!/bin/bash
# N34 queue c (2026-11-16, budget about 2 h 30: the probe ~30 min, seven configurations, then two 32-task E2E-2 rows
# of ~50-65 min; no row is repeated here).
# Questions folded in:
#   G460 speculation probe (KAT, llama.cpp 5a4afd8): n-gram drafting and the 0.8B draft model (GPU at n=40, CPU at
#     n=39) against the base; the batch curve (cost per verified row at 8..1,024 rows against one decoded token).
#     Prediction [calc, uniform routing]: saving 1.15 at 10 rows, 2.3 at 64, 4.1 at 128; the 0.8B on the GPU loses
#     to the base (n=40 is 13.68 tok/s against 18.92 [measured, n34a]) unless it accepts long runs.
#   G461 the client loop's three wastes [measured, n34a's kat_off]: 41 of 297 Bash calls refused by Claude Code's
#     command checks (17.3% of the output chars), Bash descriptions (7.0%), and a per-conversation billing header as
#     the first system block (no prefix shared across tasks: first turns ~17 s each). Row kat_lean = kat_off + the
#     permission bypass (the agent is boxed) + nodesc + nohdr. Prediction [calc]: output tokens 47,491 -> about
#     36,500, wall 3,802 s -> about 2,700 s if llama.cpp reuses the shared prefix on the hybrid (about 3,200 s if
#     not), passes 26-28. Each part is read on its own from the transcript (refusals, description chars, first-turn
#     prompt time and cache_read), so one row serves the three.
#   The card's settings (user 2026-11-16: sampling allowed for KAT if it clearly beats greedy): row kat_card =
#     thinking off, temperature 0.7, top_p 0.8, top_k 20, presence penalty 1.5, seed 0. Prediction [estimate]: 24-29.
#   Load mode (found 2026-11-16 in queue n34a's own logs: "tensor overrides to CPU are used with mmap enabled -
#     consider using --load-mode none"; a 6 GB-card report gives 10 -> 13.5 tok/s for it [reported, not ours]): probe
#     configuration nommap. Prediction [estimate]: +0-35% decode; resident RAM +19.9 GiB (30 GiB host: fits).
#     The rows use it only if the probe's nommap decode beats base by more than 5% (recorded in queue.log).
#   Fewer experts per token (2610.28369: static k is the baseline to beat): probe configurations k7 / k6 through
#     --override-kv, speed and answer drift only (numerics change: no row here). Prediction [calc]: bytes per token
#     -12.5% / -25%, decode +8% / +17% if 60% of token time is expert reads [estimate].
# Decision rules: G457's (+2 passes over kat_off's 26, then a repeat) for kat_card; kat_lean is adopted if passes
#   >= 26 and tasks per hour rise by more than the 5% row noise.
# Run: python3 tools/measuring_lock.py run -- bash research/n5/gpu_queue_n34c.sh WORK
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QC34_OUT:-research/n5/results/n34/qc}
E2E=research/n5/results/claude_backend/e2e1/e2e1.py
SRV=/models/carthage-archive/build/llama.cpp-5a4afd8/bin/llama-server
G=/models/carthage-archive/gguf
KAT=$G/kat-coder-v2.5-dev/Kwaipilot_KAT-Coder-V2.5-Dev-Q4_K_M.gguf
D4=$G/qwen3.5-0.8b/Qwen3.5-0.8B-Q4_0.gguf
CTX=24576
N=39
LIMIT=375
OFF='--chat-template-kwargs {"enable_thinking":false} --reasoning-budget 0'
mkdir -p "$R"
load() { cut -d' ' -f1-3 /proc/loadavg; }
echo "== start $(date +%T) git $(git rev-parse --short HEAD) load $(load) server $($SRV --version 2>&1 | grep commit)" | tee -a "$R/queue.log"
timeout --kill-after=30 300 python3 "$E2E" run --engine fake --suite e2e2 --tasks roman --variant run,short,terse,free,nohdr,nodesc \
    --work "$W.dry" --out "$R/dry.json" > "$R/dry.log" 2>&1
r=$?
echo "== dry run rc $r $(date +%T)" | tee -a "$R/queue.log"
[ "$r" = 0 ] || { echo "== dry run failed: stop" | tee -a "$R/queue.log"; exit 2; }
[ "${QC34_DRY:-0}" = 1 ] && { echo "== QC34_DRY: stop after the dry run" | tee -a "$R/queue.log"; exit 0; }
timeout 3000 python3 research/n5/results/n34/spec_probe.py "$R/spec_probe.json" \
    "base=--n-cpu-moe $N" "ngram=--n-cpu-moe $N --spec-type ngram-mod" \
    "draft_cpu=--n-cpu-moe $N -md $D4 -ngld 0 --spec-draft-n-max 16" "draft_gpu=--n-cpu-moe 40 -md $D4 -ngld 99 --spec-draft-n-max 16" \
    "nommap=--n-cpu-moe $N --load-mode none" \
    "k7=--n-cpu-moe $N --override-kv qwen35moe.expert_used_count=int:7" \
    "k6=--n-cpu-moe $N --override-kv qwen35moe.expert_used_count=int:6" > "$R/spec_probe.log" 2>&1
echo "== probe rc $? $(date +%T) load $(load)" | tee -a "$R/queue.log"
LM=$(python3 -I -c 'import json, sys
t = {r["name"]: r["new"]["tok_s"] for r in json.load(open(sys.argv[1])) if "new" in r}
print("--load-mode none" if t.get("nommap", 0) > 1.05 * t["base"] else "")' "$R/spec_probe.json" 2>/dev/null)
echo "== load mode for the rows: '${LM}'" | tee -a "$R/queue.log"
row() {  # row NAME VARIANT SERVER_ARGS
    local name=$1 variant=$2 args="--n-cpu-moe $N $LM $3"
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
row kat_lean run,short,terse,free,nohdr,nodesc "$OFF"
row kat_card run,short,terse "$OFF --temp 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.5 --seed 0"
echo "== end $(date +%T)" | tee -a "$R/queue.log"
exit 0
