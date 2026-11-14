#!/usr/bin/env bash
# N32 queue k (2026-11-14, budget 2 h: two Carthage rows of ~20-25 min, the challenger ~50-70 min at half Carthage's
# decode rate; its hard limit is 12 scaled task limits):
# G372, fewer output tokens per task, and the first challenger row of the agent model evaluation, all on E2E-2
# (12 hidden-test tasks). Control: queue j's plain run on the same binaries (9 of 12, 1,465.9 s, 114 turns, 24,642
# output tokens; 36 s of it the 3 s stdin wait each task had until this harness: G377 d).
# Step 0: Carthage 30B, --variant run (the agent may execute python3). Prediction [calc, wall = turns x 3.27 s +
#   tokens / 22.8]: the traced-by-hand prose goes (-10 to -19% output tokens), turns +0 to +12 (one run per traced
#   check): 1,220-1,400 s, passes >= 9 of 12.
# Step 1: Carthage 30B, --variant run,terse. Prediction [calc]: -19 to -30% output tokens at the same turns as step 0:
#   1,100-1,300 s, passes >= 9 of 12. A variant under 9 passes is dropped whatever its time (G372).
# Step 2: GLM-4.7-Flash Q4_K_M through llama.cpp, if its download is complete and its sha256 matches: the -ngl fit
#   under the same 3,600 MiB cap, then E2E-2 with the task limit scaled by the decode ratio to Carthage's 30B (23.7
#   tok/s served / the fit's tok/s: G377 b), so the pass count reads the model and the wall time reads the runtime;
#   passes inside 300 s are read from the per-task times. No prediction of the challenger: it is being measured.
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32k.sh WORKDIR   (WORKDIR: fresh, outside the repo)
# Env: GLM_GGUF, NGL_MAX (default 9), QK_OUT (default results/n32/qk); a dry run: QK_ENGINE=fake QK_TASKS=roman.
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QK_OUT:-research/n5/results/n32/qk}
G=${GLM_GGUF:-/models/carthage-archive/gguf/glm-4.7-flash/GLM-4.7-Flash-Q4_K_M.gguf}
GLM_BYTES=18312339808
GLM_SHA=29837ed2c0fc5f51981adf8ac8083fcf80743c598381f13e9f06cbad0498b174
E2E=research/n5/results/claude_backend/e2e1/e2e1.py
mkdir -p "$R"
fit=-1; fit_tok_s=0
# shellcheck source=research/n5/llama_fit.sh
. research/n5/llama_fit.sh
load() { cut -d' ' -f1-3 /proc/loadavg; }
echo "== start $(date +%T) git $(git rev-parse --short HEAD) load $(load)" | tee -a "$R/queue.log"
rc=0
for v in run run,terse; do
    n=${v/,/_}
    timeout 3900 python3 "$E2E" run --engine "${QK_ENGINE:-30b}" --suite e2e2 ${QK_TASKS:+--tasks "$QK_TASKS"} \
        --variant "$v" --work "$W.$n" \
        --out "$R/e2e2_30b_$n.json" > "$R/e2e2_30b_$n.log" 2>&1
    r=$?; [ "$r" = 0 ] || rc=1
    echo "== e2e2 carthage variant $v rc $r $(date +%T) load $(load)" | tee -a "$R/queue.log"
    grep "^e2e1:" "$R/e2e2_30b_$n.log" | tee -a "$R/queue.log"
done
if [ "$(stat -c %s "$G" 2>/dev/null)" != "$GLM_BYTES" ]; then
    echo "== glm: the download is not complete ($(stat -c %s "$G" 2>/dev/null) of $GLM_BYTES B): row skipped" | tee -a "$R/queue.log"
    exit "$rc"
fi
[ "$(sha256sum "$G" | cut -d' ' -f1)" = "$GLM_SHA" ] || { echo "== glm: sha256 mismatch: row skipped" | tee -a "$R/queue.log"; exit 4; }
echo "== glm sha256 ok $(date +%T) load $(load)" | tee -a "$R/queue.log"
llama_fit "$G" 3600 18591 "$R" "${NGL_MAX:-9}" || { echo "== glm: no -ngl fits" | tee -a "$R/queue.log"; exit 3; }
limit=$(python3 -I -c 'import sys; print(int(max(300, 300 * 23.7 / float(sys.argv[1]))))' "$fit_tok_s")
( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 1; done ) > "$R/smi_glm.txt" &
smi=$!
E2E1_GGUF="$G" E2E1_LLAMA_NGL="$fit" timeout $((limit * 12 + 900)) python3 "$E2E" run --engine llama30b --suite e2e2 \
    --task-timeout "$limit" --work "$W.glm" --out "$R/e2e2_glm.json" > "$R/e2e2_glm.log" 2>&1
r=$?; [ "$r" = 0 ] || rc=1
kill "$smi"; wait "$smi" 2>/dev/null
echo "== e2e2 glm ngl $fit limit_s $limit rc $r vram_peak_mib $(sort -n "$R/smi_glm.txt" | tail -1) $(date +%T) load $(load)" | tee -a "$R/queue.log"
grep "^e2e1:" "$R/e2e2_glm.log" | tee -a "$R/queue.log"
echo "== end $(date +%T)" | tee -a "$R/queue.log"
exit "$rc"
