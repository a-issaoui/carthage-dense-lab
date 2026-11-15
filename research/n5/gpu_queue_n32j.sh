#!/usr/bin/env bash
# N32 queue j (2026-11-14, budget 75 min: two runtimes x 12 hidden-test tasks at <= 300 s each, expected ~40 min):
# G368 (1), llama.cpp as the reference runtime on the 30B on the same E2E-1 tasks, and G371, E2E-2 on both runtimes.
# Step 0: E2E-2 (12 hidden-test tasks) on Carthage's 30B: the fastest and the control. Prediction [estimate]: 8-11 of
#   12, 25-50 s per task.
# Step 1 (fit): the largest -ngl whose device memory after load and a 64-token completion at -c 8192 stays under the
#   same cap as Carthage (3,600 MiB on the device, the display included): tried downwards from NGL_MAX. Estimate
#   [estimate]: a Q4_K_M layer ~385 MiB, the compute buffers ~300-500 MiB: 6-8 layers.
# Step 2: Claude Code E2E-1 with --engine llama30b at that -ngl. Read against queue i (Carthage, 5 of 5, 124.1 s,
#   decode 23.7 tok/s, TTFT 2.1-4.2 s): tasks passed, wall time, the server's own prompt / predicted tok/s, bare
#   <tool_call> endings. No prediction of llama.cpp's speed is made: it is the reference being measured.
# Step 3: E2E-2 on llama.cpp at the same -ngl (Q4_K_M weights: the model + its runtime, against step 0).
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32j.sh WORKDIR   (WORKDIR: fresh, outside the repo)
# Env: E2E1_GGUF (default: the 30B Q4_K_M), NGL_MAX (default 9), QJ_OUT (default results/n32/qj).
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QJ_OUT:-research/n5/results/n32/qj}
G=${E2E1_GGUF:-/models/carthage-archive/gguf/qwen3-coder-30b/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf}
CAP=3600
PORT=18591
mkdir -p "$R"
[ -r "$G" ] || { echo "no GGUF at $G" | tee -a "$R/queue.log"; exit 2; }
echo "== start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"
timeout 3900 python3 research/n5/results/claude_backend/e2e1/e2e1.py run --engine 30b --suite e2e2 \
    --work "$W.e2e2c" --out "$R/e2e2_30b.json" > "$R/e2e2_30b.log" 2>&1
echo "== e2e2 carthage rc $? $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"
grep "^e2e1:" "$R/e2e2_30b.log" | tee -a "$R/queue.log"
ngl=${NGL_MAX:-9}
fit=-1
while [ "$ngl" -ge 0 ]; do
    setpriv --pdeathsig TERM /usr/local/bin/llama-server -m "$G" --host 127.0.0.1 --port "$PORT" -c 8192 -np 1 \
        --temp 0 --seed 0 -ngl "$ngl" > "$R/fit_ngl$ngl.log" 2>&1 &
    pid=$!
    ok=0
    for _ in $(seq 600); do
        kill -0 "$pid" 2>/dev/null || break
        if curl -s -m 2 "http://127.0.0.1:$PORT/health" | grep -q '"ok"'; then ok=1; break; fi
        sleep 1
    done
    used=0
    if [ "$ok" = 1 ]; then
        curl -s -m 300 "http://127.0.0.1:$PORT/completion" -H 'Content-Type: application/json' \
            -d '{"prompt": "def quicksort(a):", "n_predict": 64, "temperature": 0, "seed": 0}' \
            > "$R/fit_ngl$ngl.json" || ok=0
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    fi
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    echo "== fit ngl $ngl ok $ok device_mib $used $(date +%T)" | tee -a "$R/queue.log"
    if [ "$ok" = 1 ] && [ "$used" -le "$CAP" ]; then fit=$ngl; break; fi
    ngl=$((ngl - 1))
done
[ "$fit" -ge 0 ] || { echo "== no -ngl fits" | tee -a "$R/queue.log"; exit 3; }
python3 -I -c 'import json,sys; t=json.load(open(sys.argv[1]))["timings"]; print("== fit timings prompt_tok_s %.1f predicted_tok_s %.2f" % (t["prompt_per_second"], t["predicted_per_second"]))' \
    "$R/fit_ngl$fit.json" | tee -a "$R/queue.log"
( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 1; done ) > "$R/smi_e2e.txt" &
smi=$!
E2E1_GGUF="$G" E2E1_LLAMA_NGL="$fit" timeout 3900 python3 research/n5/results/claude_backend/e2e1/e2e1.py run \
    --engine llama30b --work "$W" --out "$R/e2e_llama30b.json" > "$R/e2e.log" 2>&1
rc=$?
kill "$smi"; wait "$smi" 2>/dev/null
echo "== e2e ngl $fit rc $rc vram_peak_mib $(sort -n "$R/smi_e2e.txt" | tail -1) $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"
grep "^e2e1:" "$R/e2e.log" | tee -a "$R/queue.log"
E2E1_GGUF="$G" E2E1_LLAMA_NGL="$fit" timeout 3900 python3 research/n5/results/claude_backend/e2e1/e2e1.py run \
    --engine llama30b --suite e2e2 --work "$W.e2e2l" --out "$R/e2e2_llama30b.json" > "$R/e2e2_llama30b.log" 2>&1
echo "== e2e2 llama ngl $fit rc $? $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"
grep "^e2e1:" "$R/e2e2_llama30b.log" | tee -a "$R/queue.log"
echo "== end $(date +%T)" | tee -a "$R/queue.log"
exit "$rc"
