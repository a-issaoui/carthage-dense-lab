#!/usr/bin/env bash
# N32 queue e (2026-11-14, budget 30 min): two questions on the 30B, cheap one first.
# 1. G363 (a): is the prefill byte-identical across pass sizes? prefillprof at 4,096 real tokens with passes of 512
#    and 2,048 rows prints the FNV of the last logits. Equal digests = byte_identical (the served pass size is then
#    free to follow the VRAM model); different = a reassociation, its tier's gates decide. No prediction: the check
#    is the evidence. Times as queue n32d [measured]: 20.6 / 10.9 s.
# 2. G355: Claude Code E2E-1 (5 tasks, --bare) on the 30B through build/carthage-server, 8,192 context, fp16 KV, the
#    hot-expert cache at 716 blocks (CARTHAGE_EXPERT_GPU_MB=1712, default placement), --reuse 512 --warm.
#    Prediction [calc, tools/carthage_cost/moe.py --max-len 8192 --cap-mib 3540; prompts of 1.1-1.9k tokens as the
#    7B's run r2 measured]: a fresh prompt = 3-4 passes of 512 rows at 2.44 s = TTFT 7.3-9.8 s; a turn that reuses
#    its whole 512-row chunks = 1-2 passes = 2.4-4.9 s; decode 16.1 tok/s at hit 0, 18.0 at the default placement's
#    12% (n32b measured 17.9); VRAM peak 3,474 + ~28 unmodelled = 3,502 MiB (kill at 3,600).
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32e.sh WORKDIR   (WORKDIR: fresh, outside the repo)
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.."
M=/models/carthage-archive/models/cbin/qwen3-coder-30b-a3b-w4g128.cbin
R=research/n5/results/n32/qe
mkdir -p "$R"
echo "== start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"
for c in 512 2048; do
    CARTHAGE_MAX_LEN=8192 CARTHAGE_BATCH_IDS=research/n5/results/n32/qa/ids_code.txt timeout 900 \
        ./build/carthage-native prefillprof "$M" 4096 1 "$c" > "$R/prefill_$c.json" 2> "$R/prefill_$c.err"
    echo "== chunk $c rc $? $(cat "$R/prefill_$c.json") $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"
done
( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 1; done ) > "$R/smi_e2e.txt" &
smi=$!
timeout 3900 python3 research/n5/results/claude_backend/e2e1/e2e1.py run --engine 30b --work "$W" \
    --out "$R/e2e_30b.json" > "$R/e2e.log" 2>&1
rc=$?
kill "$smi"; wait "$smi" 2>/dev/null
echo "== e2e rc $rc vram_peak_mib $(sort -n "$R/smi_e2e.txt" | tail -1) $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"
grep "^e2e1:" "$R/e2e.log" | tee -a "$R/queue.log"
echo "== end $(date +%T)" | tee -a "$R/queue.log"
