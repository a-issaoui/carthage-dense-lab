#!/usr/bin/env bash
# N32 queue d (2026-11-14, budget 10 min): G363's probe. The 30B's prefill at 4,096 real tokens (qa/ids_code.txt) with
# passes of 512 / 1,024 / 2,048 / 4,096 rows, all experts on the CPU, 8,192 context, one warm-up + one timed run each.
# Prediction [calc, tools/carthage_cost/moe.py: one 15.4 GB expert stream per pass, attention not modelled, so the
# larger passes are lower bounds on time]: 19.51 / 9.76 / 4.88 / 2.44 s; VRAM 1,762 / 1,810 / 1,910 / 2,108 MiB
# (+ ~28 MiB the model does not count, queue n32b). The first token of every pass size is compared (a different one
# = a reassociation: its tier decides, not this probe).
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32d.sh
set -u
cd "$(dirname "$0")/../.."
M=/models/carthage-archive/models/cbin/qwen3-coder-30b-a3b-w4g128.cbin
R=research/n5/results/n32/qd
mkdir -p "$R"
echo "== start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"
for c in 512 1024 2048 4096; do
    ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 1; done ) > "$R/smi_$c.txt" &
    smi=$!
    CARTHAGE_MAX_LEN=8192 CARTHAGE_BATCH_IDS=research/n5/results/n32/qa/ids_code.txt timeout 900 \
        ./build/carthage-native prefillprof "$M" 4096 1 "$c" > "$R/prefill_$c.json" 2> "$R/prefill_$c.err"
    rc=$?
    kill "$smi"; wait "$smi" 2>/dev/null
    echo "== chunk $c rc $rc vram_peak_mib $(sort -n "$R/smi_$c.txt" | tail -1) $(cat "$R/prefill_$c.json") $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"
done
echo "== end $(date +%T)" | tee -a "$R/queue.log"
