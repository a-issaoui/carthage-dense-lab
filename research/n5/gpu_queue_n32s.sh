#!/usr/bin/env bash
# N32 queue s (2026-11-14, budget 10 min: 6 loads of the 30B at ~75 s): G356 c, the 2..16-row pass through HG1 with
# its resident experts' rows on the GPU (NE1 kernels over M x k slots) and the others in the rows function.
# Rows: vprof distinct K = 16, 4 with CARTHAGE_ROWS_HG1=0 (the control on the same binaries: the cache is loaded but
# the rows pass is all-CPU, as queue r) and K = 16, 8, 4, 2 with it on; the same adaptive cache (1,712 MB) warmed by
# 64 one-row greedy steps in every row; the argmax tokens of control and new must be equal (byte_identical tier).
# Predictions [calc]: pass = (1 - hit) x CPU ms of the control + its GPU wait + 7 ms; at the served hit share 0.47
# with queue r's CPU 300 / 159 / 122 / 81 ms and wait 66 / 34 / 17 / 10 ms at K = 16 / 8 / 4 / 2:
#   K = 16: 232 ms (control 373); K = 8: 137; K = 4: 93; K = 2: 60. The hit share of these synthetic rows is read
#   from the engine's "NE1 rows" line and the prediction is re-evaluated at it (the model under test is the formula).
#   GPU side [estimate]: 16 rows x 8 slots, ~60 resident slots per layer x 2.5 MB x 48 = 7.2 GB of cache reads,
#   <= 72 ms, concurrent with the CPU's ~159 ms: the wait must not grow by more than that.
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32s.sh
set -u
cd "$(dirname "$0")/../.." || exit 2
M=/models/carthage-archive/models/cbin/qwen3-coder-30b-a3b-w4g128.cbin
R=${QS_OUT:-research/n5/results/n32/qs}
IT=${QS_ITERS:-8}
mkdir -p "$R"
stamp() { echo "== $1 $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"; }
stamp "start git $(git rev-parse --short HEAD)"
[ -f "$M" ] || { stamp "no model: stop"; exit 2; }
rc=0
for row in "1 16" "0 16" "1 4" "0 4" "1 8" "1 2"; do
    set -- $row
    n="vprof_hg1rows$1_k$2_c3000"
    CARTHAGE_ROWS_HG1=$1 CARTHAGE_NE1=1 CARTHAGE_EXPERT_GPU_MB=1712 CARTHAGE_VPROF_WARM=64 CARTHAGE_MAX_LEN=4096 \
        timeout --kill-after=30 420 ./build/carthage-native vprof "$M" "$2" "$IT" distinct 3000 \
        > "$R/$n.json" 2> "$R/$n.err"
    r=$?
    stamp "$n rc $r $(tail -1 "$R/$n.json") | $(grep -h '^NE1' "$R/$n.err" | tr '\n' ' ')"
    [ "$r" = 0 ] || { rc=1; [ "$row" = "1 16" ] && { stamp "first row failed: stop"; exit 2; }; }
done
for k in 16 4; do
    a=$(grep -h argmax "$R/vprof_hg1rows1_k${k}_c3000.err"); b=$(grep -h argmax "$R/vprof_hg1rows0_k${k}_c3000.err")
    if [ -n "$a" ] && [ "$a" = "$b" ]; then stamp "tokens K=$k equal: $a"; else stamp "TOKENS K=$k DIFFER: $a / $b"; rc=1; fi
done
stamp "end"
exit "$rc"
