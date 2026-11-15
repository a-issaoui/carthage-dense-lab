#!/usr/bin/env bash
# N32 queue q (2026-11-14, budget 15 min: 9 loads of the 30B at ~70 s, each with a few seconds of timed passes):
# G374 a, the open +88% miss of the 9-16-row verify pass (queue p: 634 ms fitted against <= 337 ms [calc]).
# `carthage-native vprof` times a K-row verify pass on today's all-CPU row path and splits it with the engine's
# moe_prof_ counters (routing-sync wait = the GPU part the host waits for; CPU experts); CARTHAGE_ROUTE_DUMP gives
# the distinct experts and expert-rows of the same passes.
# Rows: distinct tokens at K = 1, 2, 4, 8, 12, 16 on a 3,000-row context; K = 16 on a 500-row context (the GPU part
# against context); K = 16 and K = 4 with the same token in every row (8 blocks per layer, 16 or 4 rows each: the
# cost of expert-rows with the block reads held fixed).
# Predictions [calc] (model: pass = 12 ms + 30 ms x blocks per layer / 4.24):
#   same,16 and same,4: 8 blocks -> 69 ms each if only block reads cost; anything above is CPU compute per
#     expert-row (candidate 1) and gives its price: (same,16 - same,4) / (96 expert-rows x 48 layers).
#   distinct,K: 12 + 7.08 ms x blocks per layer (the dump gives blocks); a pass above that by > 15% with
#     moe_cpu_ms carrying the excess = per-row compute; with moe_sync_wait_ms carrying it = the GPU part
#     (candidates 3, 4), which K = 16 at 500 rows of context then separates from attention.
#   [estimate] the 9-16 class is compute-bound on the CPU: same,16 well above 69 ms.
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32q.sh
# Env: QQ_OUT (default results/n32/qq), QQ_ITERS (8).
set -u
cd "$(dirname "$0")/../.." || exit 2
M=/models/carthage-archive/models/cbin/qwen3-coder-30b-a3b-w4g128.cbin
R=${QQ_OUT:-research/n5/results/n32/qq}
IT=${QQ_ITERS:-8}
mkdir -p "$R"
stamp() { echo "== $1 $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"; }
stamp "start git $(git rev-parse --short HEAD)"
[ -f "$M" ] || { stamp "no model: stop"; exit 2; }
rc=0
for row in "distinct 1 3000" "distinct 2 3000" "distinct 4 3000" "distinct 8 3000" "distinct 12 3000" \
           "distinct 16 3000" "distinct 16 500" "same 16 3000" "same 4 3000"; do
    set -- $row
    n="$1_k$2_c$3"
    CARTHAGE_MAX_LEN=4096 CARTHAGE_ROUTE_DUMP="$R/route_$n.bin" timeout --kill-after=30 420 \
        ./build/carthage-native vprof "$M" "$2" "$IT" "$1" "$3" > "$R/vprof_$n.json" 2> "$R/vprof_$n.err"
    r=$?
    stamp "$n rc $r $(tail -1 "$R/vprof_$n.json")"
    [ "$r" = 0 ] || { rc=1; [ "$n" = distinct_k1_c3000 ] && { stamp "first row failed: stop"; exit 2; }; }
done
stamp "end"
exit "$rc"
