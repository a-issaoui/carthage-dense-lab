#!/usr/bin/env bash
# N32 queue r (2026-11-14, budget 12 min: 8 loads of the 30B at ~70 s): G385, the rows function
# (cm_experts_accumulate_rows: a layer call's experts in one OpenMP region, one expert per thread) in the engine.
# Offline (cpuexp fixed, 384 experts, results/n32/qr): 2 / 4 / 8 / 16 rows = 56.5 / 62.9 / 85.4 / 149.4 ms against
# 388.7 ms at 16 rows before, i.e. per expert f(rows) = 0.147 / 0.164 / 0.222 / 0.389 ms.
# Rows: vprof distinct K = 2, 4, 8, 16 on a 3,000-row context with the function, K = 4 and 16 with CARTHAGE_ROWS=0
# (the per-expert loop on the same binaries: the control, and the argmax tokens must be equal); cpuexp replay of
# queue q's K = 16 routing with and without it (no GPU work between layers).
# Predictions [calc] (CPU ms per pass = blocks per layer x 48 x f(expert-rows / blocks), queue q's routing):
#   K = 2: 11.4 blocks -> 85 (queue q: 95.1); K = 4: 17.0 -> 122 (162.4); K = 8: 23.4 -> 174 (278.9);
#   K = 16: 34.0 -> 266 (517.8; the DRAM floor for 34 blocks x 48 layers x 2.5 MB at 17.4 GB/s is 235).
#   The pass adds the routing wait (queue q: 10 / 17 / 34 / 66 ms) and ~5 ms: K = 16 -> ~335 ms (590.5).
#   Replay K = 16: 250-270 ms with the function; without it ~400 (the vector tail alone, x1.3 on 517.8).
#   Tokens: equal with and without (byte_identical tier).
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32r.sh
set -u
cd "$(dirname "$0")/../.." || exit 2
M=/models/carthage-archive/models/cbin/qwen3-coder-30b-a3b-w4g128.cbin
R=${QR_OUT:-research/n5/results/n32/qr}
Q=research/n5/results/n32/qq
IT=${QR_ITERS:-8}
mkdir -p "$R"
stamp() { echo "== $1 $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$R/queue.log"; }
stamp "start git $(git rev-parse --short HEAD)"
[ -f "$M" ] && [ -f "$Q/route_distinct_k16_c3000.bin" ] || { stamp "no model or routing: stop"; exit 2; }
rc=0
for row in "1 16" "0 16" "1 4" "0 4" "1 2" "1 8"; do
    set -- $row
    n="vprof_rows$1_k$2_c3000"
    CARTHAGE_ROWS=$1 CARTHAGE_MAX_LEN=4096 timeout --kill-after=30 420 \
        ./build/carthage-native vprof "$M" "$2" "$IT" distinct 3000 > "$R/$n.json" 2> "$R/$n.err"
    r=$?
    stamp "$n rc $r $(tail -1 "$R/$n.json")"
    [ "$r" = 0 ] || { rc=1; [ "$row" = "1 16" ] && { stamp "first row failed: stop"; exit 2; }; }
done
for k in 16 4; do
    a=$(grep -h argmax "$R/vprof_rows1_k${k}_c3000.err"); b=$(grep -h argmax "$R/vprof_rows0_k${k}_c3000.err")
    if [ -n "$a" ] && [ "$a" = "$b" ]; then stamp "tokens K=$k equal: $a"; else stamp "TOKENS K=$k DIFFER: $a / $b"; rc=1; fi
done
for on in 1 0; do
    n="replay_rows${on}_k16"
    CARTHAGE_ROWS=$on timeout --kill-after=30 420 ./build/carthage-native cpuexp "$M" replay 10 \
        "$Q/route_distinct_k16_c3000.bin" > "$R/$n.json" 2> "$R/$n.err"
    r=$?
    stamp "$n rc $r $(grep -o '"expert_ms_median": [0-9.]*' "$R/$n.json")"
    [ "$r" = 0 ] || rc=1
done
stamp "end"
exit "$rc"
