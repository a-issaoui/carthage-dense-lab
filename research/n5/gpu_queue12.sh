#!/bin/bash
# N5 queue 12 (2026-11-03): A13 rerun with whole-wave part counts. Queue 11 showed fp16 DT1 P8 (16 blocks on 14 SMs)
# far slower than P6 (12 blocks), and KV8 P7 = P6 x 6/7 exactly: the time is set by SMs in use, not DRAM. Prediction
# [calc]: fp16 P7 = P6 x 6/7 = ~217 us (12/2) and ~260 us (16/2) at 32k; P14 depends on blocks per SM (printed).
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q12; mkdir -p $R; LOG=research/n5/results/gpu_queue.log
exec >> $R/queue.out 2>&1
L="python3 tools/measuring_lock.py run --"; st=0
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | $(sha256sum build/test_dt1_ref | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
for hk in "12 2" "16 2"; do
    f=$R/bench_${hk// /_}.log
    stamp "test_dt1_ref bench $hk"; DT1_BENCH_T=4096,8192,16384,32000 timeout 1800 $L build/test_dt1_ref bench $hk > $f 2>&1; r=$?; [ $r -eq 0 ] || st=1; echo "   rc=$r" >> $LOG
done
stamp "queue 12 done (rc $st)"; exit $st
