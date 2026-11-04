#!/bin/bash
# N5 queue 11 (2026-11-03): A13 - the fp16 DT1 kernel (kernels/carthage_decode_tiled.cu) vs the production kernel and
# AS1 at long contexts, before A1 wires it into the fp16 decode path. The 1.5B (H 12 / KVH 2) and 3B (16 / 2) shapes,
# T 4K / 8K / 16K / 32K. Prediction [calc] in research/n5/FIXES.md A13: DT1 best-P 190-230 us at 32k, AS1 600-900 us.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q11; mkdir -p $R; LOG=research/n5/results/gpu_queue.log
exec >> $R/queue.out 2>&1
L="python3 tools/measuring_lock.py run --"; st=0
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | $(sha256sum build/test_dt1_ref | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
stamp "test_dt1_ref (accuracy)"; timeout 1800 $L build/test_dt1_ref > $R/dt1_ref.log 2>&1; r=$?; [ $r -eq 0 ] || st=1; echo "   rc=$r $(tail -1 $R/dt1_ref.log)" >> $LOG
for hk in "12 2" "16 2"; do
    f=$R/bench_${hk// /_}.log
    stamp "test_dt1_ref bench $hk"; DT1_BENCH_T=4096,8192,16384,32000 timeout 1800 $L build/test_dt1_ref bench $hk > $f 2>&1; r=$?; [ $r -eq 0 ] || st=1; echo "   rc=$r" >> $LOG
done
stamp "queue 11 done (rc $st)"; exit $st
