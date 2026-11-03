#!/bin/bash
# X5 serialized queue 14 (2026-11-01): L-CR CPU residual probe (CPU only, run under the measuring lock so nothing
# competes): production kernel vs the row-chunked variants (MC 2 / 3 / 4, bit-identity checked) at M 1..16, then a
# thread sweep (6 / 10 / 12 threads) of the production kernel at M 4 / 8 / 16. Starts after queue 13 is done.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
until grep -q "queue 13 done" $LOG; do sleep 30; done
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | build/lcr_bench=$(sha256sum build/lcr_bench | cut -c1-12)" >> $LOG
  echo "   cpu: $(grep MHz /proc/cpuinfo | awk '{s+=$4} END {printf "%.0f MHz avg", s/NR}') | load $(cut -d' ' -f1-3 /proc/loadavg)" >> $LOG; }
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
echo "L-CR probe" > $MARK
stamp "L-CR kernels (10 threads)"; OMP_NUM_THREADS=10 OMP_WAIT_POLICY=ACTIVE lock build/lcr_bench "1 4 5 8 12 16" 5 > $R/lcr_kernels.log 2>&1; echo "   rc=$?" >> $LOG; grep "^M" $R/lcr_kernels.log | sed 's/^/   /' >> $LOG
for th in 6 12 10; do
  stamp "L-CR threads $th"; OMP_NUM_THREADS=$th OMP_WAIT_POLICY=ACTIVE lock build/lcr_bench "4 8 16" 3 > $R/lcr_threads_$th.log 2>&1; echo "   rc=$?" >> $LOG; grep "prod" $R/lcr_threads_$th.log | sed 's/^/   /' >> $LOG
done
rm -f $MARK; stamp "queue 14 done"
