#!/bin/bash
# N5 G326 / G328: the CPU residual's DRAM-bound pass vs its cache-resident ceiling, under perf stat (tools/perf_stat.py).
# Engine's served thread setting (OMP_NUM_THREADS=10, ACTIVE), plus 1 thread for the per-core ceiling. ~3 min [estimate].
set -u
cd "$(dirname "$0")/../../../.." || exit 1
R=research/n5/results/g326; B=build/residual_bench
./$B check > $R/check.json || { echo "check failed"; exit 1; }
for row in "10 pass 4 7" "10 pass 1 7" "10 pass 8 7" "10 cache 4 15" "10 cache 1 15" "10 cache 8 15" "1 cache 4 9" "1 pass 4 3"; do
  set -- $row
  echo "$(date '+%T') threads $1 $2 M $3, load $(cut -d' ' -f1-3 /proc/loadavg)" >> $R/log
  OMP_NUM_THREADS=$1 OMP_WAIT_POLICY=ACTIVE timeout 600 python3 tools/perf_stat.py --out "$R/t$1_$2_m$3.json" -- ./$B "$2" "$3" "$4" ||
    { echo "row $row failed" >> $R/log; exit 1; }
done
echo "$(date '+%T') done, load $(cut -d' ' -f1-3 /proc/loadavg)" >> $R/log
