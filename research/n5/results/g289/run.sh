#!/bin/bash
# G289: before (build/probes/carthage-bpts.before-g289) vs after. 1. byte check on 8 task + 8 ppl512 windows;
# 2. ncu on the rebuild launches of one 256-row chunk (layer 0: q k v o gate up down), capped clocks; 3. the 4,096
# prefill, 5 interleaved rounds. Served config (LO cache 0: the LUT path).
set -u
cd "$(dirname "$0")/../../../.." || exit 1
R=research/n5/results/g289; F=models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin
E="CARTHAGE_LO_CACHE_MB=0 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10"
bin() { [ "$1" = before ] && echo build/probes/carthage-bpts.before-g289 || echo build/carthage-bpts; }
for arm in before after; do for s in task8 ppl8; do
  env $E $(bin $arm) ppllong $F $R/$s.txt 512 256 > $R/${arm}_$s.jsonl 2> $R/${arm}_$s.err || exit 1
done; done
for s in task8 ppl8; do cmp $R/before_$s.jsonl $R/after_$s.jsonl && echo "$s: identical" || exit 1; done
M="gpu__time_duration.sum,launch__grid_size,launch__registers_per_thread,sm__inst_executed.sum,sm__inst_executed_pipe_alu.sum"
M="$M,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,dram__bytes_write.sum,smsp__issue_active.avg.pct_of_peak_sustained_active"
for arm in before after; do
  env $E timeout -k 30 900 ncu --kernel-name "regex:^rebuild_w4" --launch-count 7 --clock-control none --metrics "$M" \
    -f -o "$R/ncu_$arm" $(bin $arm) ppllong $F $R/one.txt 512 256 > /dev/null 2> "$R/ncu_$arm.err" || exit 1
  ncu --import "$R/ncu_$arm.ncu-rep" --csv --page raw > "$R/ncu_$arm.csv"
done
for i in 1 2 3 4 5; do
  o="before after"; [ $((i % 2)) = 0 ] && o="after before"
  for arm in $o; do
    env $E $(bin $arm) ppllong $F $R/w4096.txt 4096 16 > $R/ab_${arm}_$i.jsonl 2> $R/ab_${arm}_$i.err || exit 1
    echo "$i $arm $(grep -o 'prefill [0-9.]* s' $R/ab_${arm}_$i.err) load $(cut -d' ' -f1 /proc/loadavg)"
  done
  cmp -s $R/ab_before_$i.jsonl $R/ab_after_$i.jsonl && echo "$i: identical" || { echo "$i: DIFFERENT"; exit 1; }
done
