#!/bin/bash
# G288: ncu on layer 0's qgemm2 launches of one 7B ppllong window (W 512, 256 prefilled rows = one 256-row chunk:
# q / k / v / o / gate / up / down at M 256), capped clocks (--clock-control none, as served). $1 = output name.
set -u
cd "$(dirname "$0")/../../../.." || exit 1
R=research/n5/results/g288; F=models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin
M="gpu__time_duration.sum,launch__grid_size,launch__registers_per_thread,smsp__issue_active.avg.pct_of_peak_sustained_active"
M="$M,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"
M="$M,smsp__inst_executed_op_shared_st.sum,smsp__inst_executed_op_shared_ld.sum"
M="$M,smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio,smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio"
env CARTHAGE_LO_CACHE_MB=0 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10 timeout -k 30 900 \
  ncu --kernel-name "regex:^qgemm2_kernel" --launch-count 7 --clock-control none --metrics "$M" -f -o "$R/$1" \
  build/carthage-bpts ppllong $F $R/one.txt 512 256 > "$R/$1.out" 2> "$R/$1.err" || exit 1
ncu --import "$R/$1.ncu-rep" --csv --page raw > "$R/$1.csv"
