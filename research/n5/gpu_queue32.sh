#!/bin/bash
# N5 queue 32 (2026-11-06): research/n13-lookup-policy. A19's source-level pass, short by design (no suite: the branch's
# one suite runs at its end). No engine source changed (the stamps; the kernels = r2's).
#  0. Preflight (queue_lib).
#  1. ncu of the pair GEMV (gate / up, the largest verify-pass kernel; at M >= 2 also q / k) at M = 1, 2, 8 rows (1.5B,
#     context 128): SourceCounters (instructions per SASS line), SchedulerStats, WarpStateStats, and the issue-slot
#     use / eligible warps per cycle; the SASS source page exported as CSV for the offline line-by-line comparison.
#  2. tools/pred_check.py on q32.json (issue-bound vs latency-bound at M = 8).
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q32; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 32 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }

preflight --models "qwen2.5-1.5b-m0" --kernels r2

MET="gpu__time_duration.sum,smsp__inst_executed.sum,smsp__issue_active.avg.pct_of_peak_sustained_active,smsp__warps_eligible.avg.per_cycle_active,smsp__warps_active.avg.per_cycle_active"
for r in 1 2 8; do
  step "ncu A19 source 1.5b pair GEMV M=$r" ncu_src_m$r.log $L timeout "$(T "ncu A19 source" --default 1200)" \
    python3 tools/profile_decode.py "$M/qwen2.5-1.5b-m0.cbin" --tool ncu --mode vprof --rows $r --context 128 --iterations 1 \
    --kernel "regex:qgemv2_pair_kernel" --launch-count 60 --section SourceCounters --section SchedulerStats \
    --section WarpStateStats --metrics "$MET" --name q32/ncu_src_m$r
  idle || busy
  step "A19 source summary M=$r" src_sum_m$r.log python3 tools/ncu_metrics.py "profiles/q32/ncu_src_m$r.details.csv" --all \
    --total --metrics "$MET" --out "$R/src_m$r.json"
  step "A19 SASS page M=$r" sass_m$r.log ncu --import "profiles/q32/ncu_src_m$r.ncu-rep" --page source --print-source sass --csv
done

step "predicted vs measured: queue 32" pred_check_q32.log python3 tools/pred_check.py research/n5/predictions/q32.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q32.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 32 done (rc $st)"; exit $st
