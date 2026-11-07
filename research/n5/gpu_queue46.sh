#!/bin/bash
# N5 queue 46 (2026-11-07): research/n22-d19-accuracy's data, D20's attention sweep. No engine change (tools only:
# carthage_cost predict, data.planned): no release gate or EC1 (the stamps match queue 45's, whose release gate
# r2 --sanitize passed). Folded in:
#  D20  nsys decode captures at the shipped defaults (G164 PF depth 1) of the four dense shapes, three positions per
#       context class (research/n5/cost/q46_specs.json: 128 / 512 / 896 short, 1,024 / 2,048 / 4,096 long; O19_MIN_POS
#       = 1024, native/engine.h), plus the 0.6B W8 at 128; each predicted BEFORE it ran (carthage_cost predict:
#       research/n5/predictions/q46.json), each plan checked against its capture (plan_vs_capture).
# Fail fast: preflight, the CPU area, captures (timed: the host stays quiet), pred_check. No suite: this branch's merge
# queue runs it on the exact tree once the captures are in the manifest.
# Invalidated by: a native source or build change (the stamps), the models, tools/profile_decode.py, launch_table.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q46; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX \
  CARTHAGE_GEMV_PF CARTHAGE_GEMV_PF_FORCE CARTHAGE_TRI1_NC1 CARTHAGE_MAX_LEN OMP_PLACES OMP_PROC_BIND
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 46 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 46 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }

preflight --models "qwen2.5-0.5b-rtn-w4g64 qwen3-0.6b-head-w4g256-prod-gptq qwen2.5-1.5b-m0 qwen2.5-3b-m0 qwen3-0.6b-w8g128-had"

# shellcheck disable=SC2086  # QL_AREA is a list of paths
step "pytest area (CPU): inventory, carthage_cost, plan_vs_capture, launch_table, register" fast_tests.log timeout "$(T \
  "pytest area (CPU)" --default 900)" python3 tools/run_suite.py "$R/area_cpu" --files $QL_AREA tests/test_carthage_cost.py \
  tests/test_plan_vs_capture.py tests/test_launch_table.py tests/test_queue_lib.py tests/test_pred_check.py
gate "CPU area tests"

# D20: decode captures (timed: nothing else runs)
cap() {  # cap NAME MODEL CONTEXT
  local n=$1 f=$2 c=$3
  step "profile $n decode $c" prof_${n}_$c.log $L timeout "$(T "profile decode" --default 1800)" python3 tools/profile_decode.py \
    "$M/$f.cbin" --tool nsys --mode decodeprof --context "$c" --iterations 128 --name q46/${n}_def_$c
  idle || busy
  step "launch table $n $c" table_${n}_$c.log python3 tools/launch_table.py profiles/q46/${n}_def_$c "$M/$f.cbin"
  step "plan vs capture $n $c" pvc_${n}_$c.log python3 tools/plan_vs_capture.py profiles/q46/${n}_def_$c.plan.json \
    profiles/q46/${n}_def_$c.launches.json
}
for c in 128 512 896 1024 2048 4096; do
  cap 0.5b qwen2.5-0.5b-rtn-w4g64 $c
  cap 0.6b qwen3-0.6b-head-w4g256-prod-gptq $c
  cap 1.5b qwen2.5-1.5b-m0 $c
  cap 3b qwen2.5-3b-m0 $c
done
cap 0.6b-w8g128 qwen3-0.6b-w8g128-had 128
unset VRAM_KILL_MB

step "predicted vs measured: queue 46" pred_check_q46.log python3 tools/pred_check.py research/n5/predictions/q46.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q46.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 46 done (rc $st)"; exit $st
