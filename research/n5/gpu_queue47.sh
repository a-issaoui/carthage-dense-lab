#!/bin/bash
# N5 queue 47 (2026-11-07): research/n22-d19-accuracy's merge gate. Tools and data only (carthage_cost predict, the
# vectorised GEMV fit, attention slope borrowing; queue 46's 25 captures in the manifest): no native change, so no
# release gate or EC1 (the stamps match queue 45's, whose release gate r2 --sanitize passed).
#  0. Preflight; the kernels vs r2 (NEW only). 1. The CPU area (the inventory, carthage_cost, plan_vs_capture,
#  launch_table, the register). 2. The plans == the 59 manifest captures on the GPU (tests/test_launch_plan.py).
#  3. The full suite. 4. pred_check.
# A correctness gate reads its own step's rc (ql_rc, E78).
# Invalidated by: a native source or build change (the stamps), the models, tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q47; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX \
  CARTHAGE_GEMV_PF CARTHAGE_GEMV_PF_FORCE CARTHAGE_TRI1_NC1 CARTHAGE_MAX_LEN OMP_PLACES OMP_PROC_BIND
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 47 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 47 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }

preflight --models "qwen2.5-0.5b-rtn-w4g64 qwen2.5-1.5b-m0 qwen2.5-1.5b-m0h8 qwen2.5-1.5b-w4g64-v8-vdown-head8 qwen2.5-3b-m0 qwen3-0.6b-head-w4g256-prod-gptq qwen3-0.6b-gptq-had qwen3-0.6b-w8g128-had"

step "kernels vs r2: NEW symbols only" kernels_r2.log bash -c \
  'o=$(python3 tools/release_gate.py kernels r2); echo "$o"; [ -n "$o" ] && ! echo "$o" | grep -v ": NEW "'
gate "kernels vs r2"
# shellcheck disable=SC2086  # QL_AREA is a list of paths
step "pytest area (CPU): inventory, carthage_cost, plan_vs_capture, launch_table, register" fast_tests.log timeout "$(T \
  "pytest area (CPU)" --default 900)" python3 tools/run_suite.py "$R/area_cpu" --files $QL_AREA tests/test_carthage_cost.py \
  tests/test_plan_vs_capture.py tests/test_launch_table.py tests/test_queue_lib.py tests/test_pred_check.py
gate "CPU area tests"
step "pytest GPU: plans == the 59 manifest captures" gpu_tests.log $L timeout "$(T "pytest GPU area" --default 1800)" \
  python3 tools/run_suite.py "$R/area_gpu" --files tests/test_launch_plan.py
idle || busy; gate "GPU plan tests"
step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 47" pred_check_q47.log python3 tools/pred_check.py research/n5/predictions/q47.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q47.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 47 done (rc $st)"; exit $st
