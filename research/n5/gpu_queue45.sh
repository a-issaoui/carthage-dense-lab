#!/bin/bash
# N5 queue 45 (2026-11-07): research/n21-xdet-layer-hashes's gate. E52's X-DET layer trace (native host code, C ABI 13,
# a NEW debug kernel xdet_hash_kernel) and E82's test_dt1_ref stamp (the Makefile changed: every binary rebuilt).
#  0. Preflight (its first content check of test_dt1_ref: E82); the kernels vs r2 (NEW only). 1. The CPU area.
#  2. The GPU area: the trace (tests/test_xdet.py), the wrapper and the draft tests (ABI 13), plans == the 34 captures.
#  3. The merge gates: the release gate r2 --sanitize (byte-identical: the production path launches nothing new), EC1
#  (the library was rebuilt), the full suite (tests/test_ec1v1_reuse.py now traces every checked request). 4. pred_check.
# A correctness gate reads its own step's rc (ql_rc, E78).
# Invalidated by: a native source or build change (the stamps), the models, tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q45; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX \
  CARTHAGE_GEMV_PF CARTHAGE_GEMV_PF_FORCE CARTHAGE_TRI1_NC1 CARTHAGE_MAX_LEN OMP_PLACES OMP_PROC_BIND
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 45 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 45 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }

preflight --models "qwen2.5-0.5b-rtn-w4g64 qwen2.5-1.5b-m0 qwen2.5-1.5b-m0h8 qwen2.5-1.5b-w4g64-v8-vdown-head8 qwen2.5-3b-m0 qwen3-0.6b-head-w4g256-prod-gptq qwen3-0.6b-gptq-had qwen3-0.6b-w8g128-had"

step "kernels vs r2: NEW symbols only" kernels_r2.log bash -c \
  'o=$(python3 tools/release_gate.py kernels r2); echo "$o"; [ -n "$o" ] && ! echo "$o" | grep -v ": NEW "'
gate "kernels vs r2"
# shellcheck disable=SC2086  # QL_AREA is a list of paths
step "pytest area (CPU)" fast_tests.log timeout "$(T "pytest area (CPU)" --default 900)" python3 tools/run_suite.py \
  "$R/area_cpu" --files $QL_AREA tests/test_queue_lib.py tests/test_carthage_cost.py tests/test_plan_vs_capture.py
gate "CPU area tests"
step "pytest GPU: the X-DET trace, wrapper, draft (ABI 13), plans == captures" gpu_tests.log $L timeout "$(T \
  "pytest GPU area" --default 2400)" python3 tools/run_suite.py "$R/area_gpu" --files tests/test_xdet.py \
  tests/test_native_dense_wrapper.py tests/test_dense_draft.py tests/test_launch_plan.py tests/test_dispatch_kernels.py
idle || busy; gate "GPU area tests"

step "release gate r2 --sanitize (byte-identical, shipped rows, the C ABI case)" release_gate.log $L timeout \
  "$(T " --sanitize" --default 6118)" python3 tools/release_gate.py check r2 --sanitize
idle || busy; gate "release gate"
step "EC1 v1 validator (the library was rebuilt)" ec1v1.log $L timeout "$(T "EC1 v1")" python3 tools/ec1v1_validate.py
idle || busy; gate "EC1"
step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 45" pred_check_q45.log python3 tools/pred_check.py research/n5/predictions/q45.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q45.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 45 done (rc $st)"; exit $st
