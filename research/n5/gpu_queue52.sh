#!/bin/bash
# N5 queue 52 (2026-11-08): research/n27-a20-gemv-select's gate. A20: a one-row GEMV takes NC 1 also where the PF
# kernel is taken on the NC 1 grid, and PF is taken unless it runs the grid in more waves than the plain kernel
# (kernels/carthage_qlinear.cu launch_qlinear / gemv_pf_depth). On this GPU only the 3B's o / down move (72 launches per
# token: qgemv2_kernel<4,1,2> grid 32 -> qgemv2_pf_kernel<4,1> grid 64); byte_identical (tests/test_gemv_nc_exact.py).
#  0. Preflight. 1. The CPU area. 2. The GPU area (fail fast): the GEMV reference x every setting, plans == the
#  captures (the 3B's q46 captures pinned to the pre-A20 path), the dispatch kernels.
#  3. A20's speed check (timed: the host stays quiet): the 3B's one-row decode, pre-A20 (CARTHAGE_GEMV_NC1_PF=0) vs
#  A20, interleaved (research/n5/g164_ab.py; the engine's selection lines recorded per arm).
#  4. The merge gates: the release gate r2 --sanitize (byte-identical, the 3B's rows on the new path), EC1 (the library
#  was rebuilt), the full suite. 5. pred_check.
# A correctness gate reads its own step's rc (ql_rc, E78).
# Invalidated by: a native source or build change (the stamps), the models, tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q52; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX \
  CARTHAGE_GEMV_PF CARTHAGE_GEMV_PF_FORCE CARTHAGE_GEMV_NC1 CARTHAGE_GEMV_NC1_PF CARTHAGE_TRI1_NC1 CARTHAGE_MAX_LEN \
  OMP_PLACES OMP_PROC_BIND
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 52 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 52 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }

preflight --models "qwen2.5-0.5b-rtn-w4g64 qwen3-0.6b-head-w4g256-prod-gptq qwen2.5-1.5b-m0 qwen2.5-3b-m0"

# shellcheck disable=SC2086  # QL_AREA is a list of paths
step "pytest area (CPU)" fast_tests.log timeout "$(T "pytest area (CPU)" --default 900)" python3 tools/run_suite.py \
  "$R/area_cpu" --files $QL_AREA tests/test_carthage_cost.py
gate "CPU area tests"
step "pytest GPU: GEMV reference, plans == captures, dispatch kernels" gpu_tests.log $L timeout "$(T \
  "pytest GPU area" --default 2400)" python3 tools/run_suite.py "$R/area_gpu" --files tests/test_gemv_nc_exact.py \
  tests/test_launch_plan.py tests/test_dispatch_kernels.py
idle || busy; gate "GPU area tests"

step "A20 A/B: the 3B one-row decode, pre-A20 vs A20" ab_3b.log $L timeout "$(T "g164 A/B 3B" --default 2400)" \
  python3 research/n5/g164_ab.py "$M/qwen2.5-3b-m0.cbin" "$R/ab_3b.json" --reps 5 --arm pre:CARTHAGE_GEMV_NC1_PF=0 \
  --arm a20:
idle || busy

step "release gate r2 --sanitize (byte-identical, shipped rows, the C ABI case)" release_gate.log $L timeout \
  "$(T " --sanitize" --default 6118)" python3 tools/release_gate.py check r2 --sanitize
idle || busy; gate "release gate"
step "EC1 v1 validator (the library was rebuilt)" ec1v1.log $L timeout "$(T "EC1 v1")" python3 tools/ec1v1_validate.py
idle || busy; gate "EC1"
step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 52" pred_check_q52.log python3 tools/pred_check.py research/n5/predictions/q52.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q52.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 52 done (rc $st)"; exit $st
