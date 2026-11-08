#!/bin/bash
# N5 queue 48 (2026-11-08): research/n23-phase-b-spine's gate. Phase B's first native change: H8's GEMV / GEMM spine
# (qgemv2_body / qgemm2_body in kernels/carthage_gemv_body.cuh with a weight codec; the W5 / W6 kernels are the bodies
# with the HighBit codec instead of copies), H27's rename map, E84 / E85 / E86 (the W6 artifact's rows in the release
# gate, the HB reference in the suite). Every binary is rebuilt (the Makefile and kernels changed).
#  0. Preflight (test_gemv_ref / test_hb_ref by content stamp: E85); the kernels vs r2: NEW, plus exactly the 6
#  rescheduled HB symbols per binary as CHANGED (every W4 / W8 symbol SASS-identical, cuobjdump). 1. The CPU area.
#  2. The GPU area: the HB and GEMV references, qgemm_eq, plans == the 59 captures, the dispatch kernels.
#  3. H8's speed check: the W6 artifact decoded with r2's binary and the candidate, interleaved (nsys; the HB GEMV in
#  decode, the HB GEMM in the context's prefill), tools/kernel_ab.py. Timed: the host stays quiet.
#  4. The merge gates: the release gate r2 --sanitize (byte-identical, now with the W6 rows: E86), EC1 (the library
#  was rebuilt), the full suite. 5. pred_check.
# A correctness gate reads its own step's rc (ql_rc, E78).
# Invalidated by: a native source or build change (the stamps), the models, tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q48; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX \
  CARTHAGE_GEMV_PF CARTHAGE_GEMV_PF_FORCE CARTHAGE_TRI1_NC1 CARTHAGE_MAX_LEN OMP_PLACES OMP_PROC_BIND
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 48 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 48 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }

preflight --models "qwen2.5-0.5b-rtn-w4g64 qwen2.5-1.5b-m0 qwen2.5-1.5b-m0h8 qwen2.5-1.5b-w4g64-v8-vdown-head8 qwen2.5-3b-m0 qwen3-0.6b-head-w4g256-prod-gptq qwen3-0.6b-gptq-had qwen3-0.6b-w8g128-had qwen3-0.6b-head-w4g256-v4wide13-gu128safe13 qwen3-0.6b-head-w4g256-v4wide13-gu128safe13-down6"

# its rc is 1 whenever a NEW line exists (q43b), so the lines decide: only NEW, and the CHANGED ones exactly the 6
# rescheduled HB symbols per binary (research/n5/q48_expected_changed.txt, cuobjdump on this build; Codex q48 #2)
step "kernels vs r2: NEW + exactly the 6 rescheduled HB symbols per binary" kernels_r2.log bash -c \
  'o=$(python3 tools/release_gate.py kernels r2); echo "$o"; [ -n "$o" ] && ! echo "$o" | grep -v ": NEW " |
   grep -v ": CHANGED " && diff <(echo "$o" | grep ": CHANGED " | sort) research/n5/q48_expected_changed.txt'
gate "kernels vs r2"
# shellcheck disable=SC2086  # QL_AREA is a list of paths
step "pytest area (CPU)" fast_tests.log timeout "$(T "pytest area (CPU)" --default 900)" python3 tools/run_suite.py \
  "$R/area_cpu" --files $QL_AREA tests/test_queue_lib.py tests/test_release_gate.py tests/test_dispatch_table.py \
  tests/test_kernel_ab.py tests/test_carthage_cost.py
gate "CPU area tests"
step "pytest GPU: HB + GEMV references, qgemm_eq, plans == captures, dispatch kernels" gpu_tests.log $L timeout "$(T \
  "pytest GPU area" --default 2400)" python3 tools/run_suite.py "$R/area_gpu" --files tests/test_hb_exact.py \
  tests/test_gemv_nc_exact.py tests/test_qgemm_eq.py tests/test_launch_plan.py tests/test_dispatch_kernels.py
idle || busy; gate "GPU area tests"

# H8's speed check (timed: nothing else runs): the W6 artifact under its quality env, r2's binary vs the candidate
W6=qwen3-0.6b-head-w4g256-v4wide13-gu128safe13-down6
QENV="CARTHAGE_PAIR_SILUFUSE=1 CARTHAGE_O_RESFUSE=1 CARTHAGE_HEAD_ARGMAX=1 CARTHAGE_TRW1=1"
for i in 1 2; do
  for b in r2 new; do
    exe=$PWD/build/carthage-native; [ $b = r2 ] && exe=$PWD/releases/r2/carthage-native
    # shellcheck disable=SC2086  # QENV is a list of assignments
    step "profile W6 $b $i" prof_w6_${b}_$i.log env $QENV $L timeout "$(T "profile decode" --default 1800)" \
      python3 tools/profile_decode.py "$M/$W6.cbin" --tool nsys --mode decodeprof --context 128 --iterations 128 \
      --exe "$exe" --name q48/w6_${b}_$i
    idle || busy
  done
done
step "kernel A/B: the HB GEMV / GEMM, candidate / r2" kernel_ab_w6.log python3 tools/kernel_ab.py --kernel "_hb_kernel" \
  --base profiles/q48/w6_r2_1 profiles/q48/w6_r2_2 --cand profiles/q48/w6_new_1 profiles/q48/w6_new_2 \
  --out "$R/kernel_ab_w6.json"
grep "total over" "$R/kernel_ab_w6.log" | sed 's/^/   /' >> "$LOG"

step "release gate r2 --sanitize (byte-identical, shipped rows, the W6 rows, the C ABI case)" release_gate.log $L timeout \
  "$(T " --sanitize" --default 6118)" python3 tools/release_gate.py check r2 --sanitize
idle || busy; gate "release gate"
step "EC1 v1 validator (the library was rebuilt)" ec1v1.log $L timeout "$(T "EC1 v1")" python3 tools/ec1v1_validate.py
idle || busy; gate "EC1"
step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 48" pred_check_q48.log python3 tools/pred_check.py research/n5/predictions/q48.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q48.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 48 done (rc $st)"; exit $st
