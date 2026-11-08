#!/bin/bash
# N5 queue 49 (2026-11-08): research/n24-phase-c-g139, Phase C's first gate. G139's persistent decode chain on the
# ENGINE's GEMV body (research/n5/g139_body.cu: qgemv2_body from kernels/carthage_gemv_body.cuh, the engine's M = 1
# selection), with the gate queue 43 restated: (1) the best persistent arm beats the CUDA-graph chain by more than its
# barrier cost; (2) the split barrier (barrier_arrive / prefetch the next stage's weights into L2 / barrier_wait)
# overlaps it. All four dense shapes (Qwen2.5 0.5B / 1.5B / 3B, Qwen3 0.6B; their configs' q / k / v, o, gate + up, down
# as one W4 group-64 GEMV each), 3 runs in alternating processes (queue 43b's spread: ~6% graph, ~10% barrier).
# Fail fast: preflight, the CPU area, the toy's build, its graph-arm SASS == the engine's symbols (else it would not
# measure the engine's code), then the timed runs (the host stays quiet), the summary, the full suite (merge), pred_check.
# No release gate / EC1: no native or engine change (the stamps match queue 48b's).
# Invalidated by: kernels/carthage_gemv_body.cuh, research/n5/g139_body.cu, a native build change.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q49; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX \
  CARTHAGE_GEMV_PF CARTHAGE_GEMV_PF_FORCE CARTHAGE_TRI1_NC1 CARTHAGE_MAX_LEN OMP_PLACES OMP_PROC_BIND
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 49 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 49 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }

preflight --models "qwen2.5-0.5b-rtn-w4g64 qwen2.5-1.5b-m0 qwen2.5-3b-m0 qwen3-0.6b-head-w4g256-prod-gptq"

# shellcheck disable=SC2086  # QL_AREA is a list of paths
step "pytest area (CPU)" fast_tests.log timeout "$(T "pytest area (CPU)" --default 900)" python3 tools/run_suite.py \
  "$R/area_cpu" --files $QL_AREA tests/test_g139_summary.py tests/test_kernel_ab.py
gate "CPU area tests"
# the engine's flags (Makefile NATIVE_NVCC), so the graph arm compiles to the engine's SASS
step "build the G139 body toy" g139_build.log nvcc -O3 -lineinfo -std=c++17 -Xcompiler -Wall,-Wextra,-Wshadow=local,-Werror \
  --Werror all-warnings -gencode arch=compute_75,code=sm_75 -Xptxas -v -o build/g139_body research/n5/g139_body.cu
gate "toy build"
step "the toy's graph-arm GEMVs == the engine's SASS" g139_sass.log python3 tools/g139_summary.py sass build/g139_body \
  build/libcarthage_dense.so
gate "toy SASS"

# timed: the host settled first, nothing else runs
settle || st=1
rm -f "$R"/g139_body_*.log
for r in 1 2 3; do
  for m in "m05 1152x896,896x896,9728x896,896x4864 24" "m06 4096x1024,1024x2048,6144x1024,1024x3072 28" \
           "m15 2048x1536,1536x1536,17920x1536,1536x8960 28" "m3 2560x2048,2048x2048,22016x2048,2048x11008 36"; do
    # shellcheck disable=SC2086  # m = NAME SHAPES LAYERS
    set -- $m
    step "G139 body toy $1 run $r" "g139_body_$1_$r.log" $L timeout "$(T "g139 body" --default 900)" \
      build/g139_body chain "$2" "$3"
    idle || busy
  done
done
rm -f "$R/g139_body_summary.json"  # never a stale summary (Codex q43b #1)
step "G139 summary: the gate per model" g139_summary.log python3 tools/g139_summary.py chain "$R/g139_body_summary.json" \
  "$R"/g139_body_*.log
sed 's/^/   /' "$R/g139_summary.log" | grep -E "graph" >> "$LOG"

step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 49" pred_check_q49.log python3 tools/pred_check.py research/n5/predictions/q49.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q49.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 49 done (rc $st)"; exit $st
