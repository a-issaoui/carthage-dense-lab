#!/bin/bash
# N5 queue 50 (2026-11-08): research/n25-phase-d-layerplan, Phase D's first queue. H29 (tests/test_family_lint.py, CPU)
# and G169: are the engine's fused GEMV classes (tri: q / k / v in one launch; pair: gate / up in one) slower than plain
# GEMVs over the same shapes? The toy's stages mode (research/n5/g139_body.cu) times each stage alone in the engine's
# tensor format (W4 with offsets, V at W8 on the 0.6B / 1.5B / 3B, q / k / v biases on Qwen2.5) as a CUDA graph of its
# layers' launches; tools/g139_summary.py stages compares it with queue 46's captured class medians (context 128). o and
# down run the engine's own kernels: their ratios calibrate the comparison.
# Fail fast: preflight, the CPU area, the toy build, its graph kernels == the engine's SASS (W4 and W8), then the timed
# runs (3 per model, alternating processes; the host stays quiet), the read-out, the full suite (merge), pred_check.
# No release gate / EC1: no native or engine change (the stamps match queue 49's).
# Invalidated by: kernels/carthage_gemv_body.cuh, research/n5/g139_body.cu, a native build change, queue 46's captures.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q50; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX \
  CARTHAGE_GEMV_PF CARTHAGE_GEMV_PF_FORCE CARTHAGE_TRI1_NC1 CARTHAGE_MAX_LEN OMP_PLACES OMP_PROC_BIND
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 50 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 50 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }

preflight --models "qwen2.5-0.5b-rtn-w4g64 qwen2.5-1.5b-m0 qwen2.5-3b-m0 qwen3-0.6b-head-w4g256-prod-gptq"

# shellcheck disable=SC2086  # QL_AREA is a list of paths
step "pytest area (CPU)" fast_tests.log timeout "$(T "pytest area (CPU)" --default 900)" python3 tools/run_suite.py \
  "$R/area_cpu" --files $QL_AREA tests/test_family_lint.py tests/test_g139_summary.py
gate "CPU area tests"
step "build the G139 / G169 toy" g139_build.log nvcc -O3 -lineinfo -std=c++17 -Xcompiler \
  -Wall,-Wextra,-Wshadow=local,-Werror --Werror all-warnings -gencode arch=compute_75,code=sm_75 -o build/g139_body \
  research/n5/g139_body.cu
gate "toy build"
step "the toy's W4 / W8 GEMVs == the engine's SASS" g139_sass.log python3 tools/g139_summary.py sass build/g139_body \
  build/libcarthage_dense.so
gate "toy SASS"

# timed: the host settled first, nothing else runs. Stages per model from tools/g139_summary.py SPECS (one source; the
# read-out checks each logged spec against it): q, k, v, o, gate, up, gate + up concatenated, down
settle || st=1
rm -f "$R"/g169_*.log
python3 tools/g139_summary.py specs > "$R/g169_specs.txt" || { stamp "queue 50 stopped: no stage specs (rc 1)"; exit 1; }
for r in 1 2 3; do
  while read -r name specs layers; do
    step "G169 stages $name run $r" "g169_${name}_$r.log" $L timeout "$(T "g169 stages" --default 900)" \
      build/g139_body stages "$specs" "$layers"
    idle || busy
  done < "$R/g169_specs.txt"
done
rm -f "$R/g169_summary.json"  # never a stale summary
step "G169 summary: the fused classes vs plain GEMVs" g169_summary.log python3 tools/g139_summary.py stages \
  "$R/g169_summary.json" profiles/q46 "$R"/g169_*.log
sed 's/^/   /' "$R/g169_summary.log" | grep -E "calibration" >> "$LOG"

step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 50" pred_check_q50.log python3 tools/pred_check.py research/n5/predictions/q50.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q50.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 50 done (rc $st)"; exit $st
