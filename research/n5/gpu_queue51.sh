#!/bin/bash
# N5 queue 51 (2026-11-08): research/n26-d19-decode's merge gate. D19's block-level GEMV form d19blk (tools/carthage_cost:
# the default; worst token held out by shape 3.71% -> 2.20%), E88's normalised G169 ratios, E89 (1)'s clock read-out,
# A20's forced candidates in the toy (research/n5/g139_body.cu): CPU tools and a research tool, no engine change.
# One GPU question folds in (E89 (2)): why decode runs below the 1,785 MHz boost for whole captures - one decode per
# model with nvidia-smi sampling the clock event reasons every 50 ms (tools/clock_reasons.py).
# Fail fast: preflight, the CPU area, the clock-reason decodes (accuracy-free, short), the full suite (merge), pred_check.
# No release gate / EC1: no native or engine change (the engine binaries are queue 50's).
# Invalidated by: a native build change, tools/carthage_cost, tools/clock_reasons.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q51; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX \
  CARTHAGE_GEMV_PF CARTHAGE_GEMV_PF_FORCE CARTHAGE_TRI1_NC1 CARTHAGE_MAX_LEN OMP_PLACES OMP_PROC_BIND
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 51 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 51 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }
MODELS="qwen2.5-0.5b-rtn-w4g64 qwen3-0.6b-head-w4g256-prod-gptq qwen2.5-1.5b-m0 qwen2.5-3b-m0"
Q="timestamp,clocks.sm,power.draw,clocks_event_reasons.gpu_idle,clocks_event_reasons.applications_clocks_setting"
Q="$Q,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_slowdown,clocks_event_reasons.sw_thermal_slowdown"
Q="$Q,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown,clocks_event_reasons.sync_boost"

preflight --models "$MODELS"

# shellcheck disable=SC2086  # QL_AREA is a list of paths
step "pytest area (CPU)" fast_tests.log timeout "$(T "pytest area (CPU)" --default 900)" python3 tools/run_suite.py \
  "$R/area_cpu" --files $QL_AREA tests/test_carthage_cost.py tests/test_g139_summary.py tests/test_clock_reasons.py
gate "CPU area tests"

for m in $MODELS; do
  idle || busy
  step "E89 clock reasons: $m" "clocks_$m.log" $L timeout 600 research/n5/clocked.sh "$Q" "$R/clocks_$m.csv" "$M/$m.cbin"
done
ARGS=(); for m in $MODELS; do ARGS+=("$m=$R/clocks_$m.csv"); done  # one argument each (Codex q51 r1 #4)
step "E89 summary: the clock event reasons below boost" clock_reasons.log python3 tools/clock_reasons.py \
  "$R/clock_reasons.json" "${ARGS[@]}"
grep "^all" "$R/clock_reasons.log" | sed 's/^/   /' >> "$LOG"

idle || busy
step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 51" pred_check_q51.log python3 tools/pred_check.py research/n5/predictions/q51.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q51.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 51 done (rc $st)"; exit $st
