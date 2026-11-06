#!/bin/bash
# N5 queue 39 (2026-11-06): research/n17-per-launch-model, D19's data and G164's ncu. No engine change (tools only:
# tools/launch_table.py / launch_model.py, gpu_probe.Sampler in tools/profile_decode.py): gate_plan plans the area
# tests and the suite, no release gate. Folded in:
#  D19  nsys decode captures, --iterations 128 (E61: a steady tail >= 64 tokens) with the clock record (E61):
#       Qwen3-0.6B W4 g64 rotated / W8 g128 / W4 g256 head (a second family, and bits / group without a shape change);
#       Qwen2.5-1.5B head-W8 and mixed W4 / W8 unrotated variants; the 0.5B / 1.5B / 3B again at 128 (the
#       run-to-run floor against queue 38) and at 1,024 / 4,096 (attention's context slope).
#  G164 ncu on the 0.5B's GEMVs (warps active, long-scoreboard and barrier stalls, DRAM throughput, issue): which
#       lever down / o / gate-up take; the 1.5B's GEMVs as the control (its o / down on 48 blocks).
#  merge the full suite on the exact tree.
# Fail fast: preflight, the area tests (CPU), captures (timed: the host stays quiet), ncu, the suite.
# Invalidated by: a native source or build change (the stamps), the models, tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q39; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 39 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ $st -eq 0 ] || { stamp "queue 39 stopped after a failed step: $1 (rc 1)"; exit 1; }; }

preflight --models "qwen2.5-0.5b-rtn-w4g64 qwen2.5-1.5b-m0 qwen2.5-3b-m0 qwen3-0.6b-gptq-had qwen3-0.6b-w8g128-had qwen3-0.6b-head-w4g256-prod-gptq qwen2.5-1.5b-m0h8 qwen2.5-1.5b-w4g64-v8-vdown-head8" --kernels r2

step "pytest area: D19 / E61" fast_tests.log $L timeout "$(T "pytest area: D19" --default 900)" python3 tools/run_suite.py \
  "$R/area" --files tests/test_launch_table.py tests/test_launch_model.py tests/test_gpu_probe_sampler.py \
  tests/test_gpu_probe.py tests/test_profile_decode.py tests/test_token_split.py tests/test_cost_model.py tests/test_fixes_register.py
gate "area tests"

# D19: decode captures (timed: nothing else runs)
cap() {  # cap NAME MODEL CONTEXT [ENV...]
  local n=$1 f=$2 c=$3; shift 3
  step "profile $n decode $c" prof_${n}_$c.log env "$@" $L timeout "$(T "profile decode" --default 1800)" python3 tools/profile_decode.py \
    "$M/$f.cbin" --tool nsys --mode decodeprof --context "$c" --iterations 128 --name q39/${n}_def_$c
  idle || busy
  step "split $n decode $c" split_${n}_$c.log python3 tools/token_split.py profiles/q39/${n}_def_$c
  head -1 "$R/split_${n}_$c.log" | sed 's/^/   /' >> "$LOG"
  # D19's table (CPU; a launch order it does not know stops it - no silent roles - and the queue goes on)
  local s0=$st
  step "launch table $n $c" table_${n}_$c.log python3 tools/launch_table.py profiles/q39/${n}_def_$c "$M/$f.cbin"
  st=$s0  # the table's own failure is a finding to read, not a failed capture; earlier failures are kept
}
for c in 128 1024 4096; do
  cap 0.5b qwen2.5-0.5b-rtn-w4g64 $c
  cap 1.5b qwen2.5-1.5b-m0 $c
  cap 3b qwen2.5-3b-m0 $c
done
cap 0.6b-g64had qwen3-0.6b-gptq-had 128
cap 0.6b-w8g128 qwen3-0.6b-w8g128-had 128
cap 0.6b-g256head qwen3-0.6b-head-w4g256-prod-gptq 128
cap 1.5b-m0h8 qwen2.5-1.5b-m0h8 128
cap 1.5b-mixed qwen2.5-1.5b-w4g64-v8-vdown-head8 128

# G164: ncu on the GEMVs of one decode token (ncu fixes its own clocks: ratios, not absolute times)
MET="gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,smsp__warps_active.avg.pct_of_peak_sustained_active,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio,smsp__issue_active.avg.pct_of_peak_sustained_active,launch__grid_size,launch__registers_per_thread"
for spec in 0.5b:qwen2.5-0.5b-rtn-w4g64:130 1.5b:qwen2.5-1.5b-m0:120; do
  IFS=: read -r m f n <<< "$spec"
  step "ncu G164 $m GEMVs" ncu_$m.log $L timeout "$(T "ncu G164" --default 1800)" python3 tools/profile_decode.py "$M/$f.cbin" \
    --tool ncu --mode vprof --rows 1 --context 128 --iterations 1 --kernel "regex:qgemv2" --launch-count "$n" \
    --section WarpStateStats --section SchedulerStats --metrics "$MET" --name q39/ncu_$m
  idle || busy
  step "ncu G164 $m summary" ncu_sum_$m.log python3 tools/ncu_metrics.py "profiles/q39/ncu_$m.details.csv" --all \
    --metrics "$MET" --out "$R/ncu_$m.json"
done
unset VRAM_KILL_MB

step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 39" pred_check_q39.log python3 tools/pred_check.py research/n5/predictions/q39.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q39.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 39 done (rc $st)"; exit $st
