#!/bin/bash
# N5 queue 38 (2026-11-06): research/n16-verify-occupancy. No engine change (G161 closed offline; E59 tools/gate_plan.py;
# research scripts): tools/gate_plan.py plans the preflight, the register test, test_gate_plan and the suite, no
# release gate. The GPU questions folded in:
#  E60   the fresh set's plain streams on both models and the 0.5B draft's teacher-forced argmax on them
#        (tools/spec_streams.py, as queues 29 / 33), then research/n5/e60_fresh_sim.py (CPU): the simulator's ratios
#        against queue 37's measured ones (3B x1.258 / x1.425, 1.5B x1.298 / x1.192).
#  G164  an nsys split of one decode token at context 128 (tools/profile_decode.py decodeprof + tools/token_split.py)
#        for the 0.5B draft (67% of the ceiling [calc]), and the 1.5B / 3B on the same build (D12: 81% / 83%):
#        the per-family time and achieved bandwidth (tools/cost_model.py) say where the draft's 0.57 ms to the floor is.
#  merge the full suite on the exact tree.
# Fail fast: preflight, the area tests (CPU), the streams (accuracy only), the profiles (timed: the host stays quiet),
# then the suite. Invalidated by: a native source or build change (the stamps), the models, tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q38; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 38 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ $st -eq 0 ] || { stamp "queue 38 stopped after a failed step: $1 (rc 1)"; exit 1; }; }

preflight --models "qwen2.5-1.5b-m0 qwen2.5-3b-m0 qwen2.5-0.5b-rtn-w4g64" --kernels r2

step "pytest area: E59 / the register" fast_tests.log $L timeout "$(T "pytest area: E59" --default 900)" \
  python3 tools/run_suite.py "$R/area" --files tests/test_gate_plan.py tests/test_fixes_register.py
gate "area tests"

# E60: the fresh set's streams (accuracy only)
P=research/n5/a18/prompts_fresh.json; D=$M/qwen2.5-0.5b-rtn-w4g64.cbin
for m in 3b 1.5b; do
  step "fresh streams $m" streams_$m.log $L timeout "$(T "fresh streams" --default 1800)" \
    python3 tools/spec_streams.py streams "$M/qwen2.5-$m-m0.cbin" $P "$R/streams_$m.json" --max-new 256
  idle || busy; gate "streams $m"
  step "fresh draft-tf 0.5b on $m" draft_tf_$m.log $L timeout "$(T "draft-tf" --default 1800)" \
    python3 tools/spec_streams.py draft-tf "$D" $P "$R/streams_$m.json" "$R/draft_tf_$m.json"
  idle || busy; gate "draft-tf $m"
done
step "E60: the simulator on the fresh streams" fresh_sim.log python3 research/n5/e60_fresh_sim.py "$R" "$R/fresh_sim.json"
sed 's/^/   /' "$R/fresh_sim.log" >> "$LOG"

# G164 / D12: one decode token split per model at context 128 (timed: nothing else runs)
for spec in 0.5b:qwen2.5-0.5b-rtn-w4g64:24 1.5b:qwen2.5-1.5b-m0:28 3b:qwen2.5-3b-m0:36; do
  IFS=: read -r m f layers <<< "$spec"
  step "profile $m decode 128" prof_$m.log $L timeout "$(T "profile decode" --default 1800)" \
    python3 tools/profile_decode.py "$M/$f.cbin" --tool nsys --mode decodeprof --context 128 --iterations 64 --name q38/${m}_def_128
  idle || busy
  step "split $m decode 128" split_$m.log python3 tools/token_split.py profiles/q38/${m}_def_128 $layers
  step "cost model $m" achieved_$m.log python3 tools/cost_model.py fit "$M/$f.cbin" profiles/q38/${m}_def_128
  head -3 "$R/split_$m.log" | sed 's/^/   /' >> "$LOG"
done
unset VRAM_KILL_MB

step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 38" pred_check_q38.log python3 tools/pred_check.py research/n5/predictions/q38.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q38.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 38 done (rc $st)"; exit $st
