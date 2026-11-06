#!/bin/bash
# N5 queue 36d (2026-11-06): research/n14-verify-stats. Queue 36c again from its release gate: 36c's gate passed every
# case up to capi racecheck (research/n5/results/q36c/release_gate.log) and timed out in it at 7,900 s (E57: the gate's
# OMP_PROC_BIND pinned the sanitizer target, and so compute-sanitizer's own analysis threads, to one core: ~200% CPU,
# > 5,166 s in the case against 2,017 s unbound [measured]; fixed: tools/release_gate.py sanitizer_env). What changed
# since 36c (8947027): tools/release_gate.py (E57), tests/test_release_gate.py, this queue; no binary. Fail fast:
#  0. Preflight (queue_lib): the 1.5B / 3B / 0.5B draft pinned, the kernels = r2's (no kernel changed).
#  1. tests/test_release_gate.py, the release gate r2 --sanitize (byte-identical, shipped rows, E53's C ABI case;
#     [calc] <= 1,700 + 2,236 = 3,936 s, both parts measured unbound or bound-and-faster; the bound 2 x that), EC1.
#  2. The counters' cost: tools/lookup_bench.py 3B held-out, plain vs the hybrid -7:0:3, 3 reps, against queue 35b
#     (89.2 / 123.0 tok/s). Timed rows: the host stays quiet.
#  3. The full suite on the exact tree. 4. tools/pred_check.py on q36d.json.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q36d; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 36d stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ $st -eq 0 ] || { stamp "queue 36d stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }
D=$M/qwen2.5-0.5b-rtn-w4g64.cbin

preflight --models "qwen2.5-1.5b-m0 qwen2.5-3b-m0 qwen2.5-0.5b-rtn-w4g64" --kernels r2

# 1. correctness first
# 36b's area list passed on the same binaries (research/n5/results/q36b/area); only the gate's unit tests changed
step "pytest area: tests/test_release_gate.py (E57)" fast_tests.log $L timeout "$(T "pytest area: tests/test_release_gate" \
  --default 600)" python3 tools/run_suite.py "$R/area" --files tests/test_release_gate.py
idle || busy; gate "area tests"
g0=$(date +%s)
step "release gate r2 --sanitize (byte-identical, shipped rows, E53's C ABI case)" release_gate.log $L timeout \
  "$(T " --sanitize" --default 7900)" python3 tools/release_gate.py check r2 --sanitize
echo "gate seconds: $(( $(date +%s) - g0 ))" > "$R/gate_seconds.txt"
idle || busy; gate "release gate"
step "EC1 v1 validator (the library was rebuilt)" ec1v1.log $L timeout "$(T "EC1 v1")" python3 tools/ec1v1_validate.py
idle || busy; gate "EC1"

# 2. the counters' cost (timed rows: nothing else runs)
step "lookup_bench 3b heldout: plain vs the hybrid -7:0:3 (G162 cost)" lookup_bench_3b_heldout.log $L timeout \
  "$(T "lookup_bench 3b heldout" --default 1800)" python3 tools/lookup_bench.py "$M/qwen2.5-3b-m0.cbin" \
  research/n5/a18/prompts_heldout.json "$R/lookup_bench_3b_heldout.json" --config=-7:0:3 --draft "$D" --reps 3
grep "^aggregate" "$R/lookup_bench_3b_heldout.log" | sed 's/^/   /' >> "$LOG"
idle || busy; gate "lookup_bench (exactness)"
unset VRAM_KILL_MB

# 3-4.
step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 36d" pred_check_q36d.log python3 tools/pred_check.py research/n5/predictions/q36d.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q36d.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 36d done (rc $st)"; exit $st
