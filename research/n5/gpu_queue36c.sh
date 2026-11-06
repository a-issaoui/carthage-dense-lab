#!/bin/bash
# N5 queue 36c (2026-11-06): research/n14-verify-stats. Queue 36b again from its release gate: 36b's area step passed
# (333 / 0, research/n5/results/q36b/area; still valid: no file it ran changed except tests/test_release_gate.py,
# re-run here) and its gate was killed by its own step timeout (E55: 3,400 s = 2 x the gate's last 1,700 s, measured
# before E53's C ABI case added 2,236 s [measured ad hoc]), which left the sanitizer run on the GPU outside the lock
# (E56: the gate's sanitizer runs in its own session; fixed: tools/release_gate.py stop_on_sigterm). What changed
# since 36b (36558b4): tools/release_gate.py (E56), tests/test_release_gate.py, this queue; no binary. Fail fast:
#  0. Preflight (queue_lib): the 1.5B / 3B / 0.5B draft pinned, the kernels = r2's (no kernel changed).
#  1. tests/test_release_gate.py, the release gate r2 --sanitize (byte-identical, shipped rows, E53's C ABI case;
#     [calc] 1,700 + 2,236 = 3,936 s, the bound 2 x that), EC1 (the library was rebuilt since master).
#  2. The counters' cost: tools/lookup_bench.py 3B held-out, plain vs the hybrid -7:0:3, 3 reps, against queue 35b
#     (89.2 / 123.0 tok/s). Timed rows: the host stays quiet.
#  3. The full suite on the exact tree. 4. tools/pred_check.py on q36c.json.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q36c; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 36c stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ $st -eq 0 ] || { stamp "queue 36c stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }
D=$M/qwen2.5-0.5b-rtn-w4g64.cbin

preflight --models "qwen2.5-1.5b-m0 qwen2.5-3b-m0 qwen2.5-0.5b-rtn-w4g64" --kernels r2

# 1. correctness first
# 36b's area list passed on the same binaries (research/n5/results/q36b/area); only the gate's unit tests changed
step "pytest area: tests/test_release_gate.py (E56)" fast_tests.log $L timeout "$(T "pytest area: tests/test_release_gate" \
  --default 600)" python3 tools/run_suite.py "$R/area" --files tests/test_release_gate.py
idle || busy; gate "area tests"
step "release gate r2 --sanitize (byte-identical, shipped rows, E53's C ABI case)" release_gate.log $L timeout \
  "$(T " --sanitize" --default 7900)" python3 tools/release_gate.py check r2 --sanitize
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
step "predicted vs measured: queue 36c" pred_check_q36c.log python3 tools/pred_check.py research/n5/predictions/q36c.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q36c.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 36c done (rc $st)"; exit $st
