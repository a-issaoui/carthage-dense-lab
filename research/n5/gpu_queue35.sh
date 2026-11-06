#!/bin/bash
# N5 queue 35 (2026-11-06): research/n13-lookup-policy. G157c: lookup and a draft model together in the C ABI (lookup
# first, the draft at a fixed K when lookup finds no draft), with this branch's tools under one release gate and one
# suite. What changed since queue 34: native/capi_dense.cpp (the hybrid; libcarthage_dense.so rebuilt), the server's
# policy comment, runtime/native_dense.py (docstring), tools/lookup_bench.py (K:NGRAM:DK, --draft), tools/spec_sim.py
# (lookdraft), the tests. Fail fast:
#  0. Preflight (queue_lib): the 1.5B / 3B / 0.5B draft pinned.
#  1. Area tests (the hybrid == plain greedy, the draft path, the policy, dispatch), the release gate r2 --sanitize
#     (byte-identical, shipped rows), EC1 (the library was rebuilt).
#  2. tools/lookup_bench.py through the C ABI, plain vs -7:0 vs the hybrid at draft K = 3 and 4 (spec_sim: K = 3 best),
#     3 reps, every run identical to plain greedy: the 3B held-out and development sets, the 1.5B held-out (K = 3 only:
#     the draft does not pay there). Timed rows: the host stays quiet.
#  3. The full suite on the exact tree. 4. tools/pred_check.py on q35.json.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q35; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 35 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ $st -eq 0 ] || { stamp "queue 35 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }
D=$M/qwen2.5-0.5b-rtn-w4g64.cbin

preflight --models "qwen2.5-1.5b-m0 qwen2.5-3b-m0 qwen2.5-0.5b-rtn-w4g64" --kernels r2

# 1. correctness first
AREA="tests/test_dense_lookup.py tests/test_dense_draft.py tests/test_lookup_policy.py tests/test_spec_sim.py
  tests/test_dispatch_table.py tests/test_dispatch_kernels.py tests/test_fixes_register.py"
# shellcheck disable=SC2086
step "pytest area: G157c (hybrid == plain greedy, draft, policy, dispatch)" fast_tests.log $L timeout \
  "$(T "pytest area: G157c" --default 1800)" python3 -m pytest -q -p no:cacheprovider $AREA
idle || busy; gate "area tests"
step "release gate r2 --sanitize (byte-identical, shipped rows)" release_gate.log $L timeout "$(T " --sanitize")" \
  python3 tools/release_gate.py check r2 --sanitize
idle || busy; gate "release gate"
step "EC1 v1 validator (the library was rebuilt)" ec1v1.log $L timeout "$(T "EC1 v1")" python3 tools/ec1v1_validate.py
idle || busy; gate "EC1"

# 2. the hybrid through the C ABI (timed rows: nothing else runs)
for job in "3b heldout" "3b a18" "1.5b heldout"; do
  read -r m s <<< "$job"
  cfg="--config=-7:0 --config=-7:0:3"; [ $m = 3b ] && cfg="$cfg --config=-7:0:4"
  # shellcheck disable=SC2086
  step "lookup_bench $m $s: plain, -7:0, hybrid draft K 3 / 4 (G157c)" lookup_bench_${m}_$s.log $L timeout \
    "$(T "lookup_bench $m $s" --default 1800)" python3 tools/lookup_bench.py "$M/qwen2.5-$m-m0.cbin" \
    research/n5/a18/prompts_$s.json "$R/lookup_bench_${m}_$s.json" $cfg --draft "$D" --reps 3
  grep "^aggregate" "$R/lookup_bench_${m}_$s.log" | sed 's/^/   /' >> "$LOG"
  idle || busy; gate "lookup_bench $m $s (exactness)"
done
unset VRAM_KILL_MB

# 3-4.
step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 35" pred_check_q35.log python3 tools/pred_check.py research/n5/predictions/q35.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q35.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 35 done (rc $st)"; exit $st
