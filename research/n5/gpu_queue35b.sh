#!/bin/bash
# N5 queue 35b (2026-11-06): research/n13-lookup-policy. The rest of queue 35 after its EC1 failure (E52: X-DET on the
# warm side, not reproduced in 100 + 10 x 20 re-runs, initcheck clean). Same binaries as queue 35 (the stamps: 0010f0a's
# build), so its area tests (220 passed) and release gate r2 --sanitize (clean) stay valid and are not re-run. Since
# 0010f0a: FIXES.md, research/n5/e52_repro.py, this script, predictions/q35b.json (no engine, tool or test change).
#  0. Preflight (queue_lib): the 1.5B / 3B / 0.5B draft pinned.
#  1. EC1 v1 (G157c's merge gate), host quiet.
#  2. tools/lookup_bench.py as queue 35 step 2 (plain vs -7:0 vs the hybrid at draft K = 3 / 4), every run identical to
#     plain greedy. Timed rows: the host stays quiet.
#  3. E52 probe (informative, no gate): research/n5/e52_repro.py under 10 CPU spinners (queue 35's EC1 ran at load
#     8.8): the case x100, the test's sequence x5. After the timed rows: it loads the host on purpose.
#  4. The full suite on the exact tree. 5. tools/pred_check.py on q35b.json.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q35b; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 35b stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ $st -eq 0 ] || { stamp "queue 35b stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }
D=$M/qwen2.5-0.5b-rtn-w4g64.cbin

preflight --models "qwen2.5-1.5b-m0 qwen2.5-3b-m0 qwen2.5-0.5b-rtn-w4g64" --kernels r2

# 1. the merge gate
step "EC1 v1 validator (G157c's gate; E52)" ec1v1.log $L timeout "$(T "EC1 v1")" python3 tools/ec1v1_validate.py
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

# 3. E52 under host load (informative: a mismatch is evidence for E52, not this branch's gate)
for job in "single 100" "sequence 5"; do
  read -r mode n <<< "$job"
  step "E52 probe: $mode x$n under 10 CPU spinners" e52_$mode.log $L timeout "$(T "E52 probe" --default 3600)" \
    python3 research/n5/e52_repro.py "$mode" "$n" "$R/e52_$mode.json" --stress 10
  idle || busy
done
e52=$st; st=0  # the probe does not gate the suite

# 4-5.
step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 35b" pred_check_q35b.log python3 tools/pred_check.py research/n5/predictions/q35b.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q35b.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 35b done (rc $st, E52 probe rc $e52)"; exit $st
