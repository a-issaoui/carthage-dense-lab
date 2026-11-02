#!/bin/bash
# X5 serialized queue 46 (2026-11-02): plan-to-launch after Codex r1 + r2 fixes: the server's plan / cap / admission /
# load-failure tests, then the full suite on the final build (queue 45's suite was stopped at its start).
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) + plan-to-launch r2 | $(sha256sum build/carthage-server build/libcarthage_bpts.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
echo "q46 plan tests" > $MARK
stamp "plan / cap / admission / load-failure server tests"; python3 tools/measuring_lock.py run -- python3 -m pytest -q tests/test_serve_gpu.py -k "plan or no_cap or vram_admission or load_failure" > $R/q46_plan_tests.log 2>&1; echo "   rc=$? $(tail -1 $R/q46_plan_tests.log)" >> $LOG
echo "q46 suite" > $MARK
stamp "full suite"; timeout 14400 python3 tools/measuring_lock.py run -- python3 tools/run_suite.py $R/q46_suite > $R/q46_suite.log 2>&1; echo "   rc=$? $(tail -1 $R/q46_suite.log)" >> $LOG
rm -f $MARK; stamp "queue 46 done"
