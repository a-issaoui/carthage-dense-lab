#!/bin/bash
# X5 serialized queue 53 (2026-11-03): ONE full-suite run on the exact committed tree (a1ad49a: prebuild-aware plans,
# RoPE sidecar rows, the context-end stop, cap policy), then the 2 opt-in VRAM-pressure tests on the same build
# (the engine changed); nothing edited while it runs.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | $(sha256sum build/carthage-server build/libcarthage_bpts.so build/libcarthage_dense.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
echo "q53 suite" > $MARK
stamp "full suite"; timeout 14400 python3 tools/measuring_lock.py run -- python3 tools/run_suite.py $R/q53_suite > $R/q53_suite.log 2>&1; echo "   rc=$? $(tail -1 $R/q53_suite.log)" >> $LOG
stamp "opt-in pressure tests"; CARTHAGE_TEST_VRAM_PRESSURE=1 timeout 3600 python3 tools/measuring_lock.py run -- python3 -m pytest -q -p no:cacheprovider tests/test_serve_vram_pressure.py > $R/q53_pressure.log 2>&1; echo "   rc=$? $(tail -1 $R/q53_pressure.log)" >> $LOG
rm -f $MARK; stamp "queue 53 done"
