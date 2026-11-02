#!/bin/bash
# X5 serialized queue 50 (2026-11-02): ONE full-suite run on the exact committed tree (8764a2a) after the draft-graph budget + Python admission
# (in-flight VRAM pressure); nothing edited while it runs.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | $(sha256sum build/carthage-server build/libcarthage_bpts.so build/libcarthage_dense.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
echo "q50 suite" > $MARK
stamp "full suite"; timeout 14400 python3 tools/measuring_lock.py run -- python3 tools/run_suite.py $R/q50_suite > $R/q50_suite.log 2>&1; echo "   rc=$? $(tail -1 $R/q50_suite.log)" >> $LOG
rm -f $MARK; stamp "queue 50 done"
