#!/bin/bash
# X5 serialized queue 41 (2026-11-02): the complete suite on the final build (after the admission test fix).
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) + GER + admission test fix | $(sha256sum build/carthage-server build/libcarthage_bpts.so build/libcarthage_dense.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
export CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10
stamp "full suite"; timeout 14400 python3 tools/measuring_lock.py run -- python3 tools/run_suite.py $R/q41_suite > $R/q41_suite.log 2>&1; echo "   rc=$? $(tail -1 $R/q41_suite.log)" >> $LOG
stamp "queue 41 done"
