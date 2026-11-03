#!/bin/bash
# X5 serialized queue 28 (2026-11-01): item 2 screen (per-request draft depth by prompt repetition): the pinned 28-prompt
# copy benchmark at K = 1 / 2 / 3 / 4 / 5 (copy drafts on, the default) and K3 again; kill gate: the oracle best K per
# request beats K3 by < 3% -> no selector is built.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | $(sha256sum build/libcarthage_bpts.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
export CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10
OUT=$R/kscreen.jsonl; rm -f $OUT
echo "K screen" > $MARK
for k in 3 1 2 4 5 3; do stamp "K screen block K=$k"; BENCH_K=$k python3 tools/measuring_lock.py run -- python3 research/x5/l1_copy_bench.py k$k\_$(date +%s) $OUT > /dev/null 2>&1; echo "   rc=$?" >> $LOG; done
rm -f $MARK; stamp "queue 28 done"
