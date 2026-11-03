#!/bin/bash
# X5 serialized queue 40 (2026-11-02): final gates after VRAM admission + GER: make test (incl. build/test_ger_ref),
# the complete suite (one process per file), specplain at the defaults on both prompt sets.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) + GER | $(sha256sum build/carthage-server build/libcarthage_bpts.so build/libcarthage_dense.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
export CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10
stamp "make test"; timeout 7200 make test > $R/q40_make_test.log 2>&1; echo "   rc=$? $(grep -E 'GER vs CPU|passed|failed' $R/q40_make_test.log | tail -2 | tr '\n' ' ')" >> $LOG
stamp "full suite"; timeout 14400 python3 tools/measuring_lock.py run -- python3 tools/run_suite.py $R/q40_suite > $R/q40_suite.log 2>&1; echo "   rc=$? $(tail -1 $R/q40_suite.log)" >> $LOG
for pr in l1_copy_cases l1_specplain_prompts; do
  stamp "specplain defaults on $pr"; python3 tools/measuring_lock.py run -- build/carthage-bpts specplain models/cbin/qwen2.5-7b-bpts-gptq-had.cbin $R/$pr.json 128 3 > $R/q40_specplain_$pr.log 2>&1; echo "   $(tail -1 $R/q40_specplain_$pr.log)" >> $LOG
done
stamp "queue 40 done"
