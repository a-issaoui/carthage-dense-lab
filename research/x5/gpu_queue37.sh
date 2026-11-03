#!/bin/bash
# X5 serialized queue 37 (2026-11-01): item 4, the final gates after P3b / BT-PCIe / the knob registry: make test (lint,
# kernel references, the curated GPU set, each step under the lock), then the complete suite (tools/run_suite.py, one
# process per test file), then specplain at the defaults on both prompt sets.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) + P3b/BT-PCIe | $(sha256sum build/carthage-server build/libcarthage_bpts.so build/libcarthage_dense.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
export CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10
stamp "make test"; timeout 7200 make test > $R/q37_make_test.log 2>&1; echo "   rc=$? $(grep -E 'passed|failed' $R/q37_make_test.log | tail -1)" >> $LOG
stamp "full suite"; timeout 14400 python3 tools/measuring_lock.py run -- python3 tools/run_suite.py $R/q37_suite > $R/q37_suite.log 2>&1; echo "   rc=$? $(tail -2 $R/q37_suite.log | tr '\n' ' ')" >> $LOG
for pr in l1_copy_cases l1_specplain_prompts; do
  stamp "specplain defaults on $pr"; python3 tools/measuring_lock.py run -- build/carthage-bpts specplain models/cbin/qwen2.5-7b-bpts-gptq-had.cbin $R/$pr.json 128 3 > $R/q37_specplain_$pr.log 2>&1; echo "   $(tail -1 $R/q37_specplain_$pr.log)" >> $LOG
done
stamp "queue 37 done"
