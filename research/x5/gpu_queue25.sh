#!/bin/bash
# X5 serialized queue 25 (2026-11-01): P3 after Codex round 2 (solo cleared before finish, set_reuse refused while
# requests are in flight): 7B tests incl. batch, regressions + served, lint.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) + P3 r2 | $(sha256sum build/carthage-server build/libcarthage_bpts.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
export CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10
stamp "7B tests + batch"; lock python3 -m pytest -q -p no:cacheprovider tests/test_bpts_native.py tests/test_bpts_reuse.py tests/test_bpts_reuse_cr1.py tests/test_bpts_batch.py > $R/q25_7b_tests.log 2>&1; echo "   rc=$? $(grep -E 'passed|failed' $R/q25_7b_tests.log | tail -1)" >> $LOG
for pr in l1_copy_cases l1_specplain_prompts; do
  stamp "specplain defaults on $pr"; lock build/carthage-bpts specplain models/cbin/qwen2.5-7b-bpts-gptq-had.cbin $R/$pr.json 128 3 > $R/q25_specplain_$pr.log 2>&1; echo "   $(tail -1 $R/q25_specplain_$pr.log)" >> $LOG
done
stamp "regressions + served"; lock python3 -m pytest -q -p no:cacheprovider tests/test_trace.py tests/test_dense_lookup.py tests/test_serve.py tests/test_server_native.py tests/test_native_dense_wrapper.py tests/test_serve_gpu.py > $R/q25_regressions.log 2>&1; echo "   rc=$? $(grep -E 'passed|failed' $R/q25_regressions.log | tail -1)" >> $LOG
stamp "lint"; timeout 900 make lint > $R/q25_lint.log 2>&1; echo "   rc=$?" >> $LOG
stamp "queue 25 done"
