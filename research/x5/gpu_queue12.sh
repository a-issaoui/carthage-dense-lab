#!/bin/bash
# X5 serialized GPU queue 12: the 7B copy-draft default (KC3) and the L1-D05 VRAM go / no-go. Gates: 7B tests,
# specplain at the defaults, regressions + served, the validator (server rebuilt); then the VRAM fit.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | $(sha256sum build/carthage-server build/libcarthage_dense.so build/carthage-bpts build/libcarthage_bpts.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
t() { local f="$R/q12_$(echo "$1" | tr ' /' '__').log"; stamp "$1"; lock python3 -m pytest -q -p no:cacheprovider "${@:2}" > "$f" 2>&1; echo "   rc=$? $(grep -E 'passed|failed' "$f" | tail -1)" >> $LOG; }
export CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10
t "7B tests" tests/test_bpts_native.py tests/test_bpts_reuse.py
for pr in l1_specplain_prompts l1_copy_cases; do stamp "specplain defaults (copy KC3) on $pr"; lock build/carthage-bpts specplain models/cbin/qwen2.5-7b-bpts-gptq-had.cbin $R/$pr.json 128 3 > $R/q12_specplain_$pr.log 2>&1; echo "   $(tail -1 $R/q12_specplain_$pr.log)" >> $LOG; done
t "regressions + served" tests/test_trace.py tests/test_dense_lookup.py tests/test_serve.py tests/test_server_native.py tests/test_native_dense_wrapper.py tests/test_serve_gpu.py
stamp "EC1 validator"; python3 tools/ec1v1_validate.py > $R/q12_validate.log 2>&1; echo "   rc=$? $(grep -E 'VALIDATED|VALIDATION' $R/q12_validate.log | tail -1)" >> $LOG
stamp "L1-D05 VRAM fit"; unset CARTHAGE_LO_CACHE_MB; lock python3 research/x5/l1_d05_vram.py > $R/q12_vram.log 2>&1; echo "   rc=$? $(grep '^{' $R/q12_vram.log | tail -1)" >> $LOG
stamp "queue 12 done"
