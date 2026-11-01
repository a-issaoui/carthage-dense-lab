#!/bin/bash
# X5 serialized GPU queue 9 (2026-11-01 morning): the final build (bpts.cu back to the committed file; server with the
# warm delay), the full gate set, and the agent-loop ablation with the warm delay (performance: BENCH_ACTIVE).
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | $(sha256sum build/carthage-server build/libcarthage_dense.so build/carthage-bpts build/libcarthage_bpts.so 2>/dev/null | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG
  echo "   driver/gpu: $(nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg)" >> $LOG; }
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
t() { local f="$R/q9_$(echo "$1" | tr ' /' '__').log"; stamp "$1"; lock python3 -m pytest -q -p no:cacheprovider "${@:2}" > "$f" 2>&1; echo "   rc=$? $(grep -E 'passed|failed' "$f" | tail -1)" >> $LOG; }
stamp "final build"; make build/libcarthage_dense.so build/carthage-server build/carthage-bpts build/libcarthage_bpts.so build/carthage-native > $R/q9_build.log 2>&1; echo "   rc=$? $(grep -E 'warning:|error:' $R/q9_build.log | wc -l) diagnostics" >> $LOG
t "tracer on-off" tests/test_trace.py
t "7B binding + reuse warm" tests/test_bpts_native.py tests/test_bpts_reuse.py
t "regressions + served" tests/test_dense_lookup.py tests/test_serve.py tests/test_server_native.py tests/test_native_dense_wrapper.py tests/test_serve_gpu.py
stamp "7B specplain depth 0"; CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10 lock build/carthage-bpts specplain models/cbin/qwen2.5-7b-bpts-gptq-had.cbin $R/l1_specplain_prompts.json 128 3 > $R/q9_specplain.log 2>&1; echo "   $(tail -1 $R/q9_specplain.log)" >> $LOG
stamp "EC1 validator"; python3 tools/ec1v1_validate.py > $R/q9_validate.log 2>&1; echo "   rc=$? $(grep -E 'VALIDATED|VALIDATION' $R/q9_validate.log | tail -1)" >> $LOG
for m in 1.5b 3b; do
  echo "agent ablation $m (warm delay)" > $MARK; stamp "agent ablation $m (full = warm after 200 ms idle; warm_now = immediate; no_warm; plain)"
  lock python3 research/x5/agent_run.py $m $R/agent_abl2/$m ablation | grep -A60 '^{' > $R/agent_abl2_$m.log; cat $R/agent_abl2_$m.log >> $LOG
done
rm -f $MARK; stamp "queue 9 done"
