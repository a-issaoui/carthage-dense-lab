#!/bin/bash
# X5 serialized queue 18 (2026-11-01): PF-OV (overlapped prefill plane copies) gates: 7B tests incl. CR1, specplain at
# the defaults on both prompt sets, regressions + served, then the 7B agent benchmark (CR1 + PF-OV).
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) + PF-OV | $(sha256sum build/carthage-server build/libcarthage_bpts.so build/carthage-bpts | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG
  echo "   driver/gpu: $(nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg)" >> $LOG; }
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
export CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10
stamp "7B tests"; lock python3 -m pytest -q -p no:cacheprovider tests/test_bpts_native.py tests/test_bpts_reuse.py tests/test_bpts_reuse_cr1.py > $R/q18_7b_tests.log 2>&1; echo "   rc=$? $(grep -E 'passed|failed' $R/q18_7b_tests.log | tail -1)" >> $LOG
for pr in l1_copy_cases l1_specplain_prompts; do
  stamp "specplain defaults on $pr"; lock build/carthage-bpts specplain models/cbin/qwen2.5-7b-bpts-gptq-had.cbin $R/$pr.json 128 3 > $R/q18_specplain_$pr.log 2>&1; echo "   $(tail -1 $R/q18_specplain_$pr.log)" >> $LOG
done
stamp "regressions + served"; lock python3 -m pytest -q -p no:cacheprovider tests/test_trace.py tests/test_dense_lookup.py tests/test_serve.py tests/test_server_native.py tests/test_native_dense_wrapper.py tests/test_serve_gpu.py > $R/q18_regressions.log 2>&1; echo "   rc=$? $(grep -E 'passed|failed' $R/q18_regressions.log | tail -1)" >> $LOG
echo "agent 7B PF-OV" > $MARK
stamp "agent benchmark 7B (CR1 + PF-OV)"; python3 tools/measuring_lock.py run -- python3 research/x5/agent_run.py 7b $R/agent7b_pfov > $R/agent_7b_pfov.log 2>&1; echo "   rc=$?" >> $LOG
python3 -c "import json; [print('   ', k, v) for k, v in json.load(open('$R/agent7b_pfov/summary.json')).items()]" >> $LOG 2>&1
rm -f $MARK; stamp "queue 18 done"
