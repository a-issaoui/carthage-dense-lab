#!/bin/bash
# X5 serialized queue 17 (2026-11-01): CR1 class-preserving reuse on the 7B: the served tests (incl. the 7B --reuse 64
# chat), then the 7B agent benchmark (CR1 x2, whole-chunk control x2, llama.cpp, replays).
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) + CR1 | $(sha256sum build/carthage-server build/libcarthage_bpts.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG
  echo "   driver/gpu: $(nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg)" >> $LOG; }
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
stamp "server + regression tests"; lock python3 -m pytest -q -p no:cacheprovider tests/test_serve.py tests/test_server_native.py tests/test_serve_gpu.py tests/test_trace.py tests/test_dense_lookup.py tests/test_native_dense_wrapper.py > $R/q17_tests.log 2>&1; echo "   rc=$? $(grep -E 'passed|failed' $R/q17_tests.log | tail -1)" >> $LOG
echo "agent 7B CR1" > $MARK
stamp "agent benchmark 7B (CR1)"; python3 tools/measuring_lock.py run -- python3 research/x5/agent_run.py 7b $R/agent7b_cr1 > $R/agent_7b_cr1.log 2>&1; echo "   rc=$?" >> $LOG
python3 -c "import json; [print('   ', k, v) for k, v in json.load(open('$R/agent7b_cr1/summary.json')).items()]" >> $LOG 2>&1
rm -f $MARK; stamp "queue 17 done"
