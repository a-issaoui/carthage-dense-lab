#!/bin/bash
# X5 serialized queue 23 (2026-11-01): P3 continuous batching gates (7B tests incl. the batch test, regressions +
# served incl. the batched server test), then the open-loop load benchmark (Carthage slots 1 / 4, llama.cpp -np 1 / 4).
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) + P3 | $(sha256sum build/carthage-server build/libcarthage_bpts.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG
  echo "   driver/gpu: $(nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg)" >> $LOG; }
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
export CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10
stamp "7B tests + batch"; lock python3 -m pytest -q -p no:cacheprovider tests/test_bpts_native.py tests/test_bpts_reuse.py tests/test_bpts_reuse_cr1.py tests/test_bpts_batch.py > $R/q23_7b_tests.log 2>&1; echo "   rc=$? $(grep -E 'passed|failed' $R/q23_7b_tests.log | tail -1)" >> $LOG
stamp "regressions + served"; lock python3 -m pytest -q -p no:cacheprovider tests/test_trace.py tests/test_dense_lookup.py tests/test_serve.py tests/test_server_native.py tests/test_native_dense_wrapper.py tests/test_serve_gpu.py > $R/q23_regressions.log 2>&1; echo "   rc=$? $(grep -E 'passed|failed' $R/q23_regressions.log | tail -1)" >> $LOG
echo "load bench" > $MARK
stamp "open-loop load benchmark 7B"; python3 tools/measuring_lock.py run -- python3 research/x5/load_bench.py $R/load_bench.jsonl > $R/load_bench.log 2>&1; echo "   rc=$?" >> $LOG
python3 -c "
import json
for l in open('$R/load_bench.jsonl'):
    d = json.loads(l); print('    %-16s rate %.1f  agg %6.2f tok/s  ttft p50 %.2f p95 %.2f s  decode p50 %.1f p5 %.1f tok/s  gap p95 %.0f ms  peak %d MiB' % (d['engine'], d['rate'], d['aggregate_tok_s'], d['ttft_p50'], d['ttft_p95'], d['decode_tok_s_p50'], d['decode_tok_s_p5'], d['gap_p95_ms'], d['peak_mib']))
" >> $LOG 2>&1
rm -f $MARK; stamp "queue 23 done"
