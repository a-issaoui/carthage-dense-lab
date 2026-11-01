#!/bin/bash
# X5 serialized GPU queue 3 (2026-11-01 night): correctness gates for the tracer, the 7B reuse / warm C API, the 7B
# server backend and the depth-0 default; then the dense traces (performance: BENCH_ACTIVE) and 5 X-DET runs. Nothing in
# native/, kernels/ or the Makefile may change while it runs (the library-stamp guard refuses stale builds).
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
S=/tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad
stamp() {
  echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | $(sha256sum build/carthage-server build/libcarthage_dense.so build/carthage-bpts build/libcarthage_bpts.so 2>/dev/null | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG
  echo "   driver/gpu: $(nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate --format=csv,noheader) | cuda $(nvcc --version | grep -o 'release [0-9.]*') | load $(cut -d' ' -f1-3 /proc/loadavg)" >> $LOG
}
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
t() { stamp "$1"; lock python3 -m pytest -q -p no:cacheprovider "${@:2}" > "$R/q3_$(echo "$1" | tr ' /' '__').log" 2>&1; echo "   rc=$? $(grep -E 'passed|failed' "$R/q3_$(echo "$1" | tr ' /' '__').log" | tail -1)" >> $LOG; }
t "tracer on-off" tests/test_trace.py
t "7B reuse warm" tests/test_bpts_reuse.py
t "regressions" tests/test_dense_lookup.py tests/test_serve.py tests/test_server_native.py tests/test_native_dense_wrapper.py tests/test_serve_gpu.py tests/test_bpts_native.py
stamp "7B specplain at the default depth 0 (11 prompts x 128)"
CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10 lock build/carthage-bpts specplain models/cbin/qwen2.5-7b-bpts-gptq-had.cbin $R/l1_specplain_prompts.json 128 3 > $R/l1_specplain_d0.log 2>&1
echo "   $(tail -1 $R/l1_specplain_d0.log)" >> $LOG
stamp "EC1 validator"; python3 tools/ec1v1_validate.py > $R/q3_validate.log 2>&1; echo "   rc=$? $(grep -E 'VALIDATED|VALIDATION' $R/q3_validate.log | tail -1)" >> $LOG
for cb in qwen3-0.6b-head-w4g256-v4wide13-gu128safe13 qwen2.5-1.5b-m0; do for ctx in 128 512 2048 4096; do
  echo "dense trace $cb $ctx" > $MARK; stamp "dense trace $cb ctx $ctx (graph nodes; the artifact's accepted env)"
  lock nsys profile -t cuda,nvtx --cuda-graph-trace=node -o $S/dtrace_${cb}_$ctx --force-overwrite true python3 research/x5/trace_dense_drive.py models/cbin/$cb.cbin $ctx > $R/q3_dtrace_${cb}_$ctx.log 2>&1
  grep -E '^\{|Error|rror:' $R/q3_dtrace_${cb}_$ctx.log | head -3 >> $LOG
  nsys export --type sqlite --force-overwrite true -o $S/dtrace_${cb}_$ctx.sqlite $S/dtrace_${cb}_$ctx.nsys-rep > /dev/null 2>&1
  python3 research/x5/trace_dense_analyze.py $S/dtrace_${cb}_$ctx.sqlite >> $LOG 2>&1
done; done
rm -f $MARK
stamp "X-DET 5 new runs (correctness)"; bash research/x5/xdet_loop.sh 5 >> $R/xdet.log 2>&1
stamp "queue 3 done"
