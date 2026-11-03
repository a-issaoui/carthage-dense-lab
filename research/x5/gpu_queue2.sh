#!/bin/bash
# X5 serialized GPU queue 2 (2026-11-01 night). Performance steps write research/x5/results/BENCH_ACTIVE (no CPU-heavy
# work in the session while it exists: the first pipeline A/B was contaminated by concurrent compiles and commit hooks).
# Order: wait for the correctness chain -> quiet pipeline A/B rerun -> 7B traces with graph nodes (depth 2, 0) ->
# dense traces (0.6B prod, 1.5B M0; ctx 128 / 512 / 2048 / 4096) -> 5 new X-DET runs (correctness only).
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE
S=/tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad
stamp() {
  echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | $(sha256sum build/carthage-server build/libcarthage_dense.so build/carthage-bpts build/libcarthage_bpts.so 2>/dev/null | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG
  echo "   driver/gpu: $(nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate --format=csv,noheader) | cuda $(nvcc --version | grep -o 'release [0-9.]*') | load $(cut -d' ' -f1-3 /proc/loadavg)" >> $LOG
}
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
while pgrep -f "tools/ec1v1_validate.py|tests/test_trace.py|tests/test_bpts_native.py" >/dev/null; do sleep 20; done
echo "pipeline A/B quiet rerun" > $MARK; stamp "pipeline A/B quiet rerun (pipe2_*)"
bash research/x5/lps_pipe_ab2.sh > research/x5/results/lps_pipe_ab2.log 2>&1
python3 research/x5/lps_pipe_ab.py pipe2 >> research/x5/results/lps_pipe_ab2.log 2>&1; grep -v "^carthage" research/x5/results/lps_pipe_ab2.log | sed 's/  raw.*//' >> $LOG
for d in 2 0; do
  echo "7B trace depth $d" > $MARK; stamp "7B trace depth $d, graph nodes (CARTHAGE_PIPELINE=$d, K3, LO 240, tau 0.4, OMP 10 active)"; rm -f $S/trace2_d$d.jsonl
  CARTHAGE_PIPELINE=$d CARTHAGE_TRACE=$S/trace2_d$d.jsonl CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10 \
    lock nsys profile -t cuda,nvtx --cuda-graph-trace=node -o $S/trace2_d$d --force-overwrite true python3 $S/trace_drive.py build/carthage-bpts | grep -E "^[0-9]+$|rror" >> $LOG
  nsys export --type sqlite --force-overwrite true -o $S/trace2_d$d.sqlite $S/trace2_d$d.nsys-rep > /dev/null 2>&1
  python3 research/x5/trace_analyze.py $S/trace2_d$d.sqlite $S/trace2_d$d.jsonl >> $LOG 2>&1
done
for cb in qwen3-0.6b-head-w4g256-v4wide13-gu128safe13 qwen2.5-1.5b-m0; do for ctx in 128 512 2048 4096; do
  echo "dense trace $cb $ctx" > $MARK; stamp "dense trace $cb ctx $ctx (graph nodes; the artifact's accepted env)"
  lock nsys profile -t cuda,nvtx --cuda-graph-trace=node -o $S/dtrace_${cb}_$ctx --force-overwrite true python3 research/x5/trace_dense_drive.py models/cbin/$cb.cbin $ctx | grep -E '^\{' >> $LOG
  nsys export --type sqlite --force-overwrite true -o $S/dtrace_${cb}_$ctx.sqlite $S/dtrace_${cb}_$ctx.nsys-rep > /dev/null 2>&1
  python3 research/x5/trace_dense_analyze.py $S/dtrace_${cb}_$ctx.sqlite >> $LOG 2>&1
done; done
rm -f $MARK
stamp "X-DET 5 new runs (correctness)"; bash research/x5/xdet_loop.sh 5 >> research/x5/results/xdet.log 2>&1
stamp "queue 2 done"
