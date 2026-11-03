#!/bin/bash
# X5 serialized GPU queue (one benchmark owns the GPU at a time, in this order; every step logs its build hashes and
# configuration to research/x5/results/gpu_queue.log): the running pipeline A/B -> its analysis -> the H03-T served
# test -> the tracer at pipeline depth 2 and 0 -> 5 new X-DET runs (run 6 was lost unrecorded: replaced, not counted).
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log
S=/tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad
stamp() {  # build hashes, driver / CUDA, GPU state now, the model artifact and the input manifest
  echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | $(sha256sum build/carthage-server build/libcarthage_dense.so build/carthage-bpts build/carthage-bpts-trace 2>/dev/null | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG
  echo "   driver/gpu: $(nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate --format=csv,noheader) | cuda $(nvcc --version | grep -o 'release [0-9.]*') | 7B cbin $(stat -c %s models/cbin/qwen2.5-7b-bpts-gptq-had.cbin) B (sha c1a1fc29 recorded at copy) | W1 manifest $(sha256sum reports/baselines/reference/qwen2.5-7b/manifest.json | cut -c1-12)" >> $LOG
}
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
while pgrep -f "bash research/x5/lps_pipe_ab.sh" >/dev/null; do sleep 20; done
stamp "pipeline A/B analysis"; python3 research/x5/lps_pipe_ab.py >> research/x5/results/lps_pipe_ab.log 2>&1; tail -12 research/x5/results/lps_pipe_ab.log >> $LOG
stamp "H03-T served test (Qwen2.5-1.5B, Qwen3-0.6B)"
lock python3 -m pytest -q -p no:cacheprovider "tests/test_serve_gpu.py::test_native_server_reuse_and_warm_keep_greedy_answers" 2>&1 | grep -vE "^\s*$|POWER" | tail -10 >> $LOG
for d in 2 0; do
  stamp "trace depth $d (CARTHAGE_PIPELINE=$d, K3, LO 240, tau 0.4, OMP 10 active)"; rm -f $S/trace_d$d.jsonl
  CARTHAGE_PIPELINE=$d CARTHAGE_TRACE=$S/trace_d$d.jsonl CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10 \
    lock nsys profile -t cuda,nvtx -o $S/trace_d$d --force-overwrite true python3 $S/trace_drive.py build/carthage-bpts-trace >> $LOG 2>&1
  nsys export --type sqlite --force-overwrite true -o $S/trace_d$d.sqlite $S/trace_d$d.nsys-rep > /dev/null 2>&1
  python3 research/x5/trace_analyze.py $S/trace_d$d.sqlite $S/trace_d$d.jsonl >> $LOG 2>&1
done
stamp "X-DET 5 new runs"; bash research/x5/xdet_loop.sh 5 >> research/x5/results/xdet.log 2>&1
stamp "queue done"
