#!/bin/bash
# X5 serialized GPU queue 7 (2026-11-01 morning): after queue 6; the harness fixed (HTTP errors recorded per task, observations <= 2000 chars, both engines at 8192 context, a plain reply counts as the answer). The end-to-end agent benchmark (research/x5/agent_run.py)
# for Qwen2.5-1.5B and 3B, both engines tuned (performance: BENCH_ACTIVE). No source edits while it runs.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() {
  echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | $(sha256sum build/carthage-server third_party/llama.cpp/build/bin/llama-server 2>/dev/null | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG
  echo "   driver/gpu: $(nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg)" >> $LOG
}
until grep -q "queue 6 done" $LOG; do sleep 30; done
for m in 1.5b 3b; do
  echo "agent benchmark $m" > $MARK; stamp "agent benchmark $m (carthage-server --reuse 64 --warm --lookup -16 vs llama-server ngram-simple, fa off / on)"
  for i in $(seq 240); do o=$(python3 tools/measuring_lock.py run -- python3 research/x5/agent_run.py $m $R/agent2/$m 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 10; done
  echo "$o" | tail -40 > $R/agent2_$m.log; echo "   rc=$rc" >> $LOG; grep -A40 "^{" $R/agent2_$m.log | head -45 >> $LOG
done
rm -f $MARK
stamp "queue 7 done"
