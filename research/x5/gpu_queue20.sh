#!/bin/bash
# X5 serialized queue 20 (2026-11-01): dense agent head-to-heads (1.5B, 3B) on the current server (warm delay, PF-T64).
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | $(sha256sum build/carthage-server build/libcarthage_dense.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG
  echo "   driver/gpu: $(nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg)" >> $LOG; }
echo "agent dense" > $MARK
for m in 1.5b 3b; do
  stamp "agent benchmark $m"; python3 tools/measuring_lock.py run -- python3 research/x5/agent_run.py $m $R/agent4/$m > $R/agent4_$m.log 2>&1; echo "   rc=$?" >> $LOG
  python3 -c "import json; [print('   ', k, v) for k, v in json.load(open('$R/agent4/$m/summary.json')).items()]" >> $LOG 2>&1
done
rm -f $MARK; stamp "queue 20 done"
