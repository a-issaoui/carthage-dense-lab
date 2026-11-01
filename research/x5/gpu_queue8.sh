#!/bin/bash
# X5 serialized GPU queue 8 (2026-11-01 morning): Carthage server-flag ablation in the agent loop (full / no_warm /
# no_lookup / plain, 2 reps each) for 1.5B and 3B, then the agent head-to-head again with the parser fix (bare tool
# lines). Performance: BENCH_ACTIVE. No source edits while it runs.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | $(sha256sum build/carthage-server | cut -c1-12)" >> $LOG
  echo "   driver/gpu: $(nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg)" >> $LOG; }
lockrun() { local o rc; for i in $(seq 240); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 10; done; echo "$o"; }
for m in 1.5b 3b; do
  echo "agent ablation $m" > $MARK; stamp "agent ablation $m"
  lockrun python3 research/x5/agent_run.py $m $R/agent_abl/$m ablation | grep -A60 '^{' > $R/agent_abl_$m.log; cat $R/agent_abl_$m.log >> $LOG
done
for m in 1.5b 3b; do
  echo "agent head-to-head $m" > $MARK; stamp "agent head-to-head $m (parser fix)"
  lockrun python3 research/x5/agent_run.py $m $R/agent3/$m | grep -A60 '^{' > $R/agent3_$m.log; cat $R/agent3_$m.log >> $LOG
done
rm -f $MARK; stamp "queue 8 done"
