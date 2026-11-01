#!/bin/bash
# X5 serialized queue 15 (2026-11-01): the agent benchmark on the 7B (research/x5/agent_run.py 7b): Carthage --bpts
# (copy drafts on, the default) x2, its copy-off control x2, llama.cpp tuned 7B + ngram-simple, and both replays.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | $(sha256sum build/carthage-server build/libcarthage_bpts.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG
  echo "   driver/gpu: $(nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg)" >> $LOG; }
echo "agent 7B" > $MARK
stamp "agent benchmark 7B"
python3 tools/measuring_lock.py run -- python3 research/x5/agent_run.py 7b $R/agent7b > $R/agent_7b.log 2>&1; echo "   rc=$?" >> $LOG
python3 -c "import json; [print('   ', k, v) for k, v in json.load(open('$R/agent7b/summary.json')).items()]" >> $LOG 2>&1
rm -f $MARK; stamp "queue 15 done"
