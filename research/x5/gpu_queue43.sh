#!/bin/bash
# X5 serialized queue 43 (2026-11-02): SJF admission (CARTHAGE_BATCH_ADMIT=sjf, aging 10 s) vs FIFO on the pinned
# traces, P3 (4 x 1024, LO 120), order A B B A. Kill gate: mixed / agent_long latency p50 >= 10% better with p99 not
# worse than +10%; answers identical (checked).
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) + SJF | $(sha256sum build/carthage-server | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
export OMP_WAIT_POLICY=ACTIVE VRAM_KILL_MB=3400
OUT=$R/trace_sjf.jsonl; rm -f $OUT
echo "trace sjf" > $MARK
for tr in mixed agent_long chat; do
  stamp "trace $tr fifo/sjf"; python3 tools/measuring_lock.py run -- python3 research/x5/trace_replay.py run $OUT $tr FIFO=4:1024:0:::fifo SJF=4:1024:0:::sjf SJF=4:1024:0:::sjf FIFO=4:1024:0:::fifo > $R/trace_sjf_$tr.log 2>&1; echo "   rc=$?" >> $LOG
done
rm -f $MARK; stamp "queue 43 done"
