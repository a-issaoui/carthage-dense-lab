#!/bin/bash
# X5 serialized queue 42 (2026-11-02): scheduling policies on pinned multi-user traces (research/x5/trace_replay.py),
# numerics fixed (LO 120, GER): P1 1 x 2048 / P2 2 x 1024 / P3 4 x 1024 / P4 4 x 1024 piece 256 / P5 4 x 1024 K 1-1-1-0,
# forward then reverse order per trace; chat also P6 7 x 512 (the planner's maximum at LO 120).
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | $(sha256sum build/carthage-server | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
export OMP_WAIT_POLICY=ACTIVE VRAM_KILL_MB=3400
P="P1=1:2048 P2=2:1024 P3=4:1024 P4=4:1024:256 P5=4:1024:0:1-1-1-0"
R5="P5=4:1024:0:1-1-1-0 P4=4:1024:256 P3=4:1024 P2=2:1024 P1=1:2048"
OUT=$R/trace_policies.jsonl; rm -f $OUT
echo "trace policies" > $MARK
for tr in chat agent_long mixed; do
  extra=""; [ $tr = chat ] && extra="P6=7:512"
  stamp "trace $tr forward"; python3 tools/measuring_lock.py run -- python3 research/x5/trace_replay.py run $OUT $tr $P $extra > $R/trace_$tr\_fwd.log 2>&1; echo "   rc=$?" >> $LOG
  stamp "trace $tr reverse"; python3 tools/measuring_lock.py run -- python3 research/x5/trace_replay.py run $OUT $tr $extra $R5 > $R/trace_$tr\_rev.log 2>&1; echo "   rc=$?" >> $LOG
done
rm -f $MARK; stamp "queue 42 done"
