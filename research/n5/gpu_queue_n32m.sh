#!/usr/bin/env bash
# N32 queue m (2026-11-14, budget 40 min: two Carthage 30B rows of ~11-12 min plus ~100 s of load each):
# G378 g on E2E-2 (12 hidden-test tasks), context limit 8,192. Base: queue l's run,short,terse on the same engine
# binaries (8 of 12, 544.8 s, 53 turns, 9,121 output tokens, 52.9 passed tasks/hour; not re-measured). Control of
# record: queue k's run,terse (10 of 12, 1,087.3 s).
# Wall model [calc]: turns x 2.6 s + output tokens / 22.3 (queue l, the short row: 135.4 s of TTFT over 53 turns).
# Step 0 (fail-fast, no GPU): the fake engine, one task, the widest variant.
# Step 1: run,short,terse,verify (one bounded check after the last edit). Prediction [calc]: 53 turns + 12 checks +
#   ~6 fix turns = ~71 turns, ~11,500 tokens, 660-720 s, 9 to 11 of 12 (rename and flatten back), ~50 passed tasks/hour.
# Step 2: free,short,terse,verify (no Bash permission filter inside the box, no extra text). Prediction [estimate]:
#   as step 1 minus the 2-4 turns the filter blocks: 640-720 s, 9 to 11 of 12. A turn count above 85 means the
#   open Bash invites exploration by itself (queue l could not separate it from the unittest sentence).
# Decision: the default becomes the row with the most passed tasks per hour among rows with >= 9 passes (the 12
# tasks cannot separate 9 from 10: G382); under that, run,terse stays.
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32m.sh WORKDIR   (WORKDIR: fresh, under /home or
#   /tmp, outside the repo)
# Env: QM_OUT (default results/n32/qm); a dry run: QM_ENGINE=fake QM_TASKS=roman.
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QM_OUT:-research/n5/results/n32/qm}
E2E=research/n5/results/claude_backend/e2e1/e2e1.py
mkdir -p "$R"
load() { cut -d' ' -f1-3 /proc/loadavg; }
echo "== start $(date +%T) git $(git rev-parse --short HEAD) load $(load)" | tee -a "$R/queue.log"
timeout 300 python3 "$E2E" run --engine fake --suite e2e2 --tasks roman --variant free,short,terse,verify \
    --work "$W.dry" --out "$R/dry.json" > "$R/dry.log" 2>&1
r=$?
echo "== dry run rc $r $(date +%T)" | tee -a "$R/queue.log"
if [ "$r" != 0 ] || ! grep -q 'CWD: /tmp/w' "$W.dry/raw_turns.jsonl"; then
    echo "== dry run failed: stop" | tee -a "$R/queue.log"; exit 2
fi
rc=0
for v in run,short,terse,verify free,short,terse,verify; do
    n=${v//,/_}
    timeout 3900 python3 "$E2E" run --engine "${QM_ENGINE:-30b}" --suite e2e2 ${QM_TASKS:+--tasks "$QM_TASKS"} \
        --variant "$v" --work "$W.$n" --out "$R/e2e2_30b_$n.json" > "$R/e2e2_30b_$n.log" 2>&1
    r=$?; [ "$r" = 0 ] || rc=1
    echo "== e2e2 carthage variant $v rc $r $(date +%T) load $(load)" | tee -a "$R/queue.log"
    grep "^e2e1:" "$R/e2e2_30b_$n.log" | tee -a "$R/queue.log"
done
echo "== end $(date +%T)" | tee -a "$R/queue.log"
exit "$rc"
