#!/usr/bin/env bash
# N32 queue n (2026-11-14, budget 80 min: ~25 min + ~50 min of agent wall plus ~100 s of load per row):
# G382, the two profiles of record re-measured on the 32-task E2E-2 (the first 12 tasks unchanged: the continuity
# subset), context limit 8,192, the engine binaries of queues k-m.
# Step 0 (fail-fast, no GPU): the fake engine, one new task, the short variant.
# Step 1: run,short,terse (queue l on 12 tasks: 8 of 12, 544.8 s, 53 turns, 9,121 output tokens).
#   Prediction [calc]: the continuity subset repeats queue l token for token (exact greedy, the same /tmp/w path,
#   binaries and prompt): 8 of 12, 53 turns, 9,121 tokens, 520-570 s. A different turn or token count is agent-loop
#   nondeterminism, a G382 finding. All 32 [estimate]: 45.4 s per task -> 1,300-1,600 s, 19 to 25 passes (8 of 12
#   has a 95% interval of 39-86%), 47-58 passed tasks/hour.
# Step 2: run,terse (queue k on 12 tasks: 10 of 12, 1,087.3 s, 80 turns, 17,747 tokens; the work path differs from
#   queue k's, so tokens may differ). Prediction [estimate]: continuity 9 to 11 of 12 at 980-1,200 s; all 32 at
#   90.6 s per task -> 2,600-3,200 s, 22 to 29 passes (10 of 12: 55-95%), 28-36 passed tasks/hour.
# Decision: the default profile is the one with more passed tasks per hour unless the other's pass-rate interval
#   lies wholly above its own (then quality wins); the record states both intervals.
# Also read (no extra run): the KV mode line of the load (G380 b: KV8V or FP16 at max_len 8,192).
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32n.sh WORKDIR   (WORKDIR: fresh, under /home or
#   /tmp, outside the repo)
# Env: QN_OUT (default results/n32/qn); a dry run: QN_ENGINE=fake QN_TASKS=rle.
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QN_OUT:-research/n5/results/n32/qn}
E2E=research/n5/results/claude_backend/e2e1/e2e1.py
mkdir -p "$R"
load() { cut -d' ' -f1-3 /proc/loadavg; }
echo "== start $(date +%T) git $(git rev-parse --short HEAD) load $(load)" | tee -a "$R/queue.log"
timeout --kill-after=30 300 python3 "$E2E" run --engine fake --suite e2e2 --tasks rle --variant run,short,terse \
    --work "$W.dry" --out "$R/dry.json" > "$R/dry.log" 2>&1
r=$?
echo "== dry run rc $r $(date +%T)" | tee -a "$R/queue.log"
if [ "$r" != 0 ] || ! grep -q 'CWD: /tmp/w' "$W.dry/raw_turns.jsonl"; then
    echo "== dry run failed: stop" | tee -a "$R/queue.log"; exit 2
fi
rc=0
for row in run,short,terse:3600 run,terse:5400; do  # the row and its cap: ~2x the predicted wall, 2.5 h in all
    v=${row%:*}; n=${v//,/_}
    timeout --kill-after=30 "${row#*:}" python3 "$E2E" run --engine "${QN_ENGINE:-30b}" --suite e2e2 ${QN_TASKS:+--tasks "$QN_TASKS"} \
        --variant "$v" --work "$W.$n" --out "$R/e2e2_30b_$n.json" > "$R/e2e2_30b_$n.log" 2>&1
    r=$?; [ "$r" = 0 ] || rc=1
    echo "== e2e2 carthage variant $v rc $r $(date +%T) load $(load)" | tee -a "$R/queue.log"
    grep "^e2e1:" "$R/e2e2_30b_$n.log" | tee -a "$R/queue.log"
    grep -ih "kv" "$W.$n/server.err" 2>/dev/null | head -5 | tee -a "$R/queue.log"
done
echo "== end $(date +%T)" | tee -a "$R/queue.log"
exit "$rc"
