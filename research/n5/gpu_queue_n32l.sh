#!/usr/bin/env bash
# N32 queue l (2026-11-14, budget 1.5 h: four Carthage 30B rows of 13-17 min plus ~100 s of load each):
# G378, the output-token diet and the dead turns, on E2E-2 (12 hidden-test tasks), context limit 8,192 in every row.
# Plan: research/n5/plans/2026-11-14_g378_output_token_diet.md. Control: queue k's run,terse on the same engine
# binaries (10 of 12, 1,087.3 s, 80 turns, 17,747 output tokens; not re-measured).
# Wall model [calc]: turns x 3.5 s + output tokens / 22.3 (queue k: 281.5 s of TTFT over 80 turns, 797 s of decode).
# Step 0 (fail-fast, no GPU): the fake engine, one task, the widest variant: the box, the short bind and the flags.
# Step 1: run,short,terse (a: the repository at /tmp/w). Prediction [calc]: 47 path uses x 56 tokens = -2,630 tokens:
#   ~15,100 tokens, 80 turns, 960-980 s, 10 of 12. This row is the re-based control of steps 2-4.
# Step 2: open,short,terse (a+b: no Bash permission filter inside the box, unittest and script-file hints).
#   Prediction [estimate]: 8-10 of the 12 dead turns go: 70-72 turns, 820-870 s, 10 of 12.
# Step 3: edits,open,short,terse (a+b+c: shortest old_string, several calls per message). Prediction [estimate]:
#   -1,500 to -3,000 tokens: 700-800 s, 10 of 12; compliance is what the row measures (turns with 2+ tool calls,
#   old_string tokens per Edit).
# Step 4: check,edits,open,short,terse (a+b+c+d: the finish rule). Prediction [estimate]: +1 turn per task (+60 to
#   +90 s): 770-890 s, 10 to 12 of 12 (roman, intervals).
# Decision (the plan): rows under 10 passes are dropped; the default is the most passes, ties by wall.
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32l.sh WORKDIR   (WORKDIR: fresh, under /home or
#   /tmp, outside the repo)
# Env: QL_OUT (default results/n32/ql); a dry run: QL_ENGINE=fake QL_TASKS=roman.
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QL_OUT:-research/n5/results/n32/ql}
E2E=research/n5/results/claude_backend/e2e1/e2e1.py
mkdir -p "$R"
load() { cut -d' ' -f1-3 /proc/loadavg; }
echo "== start $(date +%T) git $(git rev-parse --short HEAD) load $(load)" | tee -a "$R/queue.log"
timeout 300 python3 "$E2E" run --engine fake --suite e2e2 --tasks roman --variant check,edits,open,short,terse \
    --work "$W.dry" --out "$R/dry.json" > "$R/dry.log" 2>&1
r=$?
echo "== dry run rc $r $(date +%T)" | tee -a "$R/queue.log"
if [ "$r" != 0 ] || ! grep -q 'CWD: /tmp/w' "$W.dry/raw_turns.jsonl"; then
    echo "== dry run failed: stop" | tee -a "$R/queue.log"; exit 2
fi
rc=0
for v in run,short,terse open,short,terse edits,open,short,terse check,edits,open,short,terse; do
    n=${v//,/_}
    timeout 3900 python3 "$E2E" run --engine "${QL_ENGINE:-30b}" --suite e2e2 ${QL_TASKS:+--tasks "$QL_TASKS"} \
        --variant "$v" --work "$W.$n" --out "$R/e2e2_30b_$n.json" > "$R/e2e2_30b_$n.log" 2>&1
    r=$?; [ "$r" = 0 ] || rc=1
    echo "== e2e2 carthage variant $v rc $r $(date +%T) load $(load)" | tee -a "$R/queue.log"
    grep "^e2e1:" "$R/e2e2_30b_$n.log" | tee -a "$R/queue.log"
done
echo "== end $(date +%T)" | tee -a "$R/queue.log"
exit "$rc"
