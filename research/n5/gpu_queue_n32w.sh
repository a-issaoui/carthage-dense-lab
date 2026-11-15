#!/usr/bin/env bash
# N32 queue w (2026-11-15, budget 40 min: a dry run, then one Carthage 30B row of ~32 min on the 32-task suite): G390.
# The fast profile plus the 'hint' variant (two facts about the tools: python3 -c is one line without # comments,
# there is no pytest), against queue n's run,short,terse row of record (20 of 32, 1,959.4 s, 169 turns, 33,096 output
# tokens, 3 HTTP 400). Queue n ran on 2026-11-14, the date the proxy now pins (G389), so the rows differ only by
# the hint; its binaries decoded ~4% slower than today's (queue v), so turns and output tokens are the paired
# figures and wall is read with that offset.
# Predictions [estimate]: 161-167 turns (-2 to -8), 31,000-32,800 output tokens, wall 1,780-1,900 s, passes 18-22
#   (wording changes moved 1-2 of 12 either way, G378 g). Adopted only if passes >= 20 and both turns and tokens
#   fall by >= 3%; otherwise the row closes with its table and the profile stays.
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32w.sh WORKDIR   (WORKDIR: fresh, outside the
#   repo and not directly under /tmp: G383)
# Env: QP_OUT (default results/n32/qw); a dry run: QP_ENGINE=fake QP_TASKS=rle.
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QP_OUT:-research/n5/results/n32/qw}
E2E=research/n5/results/claude_backend/e2e1/e2e1.py
V=run,short,terse,hint
mkdir -p "$R"
load() { cut -d' ' -f1-3 /proc/loadavg; }
echo "== start $(date +%T) git $(git rev-parse --short HEAD) load $(load)" | tee -a "$R/queue.log"
timeout --kill-after=30 300 python3 "$E2E" run --engine fake --suite e2e2 --tasks rle --variant "$V" \
    --work "$W.dry" --out "$R/dry.json" > "$R/dry.log" 2>&1
r=$?
echo "== dry run rc $r $(date +%T)" | tee -a "$R/queue.log"
if [ "$r" != 0 ] || ! grep -q 'Date: 2026-11-14.*pytest is not installed' "$W.dry/raw_turns.jsonl"; then
    echo "== dry run failed, or no pinned date or hint in the prompt: stop" | tee -a "$R/queue.log"; exit 2
fi
timeout --kill-after=30 3600 python3 "$E2E" run --engine "${QP_ENGINE:-30b}" --suite e2e2 ${QP_TASKS:+--tasks "$QP_TASKS"} \
    --variant "$V" --work "$W.hint" --out "$R/e2e2_30b_hint.json" > "$R/e2e2_30b_hint.log" 2>&1
rc=$?
echo "== e2e2 carthage variant $V rc $rc $(date +%T) load $(load)" | tee -a "$R/queue.log"
grep "^e2e1:" "$R/e2e2_30b_hint.log" | tee -a "$R/queue.log"
echo "== end $(date +%T)" | tee -a "$R/queue.log"
exit "$rc"
