#!/usr/bin/env bash
# N32 queue o (2026-11-14, budget 15 min: one Carthage 30B row of ~10 min plus ~60 s of load):
# G374 a step 0 (plans/2026-11-14_g374a_moe_copy_drafts.md): the server's existing prompt-lookup speculation on the
# MoE, with no engine change, on the 12 continuity tasks of E2E-2, profile run,short,terse, `--lookup -15
# --lookup-ngram 0` (adaptive drafts up to 15 tokens, verified in one 2..16-row pass on today's all-CPU row path).
# Base: queue n's row on the same binaries and suite (9 of 12, 570.0 s, 54 turns, 9,160 tokens; not re-measured).
# Predictions:
#   exactness [calc]: every turn whose request equals queue n's has the same generated text; 11 of 12 tasks are
#     identical turn for turn (rename depends on directory order, G384). Any other difference = the M-row pass is
#     not row-count invariant on the 30B: stop and find the layer.
#   speed [calc]: a fully accepted pass of M rows costs 12 + 30 x distinct experts / 4.24 ms on today's path
#     (104 / 157 / 238 / 337 ms at M = 2 / 4 / 8 / 16 against 42 ms per decoded token): a gain only on accepted runs
#     of >= 4-5 tokens, a loss on every rejected draft. Decode time of the row: -10% to +15% against the base
#     [estimate]; the per-turn decode rate on Edit turns against the same turns of the base is the read-out that
#     sizes G356 c.
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32o.sh WORKDIR   (WORKDIR: fresh, outside the
#   repo and not directly under /tmp: G383)
# Env: QO_OUT (default results/n32/qo); a dry run: QO_ENGINE=fake QO_TASKS=roman.
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QO_OUT:-research/n5/results/n32/qo}
E2E=research/n5/results/claude_backend/e2e1/e2e1.py
T=slugify,median,lru,csvreport,roman,paginate,rename,intervals,config,inventory,wordfreq,flatten
mkdir -p "$R"
load() { cut -d' ' -f1-3 /proc/loadavg; }
echo "== start $(date +%T) git $(git rev-parse --short HEAD) load $(load)" | tee -a "$R/queue.log"
timeout --kill-after=30 300 python3 "$E2E" run --engine fake --suite e2e2 --tasks roman --variant run,short,terse \
    --work "$W.dry" --out "$R/dry.json" > "$R/dry.log" 2>&1
r=$?
echo "== dry run rc $r $(date +%T)" | tee -a "$R/queue.log"
if [ "$r" != 0 ] || ! grep -q 'CWD: /tmp/w' "$W.dry/raw_turns.jsonl"; then
    echo "== dry run failed: stop" | tee -a "$R/queue.log"; exit 2
fi
E2E1_SERVER_ARGS="--lookup -15 --lookup-ngram 0" timeout --kill-after=30 2400 python3 "$E2E" run \
    --engine "${QO_ENGINE:-30b}" --suite e2e2 --tasks "${QO_TASKS:-$T}" --variant run,short,terse \
    --work "$W.lookup" --out "$R/e2e2_30b_lookup.json" > "$R/e2e2_30b_lookup.log" 2>&1
rc=$?
echo "== e2e2 carthage lookup -15:0 rc $rc $(date +%T) load $(load)" | tee -a "$R/queue.log"
grep "^e2e1:" "$R/e2e2_30b_lookup.log" | tee -a "$R/queue.log"
if [ "${QO_ENGINE:-30b}" = 30b ] && ! grep -q '"lookup": \[' "$R/e2e2_30b_lookup.json"; then
    echo "== the server did not record the lookup setting" | tee -a "$R/queue.log"; rc=1
fi
echo "== end $(date +%T)" | tee -a "$R/queue.log"
exit "$rc"
