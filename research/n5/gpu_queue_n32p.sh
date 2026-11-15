#!/usr/bin/env bash
# N32 queue p (2026-11-14, budget 20 min: two short GPU tests, then one Carthage 30B row of ~12 min plus load):
# G374 a, the counters behind step 0's miss (queue o: exact on 48 of 48 turns, decode x0.746 against a predicted
# -10% to +15%). The server now reports its lookup verify passes by drafted and accepted tokens
# (carthage_lookup_passes_total, cdense_lookup_hist, ABI 15) and the harness records them per turn (lookup_passes).
# Row: queue o's row again (12 continuity tasks, run,short,terse, --lookup -15 --lookup-ngram 0) on the new binary.
# It is re-measured because the binary changed and the counters are what the row is for.
# Predictions:
#   exactness [calc]: every turn whose request equals queue o's has the same generated text (the counters are host
#     integers; numerics byte_identical; no kernel, dispatch or VRAM change).
#   speed [calc]: decode on those turns within the 6% run-to-run drift of queue o's 528.0 s (one array increment
#     per pass).
#   histogram [estimate]: most passes accept 0 tokens (the suffix rule drafts on prose); accepted tokens per pass
#     below 2 overall and above 4 only on Edit turns. With per-turn decode seconds the passes give the measured cost
#     of an M-row pass on today's path (model: 104 / 157 / 238 / 337 ms at M = 2 / 4 / 8 / 16 [calc]).
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32p.sh WORKDIR   (WORKDIR: fresh, outside the
#   repo and not directly under /tmp: G383)
# Env: QP_OUT (default results/n32/qp); a dry run: QP_ENGINE=fake QP_TASKS=roman QP_SKIP_TESTS=1.
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QP_OUT:-research/n5/results/n32/qp}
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
if [ -z "${QP_SKIP_TESTS:-}" ]; then
    timeout --kill-after=30 900 python3 -m pytest -q -x tests/test_dense_lookup.py \
        "tests/test_serve_gpu.py::test_native_server_lookup_keeps_greedy_answers" > "$R/tests.log" 2>&1
    r=$?
    echo "== lookup tests rc $r $(date +%T): $(tail -1 "$R/tests.log")" | tee -a "$R/queue.log"
    [ "$r" = 0 ] || { echo "== tests failed: stop" | tee -a "$R/queue.log"; exit 2; }
fi
E2E1_SERVER_ARGS="--lookup -15 --lookup-ngram 0" timeout --kill-after=30 2400 python3 "$E2E" run \
    --engine "${QP_ENGINE:-30b}" --suite e2e2 --tasks "${QP_TASKS:-$T}" --variant run,short,terse \
    --work "$W.lookup" --out "$R/e2e2_30b_lookup.json" > "$R/e2e2_30b_lookup.log" 2>&1
rc=$?
echo "== e2e2 carthage lookup -15:0 rc $rc $(date +%T) load $(load)" | tee -a "$R/queue.log"
grep "^e2e1:" "$R/e2e2_30b_lookup.log" | tee -a "$R/queue.log"
if [ "${QP_ENGINE:-30b}" = 30b ] && ! grep -q '"lookup": \[' "$R/e2e2_30b_lookup.json"; then
    echo "== the server did not record the lookup setting" | tee -a "$R/queue.log"; rc=1
fi
if [ "${QP_ENGINE:-30b}" = 30b ] && ! grep -q '"lookup_passes"' "$R/e2e2_30b_lookup.json"; then
    echo "== no turn recorded its lookup passes" | tee -a "$R/queue.log"; rc=1
fi
echo "== end $(date +%T)" | tee -a "$R/queue.log"
exit "$rc"
