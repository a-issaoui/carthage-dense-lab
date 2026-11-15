#!/usr/bin/env bash
# N32 queue u (2026-11-14, budget 14 min: a dry run, then one Carthage 30B row of ~10 min plus load): G387 (1).
# Queue t's row again (12 continuity tasks, run,short,terse, --lookup -15 --lookup-ngram 0) with the server's lookup
# trace on (E2E1_LOOKUP_TRACE -> WORKDIR.lookup/lookup_trace.jsonl: per request the prompt and output ids and every
# step's rows, accepted, match length and ms). The same binaries' policy is re-run because queue t could only fit the
# pass cost (9-16 rows: 444 ms fitted against queue s's 270 ms); the trace measures it and feeds the offline policy
# replay (exact greedy: the token stream does not depend on the policy).
# Predictions [calc]:
#   exactness: the transcript and the 1,971 passes equal queue t's; wall within 2% of 560 s (the trace is two clock
#     reads a step and one file append a request).
#   pass ms by rows: if queue s's synthetic rows hold, 72 / 108 / 165 / 270 ms at 2 / 4 / 8 / 16 rows and ~44.5 ms a
#     plain step; the fit says the 16-row pass is nearer 440 ms. Whichever is off by > 15% is the model bug to explain.
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32u.sh WORKDIR   (WORKDIR: fresh, outside the
#   repo and not directly under /tmp: G383)
# Env: QP_OUT (default results/n32/qu); a dry run: QP_ENGINE=fake QP_TASKS=roman QP_SKIP_TESTS=1.
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QP_OUT:-research/n5/results/n32/qu}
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
E2E1_LOOKUP_TRACE=1 E2E1_SERVER_ARGS="--lookup -15 --lookup-ngram 0" timeout --kill-after=30 2400 python3 "$E2E" run \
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
if [ "${QP_ENGINE:-30b}" = 30b ]; then
    if [ -s "$W.lookup/lookup_trace.jsonl" ]; then
        echo "== trace: $(wc -l < "$W.lookup/lookup_trace.jsonl") requests" | tee -a "$R/queue.log"
    else
        echo "== no lookup trace was written" | tee -a "$R/queue.log"; rc=1
    fi
    grep "NE1" "$W.lookup/server.err" | tee -a "$R/queue.log"
fi
echo "== end $(date +%T)" | tee -a "$R/queue.log"
exit "$rc"
