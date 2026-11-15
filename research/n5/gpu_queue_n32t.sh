#!/usr/bin/env bash
# N32 queue t (2026-11-14, budget 16 min: the lookup tests, then one Carthage 30B row of ~10 min plus load):
# G374 a after G385 and G386 (the 2..16-row pass in one CPU region, resident experts' rows on the GPU). Queue p's
# row again (12 continuity tasks, run,short,terse, --lookup -15 --lookup-ngram 0, the blind suffix policy) on the new
# binaries: the pass cost changed, the pass histogram must not (exact greedy).
# Predictions [calc]:
#   exactness: every turn whose request equals queue p's has the same generated text, and the same lookup passes.
#   speed: queue p's 1,971 passes re-priced at queue s's measured pass (72 / 108 / 165 / 270 ms at 2 / 4 / 8 / 16
#     rows, interpolated; synthetic distinct rows, so an upper bound if copied text shares experts) = 214 s for 5,588
#     tokens, plus 3,480 plain steps x 45.4 ms = 158 s: decode 372 s on the 53 turns against queue p's 564.9 s
#     (x0.66) and ~414 s without lookup (-10%). Wall 714 -> ~521 s.
#   By class: passes of <= 3 drafts still lose (-1 to -23 ms each), >= 8 drafts gain 86-189 ms each: the cost gate
#     (G374 a step 2) is priced from this row's per-class fit.
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32t.sh WORKDIR   (WORKDIR: fresh, outside the
#   repo and not directly under /tmp: G383)
# Env: QP_OUT (default results/n32/qt); a dry run: QP_ENGINE=fake QP_TASKS=roman QP_SKIP_TESTS=1.
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QP_OUT:-research/n5/results/n32/qt}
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
