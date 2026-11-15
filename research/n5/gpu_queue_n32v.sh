#!/usr/bin/env bash
# N32 queue v (2026-11-15, budget 24 min: a dry run, then two Carthage 30B rows of ~10 min each plus loads): G380 b
# priced on real traffic before it is built, and G389's check. Both rows: 12 continuity tasks, run,short,terse, no
# lookup (G388), the date pinned by the proxy.
#   row a: --max-len 8192 (the profile so far): the baseline on today's binaries.
#   row b: --max-len 4096 (E2E1_MAX_LEN_30B): the KV halves and the auto-fitted expert cache takes the VRAM, which is
#     what an elastic KV / cache boundary (G380 b) would give at these contexts (max 3,262 tokens in queue u).
# Predictions [calc]:
#   G389: row a's turns equal queue n's no-lookup row turn for turn (same date line, exact greedy), 53 turns, 8 of 12.
#   row b: the same turns and tokens as row a (placement invariance, G359); resident blocks 740 -> 860 (KV8V: 288 MiB
#     freed) or 900 (FP16: 384 MiB freed) at 2.39 MiB a block: this reads the KV mode G380 left open; hit share +3.6 to
#     +4.8 points at 0.55 ms a point: the plain token 42 -> 39.4-40 ms, decode x1.05 to x1.065, wall -3.5 to -4.5%
#     (decode is 73% of wall); TTFT unchanged (the prefill ring does not use the cache); peak VRAM <= 3,600 MiB.
#   A miss > 15% on the decode gain is a model bug (the hit curve or the ms per point) to explain before G380 b.
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32v.sh WORKDIR   (WORKDIR: fresh, outside the
#   repo and not directly under /tmp: G383)
# Env: QP_OUT (default results/n32/qv); a dry run: QP_ENGINE=fake QP_TASKS=roman.
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QP_OUT:-research/n5/results/n32/qv}
E2E=research/n5/results/claude_backend/e2e1/e2e1.py
T=slugify,median,lru,csvreport,roman,paginate,rename,intervals,config,inventory,wordfreq,flatten
mkdir -p "$R"
load() { cut -d' ' -f1-3 /proc/loadavg; }
echo "== start $(date +%T) git $(git rev-parse --short HEAD) load $(load)" | tee -a "$R/queue.log"
timeout --kill-after=30 300 python3 "$E2E" run --engine fake --suite e2e2 --tasks roman --variant run,short,terse \
    --work "$W.dry" --out "$R/dry.json" > "$R/dry.log" 2>&1
r=$?
echo "== dry run rc $r $(date +%T)" | tee -a "$R/queue.log"
if [ "$r" != 0 ] || ! grep -q 'CWD: /tmp/w\\nDate: 2026-11-14' "$W.dry/raw_turns.jsonl"; then
    echo "== dry run failed or the date is not pinned: stop" | tee -a "$R/queue.log"; exit 2
fi
rc=0
for row in a:8192 b:4096; do
    n=${row%%:*}; len=${row##*:}
    E2E1_MAX_LEN_30B=$len timeout --kill-after=30 2400 python3 "$E2E" run --engine "${QP_ENGINE:-30b}" --suite e2e2 \
        --tasks "${QP_TASKS:-$T}" --variant run,short,terse --work "$W.$n" --out "$R/e2e2_30b_len$len.json" \
        > "$R/e2e2_30b_len$len.log" 2>&1
    r=$?
    echo "== e2e2 carthage max-len $len rc $r $(date +%T) load $(load)" | tee -a "$R/queue.log"
    grep "^e2e1:" "$R/e2e2_30b_len$len.log" | tee -a "$R/queue.log"
    [ "$r" = 0 ] || rc=$r
    if [ "${QP_ENGINE:-30b}" = 30b ]; then
        grep "NE1" "$W.$n/server.err" | tee -a "$R/queue.log"
        grep -A1 -- '"--max-len"' "$R/e2e2_30b_len$len.json" | grep -q "\"$len\"" || { echo "== max-len $len not in server_cmd" | tee -a "$R/queue.log"; rc=1; }
    fi
done
echo "== end $(date +%T)" | tee -a "$R/queue.log"
exit "$rc"
