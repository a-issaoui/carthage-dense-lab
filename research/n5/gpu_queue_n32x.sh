#!/usr/bin/env bash
# N32 queue x (2026-11-15, budget 36 min: a dry run, two served long conversations of ~4 min each, two Carthage 30B
# rows of ~10 min each plus loads): G380 b, the elastic KV / expert-cache boundary, on the real model.
#   long conversations first (fail fast, exactness): results/n32/qx/long_conv.py with CARTHAGE_KV_ELASTIC=0 and with
#     the default; the prompt grows past 4,096 and 6,144 positions, then a short request. Gate: equal answers.
#   row e: the default (elastic), row f: E2E1_KV_ELASTIC=0 (the fixed layout on the same binaries). Both: 12
#     continuity tasks, run,short,terse, no lookup, --max-len 8192, the date pinned by the proxy.
# Predictions [calc] (tools/carthage_cost/moe.py elastic_blocks, queue v's 18.6 us a block a token):
#   exactness: row e's turns equal row f's turn for turn, and both equal queue v's row a (same date line; rename may
#     differ by its request, G384); the long conversation's four answers equal in both layouts.
#   blocks: 740 fixed; elastic 1,021 at kv_cap 1,024 at load, 940 at 3,072 and 900 at 4,096 while serving (a context
#     of ~2.1k sits at 3,072, or 4,096 after a shrink's one-step headroom when it grew past 2,048).
#   decode: row e x1.08-1.10 against row f (44.0 -> ~40.3 ms a token), wall -6 to -7%; not below queue v's static
#     4,096 row (x1.073) without an explanation. TTFT unchanged +- the growth ms.
#   growths: 2-4 per task (each request starts near 2k after a shrink to need + one step), 30-100 ms each, < 1% wall.
#   long conversation: growths to 3,072 / 5,120 / 7,168, a shrink at the short request; expert blocks at 7,168: 780.
#   peak VRAM: unchanged (<= 3,600 MiB, the slab is the two allocations' bytes).
#   A miss > 15% on the decode gain is a model bug to explain before G380 b closes.
# Run: python3 tools/measuring_lock.py run -- research/n5/gpu_queue_n32x.sh WORKDIR   (WORKDIR: fresh, outside the
#   repo and not directly under /tmp: G383)
# Env: QP_OUT (default results/n32/qx); a dry run: QP_ENGINE=fake QP_TASKS=roman.
#   QP_ROWS (default 'e: f:0'; 'e:' reruns the elastic row alone, G397), QP_LONG=0 skips the long conversations.
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QP_OUT:-research/n5/results/n32/qx}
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
if [ "${QP_ENGINE:-30b}" = 30b ] && [ "${QP_LONG:-1}" = 1 ]; then
    for m in fixed:CARTHAGE_KV_ELASTIC=0 elastic:CARTHAGE_KV_ELASTIC=1; do
        timeout --kill-after=30 1500 python3 "$R/long_conv.py" "$R/long_${m%%:*}.json" "${m##*:}" \
            > "$R/long_${m%%:*}.log" 2>&1
        r=$?
        echo "== long conversation ${m%%:*} rc $r $(date +%T) load $(load)" | tee -a "$R/queue.log"
        grep -A8 "^long_conv: ok\|^long_conv: the" "$R/long_${m%%:*}.log" | tee -a "$R/queue.log"
        [ "$r" = 0 ] || { echo "== the long conversation failed: stop" | tee -a "$R/queue.log"; exit 3; }
    done
    python3 - "$R" <<'PY' | tee -a "$R/queue.log"
import json, sys
a, b = (json.load(open(f"{sys.argv[1]}/long_{m}.json")) for m in ("fixed", "elastic"))
same = [x["text"] == y["text"] and x["usage"] == y["usage"] for x, y in zip(a["turns"], b["turns"], strict=True)]
print("== long conversation answers equal:", same, "elastic startup", b["startup"], "fixed", a["startup"])
sys.exit(0 if all(same) and b["startup"]["kv_mode"] == "elastic" and a["startup"]["kv_mode"] == "fixed" else 1)
PY
    [ "${PIPESTATUS[0]}" = 0 ] || { echo "== the layouts disagree: stop" | tee -a "$R/queue.log"; exit 4; }
fi
for row in ${QP_ROWS:-e: f:0}; do
    n=${row%%:*}; el=${row##*:}
    E2E1_KV_ELASTIC=$el timeout --kill-after=30 2400 python3 "$E2E" run --engine "${QP_ENGINE:-30b}" --suite e2e2 \
        --tasks "${QP_TASKS:-$T}" --variant run,short,terse --work "$W.$n" --out "$R/e2e2_30b_$n.json" \
        > "$R/e2e2_30b_$n.log" 2>&1
    r=$?
    echo "== e2e2 carthage row $n (KV elastic '${el:-default}') rc $r $(date +%T) load $(load)" | tee -a "$R/queue.log"
    grep "^e2e1:" "$R/e2e2_30b_$n.log" | tee -a "$R/queue.log"
    [ "$r" = 0 ] || rc=$r
    [ "${QP_ENGINE:-30b}" != 30b ] || grep "^NE1\|^KV:\|startup {\|shutdown {" "$W.$n/server.err" | cut -c1-400 | tee -a "$R/queue.log"
done
echo "== end $(date +%T)" | tee -a "$R/queue.log"
exit "$rc"
