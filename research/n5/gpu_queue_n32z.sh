#!/bin/bash
# N32 queue z (2026-11-15, budget 22 min: two dry runs, two timed Carthage 30B rows of ~9 min each).
#   Rows a and b are the same row twice: 12 tasks, run,short,terse, the new defaults: --max-len 24576 with the RoPE
#   sidecar (G378 e), the elastic KV, the tool's grep sorted (G384).
# Questions folded in:
#   G384: is a repeated row identical on all 12 tasks, turn for turn? Prediction [calc]: 0 differing turns.
#   G378 e: does the 24,576 window cost anything at short contexts? Against queue x run 2's row e (8,192) on the
#     tasks whose turns are equal: prediction [calc] decode ms/token +0.2% (6 blocks of 1,021), wall within +-1.5%;
#     startup 1,015 blocks at kv_cap 1,024; peak VRAM 3,584-3,586 MiB.
#   The noise floor of a whole row: wall of a against b on identical turns.
# Decision rule: a == b on all tasks -> G384 closes. a != b -> the differing turn's request is diffed and the row
#   stays open. Wall of a or b more than 3% above queue x run 2's on equal tasks -> the window default is examined
#   (E2E1_MAX_LEN_30B=8192 is the fallback) before anything else is timed.
# Run: python3 tools/measuring_lock.py run -- bash research/n5/gpu_queue_n32z.sh WORK (a fresh directory outside
#   the repo and not directly under /tmp: G383). Env: QZ_OUT (results/n32/qz); a dry run: QZ_ENGINE=fake.
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QZ_OUT:-research/n5/results/n32/qz}
E2E=research/n5/results/claude_backend/e2e1/e2e1.py
T=slugify,median,lru,csvreport,roman,paginate,rename,intervals,config,inventory,wordfreq,flatten
mkdir -p "$R"
load() { cut -d' ' -f1-3 /proc/loadavg; }
echo "== start $(date +%T) git $(git rev-parse --short HEAD) load $(load)" | tee -a "$R/queue.log"
# G401: another process's device memory makes the load fail (run 1) or the timings wrong: an occupied GPU stops here
apps=$(nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader) || exit 2
if [ -n "$apps" ] && [ "${QZ_ENGINE:-30b}" != fake ]; then
    echo "== the GPU is occupied: stop: $apps" | sed "s#$HOME#<home>#g" | tee -a "$R/queue.log"; exit 6
fi
timeout --kill-after=30 300 python3 "$E2E" run --engine fake --suite e2e2 --tasks roman --variant run,short,terse \
    --work "$W.dry" --out "$R/dry.json" > "$R/dry.log" 2>&1
r=$?
echo "== dry run rc $r $(date +%T)" | tee -a "$R/queue.log"
if [ "$r" != 0 ] || ! grep -q 'CWD: /tmp/w\\nDate: 2026-11-14' "$W.dry/raw_turns.jsonl"; then
    echo "== dry run failed or the date is not pinned: stop" | tee -a "$R/queue.log"; exit 2
fi
# G384's dry run: the fake engine repeats the rename task's own grep every turn; every result must be the same text
timeout --kill-after=30 300 python3 "$E2E" run --engine fake --suite e2e2 --tasks rename --variant run,short,terse \
    --fake-text '<tool_call>
{"name": "Bash", "arguments": {"command": "grep -r \"calc_total\" . --include=\"*.py\""}}
</tool_call>' --work "$W.grep" --out "$R/dry_grep.json" > "$R/dry_grep.log" 2>&1
r=$?
[ "$r" = 0 ] || { echo "== grep dry run rc $r: stop" | tee -a "$R/queue.log"; exit 2; }
python3 - "$R/dry_grep.json" <<'PY' | tee -a "$R/queue.log"
import json, sys
turns = json.load(open(sys.argv[1]))["tasks"][0]["turns"]
seen = {json.dumps(r) for t in turns for r in t["request"]["tool_results"]}
print(f"== grep dry run: {len(turns)} turns, {len(seen)} distinct tool results", [s[:70] for s in seen][:3])
sys.exit(0 if len(turns) >= 20 and len(seen) == 1 and "cart.py:" in next(iter(seen)) else 1)
PY
[ "${PIPESTATUS[0]}" = 0 ] || { echo "== the tool's grep is not ordered: stop" | tee -a "$R/queue.log"; exit 2; }
rc=0
[ "${QZ_ENGINE:-30b}" = fake ] || unset QZ_TASKS  # the gate is the whole suite: a subset is for the fake dry run only
for n in a b; do
    timeout --kill-after=30 2400 python3 "$E2E" run --engine "${QZ_ENGINE:-30b}" --suite e2e2 \
        --tasks "${QZ_TASKS:-$T}" --variant run,short,terse --work "$W.$n" --out "$R/e2e2_30b_$n.json" \
        > "$R/e2e2_30b_$n.log" 2>&1
    r=$?
    echo "== e2e2 carthage row $n rc $r $(date +%T) load $(load)" | tee -a "$R/queue.log"
    grep "^e2e1:" "$R/e2e2_30b_$n.log" | tee -a "$R/queue.log"
    [ "$r" = 0 ] || { echo "== row $n failed: stop" | tee -a "$R/queue.log"; exit "$r"; }
    [ "${QZ_ENGINE:-30b}" != 30b ] || grep "^NE1\|^KV:\|startup {\|shutdown {" "$W.$n/server.err" | cut -c1-400 | tee -a "$R/queue.log"
done
python3 research/n5/results/n32/qz_compare.py "$R/e2e2_30b_a.json" "$R/e2e2_30b_b.json" \
    research/n5/results/n32/qx2/e2e2_30b_e.json 2>&1 | tee -a "$R/queue.log"
r=${PIPESTATUS[0]}
[ "$r" = 0 ] || { echo "== rows a and b differ (rc $r)" | tee -a "$R/queue.log"; [ "$rc" != 0 ] || rc=5; }
echo "== end $(date +%T)" | tee -a "$R/queue.log"
exit "$rc"
