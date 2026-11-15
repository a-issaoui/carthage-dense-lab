#!/bin/bash
# N33 queue a (2026-11-15, budget 15 min: one dry run, one timed Carthage 30B row of ~9 min).
#   The row is queue n32z's (12 tasks, run,short,terse, 24,576 window) with the new client settings: the model name
#   `carthage`, the key as ANTHROPIC_AUTH_TOKEN, CLAUDE_CODE_MAX_CONTEXT_TOKENS from declared_window (G408, G442),
#   the server's 'prompt is too long' refusal (G407) and the empty system message dropped (G446).
# Questions folded in:
#   G446: the prompt loses the empty system turn (about 5 tokens per request [calc]); does the row keep its pass count?
#     Prediction [calc]: 9 of 12 (queue n32z run 2: 9), wall 527 s within +-3%, prompt tokens about 109,190 - 5 x 57.
#   G408: no request reaches T = 18,652 (n32z's largest is 4,133 [measured]): 0 compactions, 0 refusals.
#   G442: every request carries the bearer key, the model name is `carthage`.
# Decision rule: passes >= 8 and no 400 and no summary request -> G407 / G408 / G442 / G446 close on this row and it
#   replaces n32z run 2 as the profile's row in docs/CLAUDE_CODE.md; otherwise the differing tasks are read before
#   the merge.
# Run: python3 tools/measuring_lock.py run -- bash research/n5/gpu_queue_n33a.sh WORK (a fresh directory outside
#   the repo and not directly under /tmp: G383). Env: QA_OUT (results/n33/qa); a dry run: QA_ENGINE=fake.
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QA_OUT:-research/n5/results/n33/qa}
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
[ "${QA_ENGINE:-30b}" = fake ] || unset QA_TASKS  # the gate is the whole suite: a subset is for the fake dry run only
timeout --kill-after=30 2400 python3 "$E2E" run --engine "${QA_ENGINE:-30b}" --suite e2e2 \
    --tasks "${QA_TASKS:-$T}" --variant run,short,terse --work "$W.a" --out "$R/e2e2_30b_a.json" \
    > "$R/e2e2_30b_a.log" 2>&1
r=$?
echo "== e2e2 carthage row a rc $r $(date +%T) load $(load)" | tee -a "$R/queue.log"
grep "^e2e1:" "$R/e2e2_30b_a.log" | tee -a "$R/queue.log"
[ "$r" = 0 ] || { echo "== row a failed: stop" | tee -a "$R/queue.log"; exit "$r"; }
[ "${QA_ENGINE:-30b}" != 30b ] || grep "^NE1\|^KV:\|startup {\|shutdown {" "$W.a/server.err" | cut -c1-400 | tee -a "$R/queue.log"
python3 - "$R/e2e2_30b_a.json" research/n5/results/n32/qz/e2e2_30b_b.json "$W.a/raw_turns.jsonl" "$T" <<'PY' | tee -a "$R/queue.log"
import json, sys
new, old = (json.load(open(p)) for p in sys.argv[1:3])
turns = [t for task in new["tasks"] for t in task["turns"]]
raw = open(sys.argv[3]).read()
summaries = raw.count("Respond with TEXT ONLY")
refused = sum(1 for t in turns if t["http_status"] == 400)
models = {t["request"]["model"] for t in turns}
print("== G446/G408/G442 row:", {k: new["score"][k] for k in ("passed", "wall_s", "turns", "prompt_tokens", "output_tokens")},
      "against n32z b", {k: old["score"][k] for k in ("passed", "wall_s", "turns", "prompt_tokens", "output_tokens")})
print(f"== largest prompt {max(t['prompt_tokens'] or 0 for t in turns)}, refusals {refused}, summary requests "
      f"{summaries}, model names {sorted(models)}")
print("== per task (new / n32z b):", [(a["name"], a["success"], b["success"]) for a, b in zip(new["tasks"], old["tasks"])])
whole = {t["name"] for t in new["tasks"]} == set(sys.argv[4].split(","))  # a subset never closes the gates
sys.exit(0 if whole and new["score"]["passed"] >= 8 and refused == 0 and summaries == 0 and models == {"carthage"} else 5)
PY
rc=${PIPESTATUS[0]}
echo "== end $(date +%T) rc $rc" | tee -a "$R/queue.log"
exit "$rc"
