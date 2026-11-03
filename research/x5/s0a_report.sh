#!/usr/bin/env bash
# X5 PLAN step 0a stage 2: per class, llama.cpp's best n-gram configuration on set A (decode tok/s, tune_*.jsonl), then
# Carthage (plain / lookup / suffix16) and llama.cpp (none + every per-class best) on held-out set B, 3 timed passes.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
R=research/x5/results/s0a
lock() { for _ in $(seq 240); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?
  case "$o" in *"GPU BUSY"*) sleep 30;; *) echo "$o" | grep -v -E "^POWER|hwtune" | tail -40; return $rc;; esac; done; }
for m in q15:1.5b q3b:3b; do
  t=${m%%:*}; s=${m##*:}
  mapfile -t CFGS < <(python3 - "$R/tune_${t}.jsonl" research/x5/s0a_run.sh <<'PY'
import json, re, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if '"llamacpp"' in l]
args = dict(re.findall(r'"([\w-]+)=([^"]*)"', open(sys.argv[2]).read()))
best = {}
for r in rows:
    if r["config"] != "none" and r["decode_tok_s"] > best.get(r["cls"], ("", 0))[1]:
        best[r["cls"]] = (r["config"], r["decode_tok_s"])
for c in ["none"] + sorted({b[0] for b in best.values()}):
    print(f"{c}={args[c]}")
print("# best per class on A: " + json.dumps(best), file=sys.stderr)
PY
)
  B=research/x5/results/b1_traces_${t}_B.json
  lock python3 research/x5/s0a_bench.py carthage $B $R/report_${t}.jsonl 3
  lock python3 research/x5/s0a_bench.py llamacpp $B $R/report_${t}.jsonl 3 \
    /models/carthage-archive/gguf/qwen2.5-${s}-instruct-q4_k_m.gguf "${CFGS[@]}"
done
echo "stage 2 done"
