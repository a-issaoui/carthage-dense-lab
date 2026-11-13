#!/usr/bin/env bash
# N5 G274 capability: the interleaved TTFT A/B, pa1 vs pa2, at 3,952 prompt tokens (tools/tier1.py's ab stage times
# carthage-native decodeprof only: FIXES G308). Queue 63's Q6 harness and config (q63_session.py, Q0a's LO 0 config,
# K3, max_len 10,240, the rope10240 sidecar); ROUNDS rounds, the arm order alternating (pa1 pa2, pa2 pa1, ...).
# Prediction [calc] (G284's KV8V proxy): 16.0 -> ~11.7 s, accept within 15%.
# Run from the repository root under the lock: python3 tools/measuring_lock.py run -- bash research/n5/results/g274/ttft_ab.sh
set -euo pipefail
R=research/n5/results/g274/ttft_ab; mkdir -p "$R"
ROUNDS=${ROUNDS:-5}
ROPE=models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.rope10240.bin
for r in $(seq 1 "$ROUNDS"); do
  if [ $((r % 2)) -eq 1 ]; then order="pa1 pa2"; else order="pa2 pa1"; fi
  for a in $order; do
    echo "$(date -u +%FT%TZ) round $r $a load $(cut -d' ' -f1-3 /proc/loadavg)"
    env CARTHAGE_LO_CACHE_MB=0 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10 \
      CARTHAGE_ROPE_TABLE=$ROPE CARTHAGE_BPTS_PREFILL_ATTN=$a \
      python3 research/n5/results/g208/q63/q63_session.py build/carthage-bpts 3 10240 "$R/${a}_r$r.json" \
      --sample-ms 100 3952:32 > "$R/${a}_r$r.log" 2>&1
  done
done
python3 - "$R" "$ROUNDS" <<'EOF'
import json, statistics, sys
R, n = sys.argv[1], int(sys.argv[2])  # exactly this run's rounds 1..ROUNDS: a stale r6.. from a longer run never enters
t = {a: [json.load(open(f"{R}/{a}_r{r}.json"))["cases"][0]["ttft_s"] for r in range(1, n + 1)] for a in ("pa1", "pa2")}
m = {a: statistics.median(v) for a, v in t.items()}
v = {"ttft_s": t, "median_s": m, "ratio": m["pa2"] / m["pa1"], "predicted_pa2_s": 11.7,
     "pa2_vs_prediction": m["pa2"] / 11.7 - 1}
json.dump(v, open(f"{R}/verdict.json", "w"), indent=1)
print(json.dumps(v))
EOF
