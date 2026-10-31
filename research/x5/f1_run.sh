#!/bin/bash
# F1 GPU kill test: wait for the best-of-8 run to finish, then run f1_bench under the measuring lock.
cd "$(dirname "$0")/../.." || exit 1
while pgrep -f "^bash research/x5/bon_run.sh" >/dev/null; do sleep 60; done
B="research/x5/heretic/F1 (C1, attention first)/f1_bench"
OUT=research/x5/results/f1_bench.txt
for _ in $(seq 5000); do
    python3 tools/measuring_lock.py run -- "$B" > "$OUT" 2>&1 && break
    grep -q "F1 verdict" "$OUT" && break
    sleep 30
done
grep -q "F1 verdict" "$OUT" && echo "f1 done" || echo "FAILED f1"
