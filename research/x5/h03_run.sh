#!/bin/bash
# X5 H03 gate, speed half: turn-N TTFT with idle-time re-prefill (h03) vs today's reuse (warm) vs none (cold), 1.5B / 3B
cd "$(dirname "$0")/../.." || exit 1
for t in q15 q3b; do
  rm -f research/x5/results/h03/ttft_${t}.jsonl
  python3 tools/measuring_lock.py run -- python3 research/x5/s0c_bench.py carthage research/x5/results/b1_traces_${t}.json \
    research/x5/results/h03/ttft_${t}.jsonl || { echo "FAILED $t"; exit 1; }
done
echo "h03 done"
