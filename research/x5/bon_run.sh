#!/usr/bin/env bash
# X5 idea 2, quality half: greedy vs maj@8 on GSM8K set D with Qwen2.5-3B m0, after step 0 and the Carthage 0b re-run.
cd "$(dirname "$0")/../.." || exit 1
while [ ! -f research/x5/results/chain.done ] || pgrep -f "^bash research/x5/s0b_carthage_rerun" > /dev/null; do sleep 60; done
mkdir -p research/x5/results/bon
for _ in $(seq 240); do
  o=$(python3 tools/measuring_lock.py run -- python3 research/x5/bon_gsm8k.py run models/cbin/qwen2.5-3b-m0.cbin \
      research/x5/results/bon/q3b_D.jsonl 8 0.7 0.95 2>&1); rc=$?
  case "$o" in *"GPU BUSY"*) sleep 30;; *) echo "$o" | tail -5; echo "rc $rc"; break;; esac
done
python3 research/x5/bon_gsm8k.py score research/x5/results/bon/q3b_D.jsonl
echo "bon done"
