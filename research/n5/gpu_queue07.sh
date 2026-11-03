#!/bin/bash
# N5 queue 07 (2026-11-03): the one validation outlier, qwen3-0.6b-gptq-w4 (predicted 53.5, measured 99.2 mnats), is
# the only artifact without the Hadamard rotation. Hypothesis: its "measured" cost used the rotated reference, so it
# includes the extra int8-activation loss of the unrotated model, which the weight-error predictor does not model.
# Test: its own reference (every weight type fp16, int8 activations kept, no rotation). Prediction [calc]: ppl ~21.95
# (vs 20.97 rotated), so its weight cost is ~53 mnats, within 15% of the prediction.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/n5/results/gpu_queue.log; R=research/n5/results/quality; ITEMS=data/q1-wt2-256x256.llscore
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes" >> $LOG; }
stamp "reference ppl, unrotated (qwen3-0.6b-gptq-w4)"
python3 tools/measuring_lock.py run -- python3 tools/cbin_sim.py ppl models/cbin/qwen3-0.6b-gptq-w4.cbin $ITEMS --fp q,k,v,o,gate,up,down,head,embed > $R/ppl__ref_nohad.json 2> $R/ppl__ref_nohad.log; echo "   rc=$? $(cat $R/ppl__ref_nohad.json)" >> $LOG
python3 research/n5/quality_validate.py $R > $R/validate2.txt 2>&1; cat $R/validate2.txt >> $LOG
stamp "queue 07 done"
