#!/bin/bash
# N5 queue 03 (2026-11-03): N5-Q, the quality model's GPU inputs. (1) calibration H at every linear input (fp16
# reference, 32 x 512 tokens of the source corpus, disjoint from the WikiText-2 scoring items); (2) the reference ppl
# (every weight type fp16, int8 activations kept); (3) for each of the 17 Qwen3-0.6B artifacts cbin_sim emulates: weight
# errors, cbin_sim ppl on data/q1-wt2-256x256.llscore, greedy flips (64 items); (4) fit on the Q1-budget artifact and the
# out-of-sample validation table.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/n5/results/gpu_queue.log; R=research/n5/results/quality; mkdir -p $R
L="python3 tools/measuring_lock.py run --"; ITEMS=data/q1-wt2-256x256.llscore
FIT_ON=qwen3-0.6b-head-w4g256-v4wide13-gu128safe13
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes" >> $LOG; }
stamp "calib"
$L python3 tools/quality_model.py calib $R/calib.pt --windows 32 > $R/calib.log 2>&1; echo "   rc=$? $(tail -1 $R/calib.log)" >> $LOG
stamp "reference ppl"
$L python3 tools/cbin_sim.py ppl models/cbin/$FIT_ON.cbin $ITEMS --fp q,k,v,o,gate,up,down,head,embed > $R/ppl__ref.json 2> $R/ppl__ref.log; echo "   rc=$? $(cat $R/ppl__ref.json)" >> $LOG
for p in models/cbin/qwen3-0.6b*.cbin; do
  n=$(basename $p .cbin)
  stamp "$n"
  $L python3 tools/quality_model.py errors $p $R/calib.pt $R/errors_$n.json > $R/errors_$n.log 2>&1; echo "   errors rc=$?" >> $LOG
  $L python3 tools/cbin_sim.py ppl $p $ITEMS > $R/ppl_$n.json 2> $R/ppl_$n.log; echo "   ppl rc=$? $(cat $R/ppl_$n.json)" >> $LOG
  $L python3 tools/quality_model.py flips $p $ITEMS $R/flips_$n.json --items 64 > $R/flips_$n.log 2>&1; echo "   flips rc=$? $(tail -1 $R/flips_$n.log)" >> $LOG
done
python3 tools/quality_model.py fit $R/errors_$FIT_ON.json $R/fit.json > $R/fit.log 2>&1
python3 research/n5/quality_validate.py $R > $R/validate.txt 2>&1; cat $R/validate.txt >> $LOG
stamp "queue 03 done"
