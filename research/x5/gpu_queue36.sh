#!/bin/bash
# X5 serialized queue 36 (2026-11-01): PA-R4 screen: 7B prefill at 1,900 / 3,900 tokens with PA1 tiles of 8 / 4 / 4 / 8
# rows (kill gate: >= 5% faster prefill at 3,900 and identical prefill dumps).
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) + PA-R4 | $(sha256sum build/libcarthage_bpts.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
export CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10
echo "PA-R4" > $MARK
for r in 8 4 4 8; do stamp "PA rows $r"; CARTHAGE_PA_ROWS=$r LONG_LENGTHS=1900,3900 python3 tools/measuring_lock.py run -- python3 research/x5/long_ctx.py $R/pa4_rows_$r\_$(date +%s).jsonl carthage:4096:120 > /dev/null 2>&1; echo "   rc=$?" >> $LOG; done
CARTHAGE_PA_ROWS=4 python3 tools/measuring_lock.py run -- python3 research/x5/pf_dump.py $R/pf_pa4.npz $R/pf_pa8.npz > $R/pf_pa4.log 2>&1; echo "   pf dump rows 4 vs 8: $(tail -1 $R/pf_pa4.log)" >> $LOG
python3 -c "
import json, glob
for f in sorted(glob.glob('$R/pa4_rows_*.jsonl')):
    for l in open(f):
        d = json.loads(l); print('    %s prompt %d prefill %.2f s' % (f.split('/')[-1], d['prompt'], d['prefill_s']))
" >> $LOG 2>&1
rm -f $MARK; stamp "queue 36 done"
