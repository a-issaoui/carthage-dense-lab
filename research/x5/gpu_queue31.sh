#!/bin/bash
# X5 serialized queue 31 (2026-11-01): PA-R16 screen: 7B prefill at 1,900 / 3,900 tokens (4096 / LO 120) with PA1
# tiles of 8 / 16 / 16 / 8 rows (long_ctx.py, copy drafts off), and the 7 + long prefill-logit dumps bit-compared.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) + PA-R16 | $(sha256sum build/libcarthage_bpts.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
export CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10
echo "PA-R16" > $MARK
for r in 8 16 16 8; do
  stamp "PA rows $r prefill timing"; CARTHAGE_PA_ROWS=$r LONG_LENGTHS=1900,3900 python3 tools/measuring_lock.py run -- python3 research/x5/long_ctx.py $R/pa_rows_$r\_$(date +%s).jsonl carthage:4096:120 > /dev/null 2>&1; echo "   rc=$?" >> $LOG
done
for r in 8 16; do CARTHAGE_PA_ROWS=$r python3 tools/measuring_lock.py run -- python3 research/x5/pf_dump.py $R/pf_pa$r.npz > $R/pf_pa$r.log 2>&1; echo "   pf dump rows $r rc=$? $(tail -1 $R/pf_pa$r.log | cut -c1-120)" >> $LOG; done
python3 -c "
import numpy as np; a = np.load('$R/pf_pa8.npz'); b = np.load('$R/pf_pa16.npz')
bad = [k for k in a.files if not np.array_equal(a[k], b[k])]
print('    pf dumps PA rows 16 vs 8:', 'IDENTICAL' if not bad else 'DIFFER ' + str(bad))
" >> $LOG 2>&1
python3 -c "
import json, glob
for f in sorted(glob.glob('$R/pa_rows_*.jsonl')):
    for l in open(f):
        d = json.loads(l); print('    %s prompt %d prefill %.2f s decode %.2f' % (f.split('/')[-1], d['prompt'], d['prefill_s'], d['decode_tok_s']))
" >> $LOG 2>&1
rm -f $MARK; stamp "queue 31 done"
