#!/bin/bash
# X5 serialized queue 38 (2026-11-02): GER performance: carthage-bpts multi (exactness per user checked), K0 at 8 / 16
# users and K3 at 1 user; streamed layers 0 / 14 with GER (default) and 14 with CARTHAGE_GER=0 (the full W4 GEMV);
# 1 user also 6; order A B C C B A per group.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) + GER | build/carthage-bpts=$(sha256sum build/carthage-bpts | cut -c1-12)" >> $LOG; }
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
export CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10
echo "GER perf" > $MARK
OUT=$R/ger_perf.jsonl; rm -f $OUT
run() { stamp "multi users=$1 K=$2 stream=$3 ger=$4"; CARTHAGE_STREAM_LAYERS=$3 CARTHAGE_GER=$4 lock build/carthage-bpts multi models/cbin/qwen2.5-7b-bpts-gptq-had.cbin $R/batch_prompts.json $1 $2 128 1 > $R/gerp_u$1_s$3_g$4.log 2>&1; echo "   rc=$?" >> $LOG
  grep '^{' $R/gerp_u$1_s$3_g$4.log | tail -1 | python3 -c "import json,sys; d=json.loads(sys.stdin.read()); d.update(stream=$3, ger=$4); print(json.dumps(d))" >> $OUT; }
for u in 8 16; do for c in "0 1" "14 1" "14 0" "14 0" "14 1" "0 1"; do set -- $c; run $u 0 $1 $2; done; done
for c in "0 1" "6 1" "14 1" "14 1" "6 1" "0 1"; do set -- $c; run 1 3 $1 $2; done
python3 -c "
import json
from collections import defaultdict
g = defaultdict(list)
for l in open('$OUT'):
    d = json.loads(l); g[(d['users'], d['K'], d['stream'], d['ger'])].append(d)
for k, v in sorted(g.items()): print('    users %d K %d stream %d ger %d: agg %s verify ms %s exact %s' % (*k, [round(x['aggregate_tok_s'], 2) for x in v], [round(x['verify_ms_per_round'], 1) for x in v], [x['exact'] for x in v]))
" >> $LOG 2>&1
rm -f $MARK; stamp "queue 38 done"
