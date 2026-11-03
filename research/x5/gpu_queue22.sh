#!/bin/bash
# X5 serialized queue 22 (2026-11-01): 7B batching step 0 (carthage-bpts multi, exactness checked per user vs solo):
# aggregate and per-user tok/s, worst inter-token gap, over users x K. Starts after queue 21.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
until grep -q "queue 21 done" $LOG; do sleep 30; done
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | build/carthage-bpts=$(sha256sum build/carthage-bpts | cut -c1-12)" >> $LOG
  echo "   driver/gpu: $(nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg)" >> $LOG; }
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
export CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10
echo "batching step 0" > $MARK
OUT=$R/batch_step0.jsonl; rm -f $OUT
for cfg in "1 3" "2 3" "4 3" "1 1" "2 1" "4 1" "8 1" "1 0" "4 0" "8 0" "16 0"; do set -- $cfg
  stamp "multi users=$1 K=$2"; lock build/carthage-bpts multi models/cbin/qwen2.5-7b-bpts-gptq-had.cbin $R/batch_prompts.json $1 $2 128 1 > $R/batch_u$1_k$2.log 2>&1; echo "   rc=$?" >> $LOG
  grep '^{' $R/batch_u$1_k$2.log | tail -1 >> $OUT; grep '^{' $R/batch_u$1_k$2.log | tail -1 | python3 -c "import json,sys; d=json.loads(sys.stdin.read()); print('   agg %.2f tok/s, per-user %s, max gap %s ms, exact %s' % (d['aggregate_tok_s'], [u['tok_s'] for u in d['per_user']], max(u['max_gap_ms'] for u in d['per_user']), d.get('exact')))" >> $LOG 2>&1
done
rm -f $MARK; stamp "queue 22 done"
