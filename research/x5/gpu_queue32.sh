#!/bin/bash
# X5 serialized queue 32 (2026-11-01): BT-PCIe screen: the PCIe tier (CARTHAGE_STREAM_LAYERS) in batched passes
# (carthage-bpts multi, K0, 8 and 16 users, every user's tokens checked vs solo on the same config); layers 0/2/4/6
# in order A B C D D C B A. Kill gate: < +10% aggregate at 8 users.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | build/carthage-bpts=$(sha256sum build/carthage-bpts | cut -c1-12)" >> $LOG; }
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
export CARTHAGE_LO_CACHE_MB=240 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10
echo "BT-PCIe" > $MARK
OUT=$R/btpcie.jsonl; rm -f $OUT
for u in 8 16; do for s in 0 2 4 6 6 4 2 0; do
  stamp "multi users=$u K=0 stream=$s"; CARTHAGE_STREAM_LAYERS=$s lock build/carthage-bpts multi models/cbin/qwen2.5-7b-bpts-gptq-had.cbin $R/batch_prompts.json $u 0 128 1 > $R/btpcie_u$u\_s$s.log 2>&1; echo "   rc=$?" >> $LOG
  grep '^{' $R/btpcie_u$u\_s$s.log | tail -1 | python3 -c "import json,sys; d=json.loads(sys.stdin.read()); d['stream']=$s; print(json.dumps(d))" >> $OUT
  grep '^{' $R/btpcie_u$u\_s$s.log | tail -1 | python3 -c "import json,sys; d=json.loads(sys.stdin.read()); print('   agg %.2f tok/s, verify %.1f ms/round, exact %s' % (d['aggregate_tok_s'], d['verify_ms_per_round'], d['exact']))" >> $LOG 2>&1
done; done
rm -f $MARK; stamp "queue 32 done"
