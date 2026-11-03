#!/bin/bash
# X5 serialized queue 33 (2026-11-01): BT-PCIe screen part 2: streamed layers 0 / 6 / 8 / 10 / 14 (A B C D E E D C B A)
# at 8 users, then 0 / 10 / 14 at 16 users; carthage-bpts multi, K0, exactness checked per user.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | build/carthage-bpts=$(sha256sum build/carthage-bpts | cut -c1-12)" >> $LOG; }
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
export CARTHAGE_LO_CACHE_MB=240 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10
echo "BT-PCIe 2" > $MARK
OUT=$R/btpcie2.jsonl; rm -f $OUT
run() { stamp "multi users=$1 K=0 stream=$2"; CARTHAGE_STREAM_LAYERS=$2 lock build/carthage-bpts multi models/cbin/qwen2.5-7b-bpts-gptq-had.cbin $R/batch_prompts.json $1 0 128 1 > $R/btpcie2_u$1_s$2.log 2>&1; echo "   rc=$?" >> $LOG
  grep '^{' $R/btpcie2_u$1_s$2.log | tail -1 | python3 -c "import json,sys; d=json.loads(sys.stdin.read()); d['stream']=$2; print(json.dumps(d))" >> $OUT; grep -i "streamed" $R/btpcie2_u$1_s$2.log | head -1 | sed 's/^/   /' >> $LOG; }
for s in 0 6 8 10 14 14 10 8 6 0; do run 8 $s; done
for s in 0 10 14 14 10 0; do run 16 $s; done
rm -f $MARK; stamp "queue 33 done"
