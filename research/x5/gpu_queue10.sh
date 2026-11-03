#!/bin/bash
# X5 serialized GPU queue 10 (2026-11-01 morning): Track L 3 hybrid copy drafts on the 7B. Exactness (specplain with
# the hybrid on, two configs; the default-path 7B tests), then a quiet screen (self / KC3 / adaptive-15 / self over
# the 28 class prompts) and a paired A B B A confirmation of the screen winner. No source edits while it runs.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | $(sha256sum build/carthage-bpts build/libcarthage_bpts.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG
  echo "   driver/gpu: $(nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg)" >> $LOG; }
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
export CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10
for cfg in "3 0" "15 1"; do set -- $cfg
  for pr in l1_specplain_prompts l1_copy_cases; do
    stamp "specplain hybrid COPY_DRAFT=$1 ADAPT=$2 on $pr"
    CARTHAGE_COPY_DRAFT=$1 CARTHAGE_COPY_ADAPT=$2 lock build/carthage-bpts specplain models/cbin/qwen2.5-7b-bpts-gptq-had.cbin $R/$pr.json 128 3 > $R/q10_specplain_$1_$2_$pr.log 2>&1
    echo "   $(tail -1 $R/q10_specplain_$1_$2_$pr.log)" >> $LOG
  done
done
stamp "7B tests (default path)"; lock python3 -m pytest -q -p no:cacheprovider tests/test_bpts_native.py tests/test_bpts_reuse.py > $R/q10_tests.log 2>&1; echo "   rc=$? $(grep -E 'passed|failed' $R/q10_tests.log | tail -1)" >> $LOG
OUT=$R/l1_copy_bench.jsonl; rm -f $OUT
blk() { stamp "copy bench block $1 (COPY_DRAFT=$2 ADAPT=$3)"; CARTHAGE_COPY_DRAFT=$2 CARTHAGE_COPY_ADAPT=$3 lock python3 research/x5/l1_copy_bench.py $1 $OUT > /dev/null 2>&1; echo "   rc=$?" >> $LOG; }
echo "copy screen" > $MARK
blk scr_s1 0 0; blk scr_h3 3 0; blk scr_a15 15 1; blk scr_s2 0 0
best=$(python3 research/x5/l1_copy_pick.py $OUT scr_h3 scr_a15 2>> $LOG); echo "   screen winner: $best" >> $LOG
if [ "$best" != "none" ]; then
  [ "$best" = scr_h3 ] && c="3 0" || c="15 1"; set -- $c
  echo "copy confirmation" > $MARK
  blk ab_s1 0 0; blk ab_h2 $1 $2; blk ab_h3 $1 $2; blk ab_s4 0 0; blk ab_h5 $1 $2; blk ab_s6 0 0; blk ab_s7 0 0; blk ab_h8 $1 $2
  python3 research/x5/l1_copy_analyze.py $OUT ab_s1:ab_h2 ab_s4:ab_h3 ab_s6:ab_h5 ab_s7:ab_h8 > $R/l1_copy_ab.log 2>&1; cat $R/l1_copy_ab.log >> $LOG
fi
rm -f $MARK; stamp "queue 10 done"
