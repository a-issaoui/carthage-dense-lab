#!/bin/bash
# X5 serialized GPU queue 13 (2026-11-01): TL4 length-tiered copy drafts on the 7B (KC3, and up to LONG_K tokens when
# the matched suffix is >= LONG_MIN). Exactness (specplain, both TL4 configs, both prompt sets), a quiet screen
# (KC3 / L12K7 / L16K15 / KC3) and a paired A B B A confirmation of the winner vs KC3. Pre-registered gate (vs KC3):
# code edit >= x1.05 and no class < x0.99 (median over 4 block pairs), tokens == recorded greedy. No source edits.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | $(sha256sum build/carthage-bpts build/libcarthage_bpts.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG
  echo "   driver/gpu: $(nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg)" >> $LOG; }
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
export CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10 CARTHAGE_COPY_DRAFT=3
for cfg in "7 12" "15 16"; do set -- $cfg
  for pr in l1_copy_cases l1_specplain_prompts; do
    stamp "specplain TL4 LONG_K=$1 LONG_MIN=$2 on $pr"
    CARTHAGE_COPY_LONG_K=$1 CARTHAGE_COPY_LONG_MIN=$2 lock build/carthage-bpts specplain models/cbin/qwen2.5-7b-bpts-gptq-had.cbin $R/$pr.json 128 3 > $R/q13_specplain_$1_$2_$pr.log 2>&1
    echo "   $(tail -1 $R/q13_specplain_$1_$2_$pr.log)" >> $LOG
  done
done
OUT=$R/tl4_bench.jsonl; rm -f $OUT
blk() { stamp "TL4 bench block $1 (LONG_K=$2 LONG_MIN=$3)"; CARTHAGE_COPY_LONG_K=$2 CARTHAGE_COPY_LONG_MIN=$3 lock python3 research/x5/l1_copy_bench.py $1 $OUT > /dev/null 2>&1; echo "   rc=$?" >> $LOG; }
echo "TL4 screen" > $MARK
blk scr_s1 0 16; blk scr_l12 7 12; blk scr_l16 15 16; blk scr_s2 0 16
best=$(python3 research/x5/l1_copy_pick.py $OUT scr_l12 scr_l16 2>> $LOG); echo "   screen winner: $best" >> $LOG
if [ "$best" != "none" ]; then
  [ "$best" = scr_l12 ] && c="7 12" || c="15 16"; set -- $c
  echo "TL4 confirmation" > $MARK
  blk ab_s1 0 16; blk ab_h2 $1 $2; blk ab_h3 $1 $2; blk ab_s4 0 16; blk ab_h5 $1 $2; blk ab_s6 0 16; blk ab_s7 0 16; blk ab_h8 $1 $2
  python3 research/x5/l1_copy_analyze.py --gate=1.05,0.99 $OUT ab_s1:ab_h2 ab_s4:ab_h3 ab_s6:ab_h5 ab_s7:ab_h8 > $R/tl4_ab.log 2>&1; cat $R/tl4_ab.log >> $LOG
fi
rm -f $MARK; stamp "queue 13 done"
