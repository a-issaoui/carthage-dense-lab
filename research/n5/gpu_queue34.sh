#!/bin/bash
# N5 queue 34 (2026-11-06): research/n13-lookup-policy. G157: the engine's own lookup-then-draft hybrid (carthage-native
# draftspec: lookup when the last 3-gram recurs, else the 0.5B draft with adaptive K and its cost gate), measured on the
# development and held-out sets, to validate the simulator's draft side. Short (no suite). No engine source changed.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q34; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 34 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }

preflight --models "qwen2.5-1.5b-m0 qwen2.5-3b-m0 qwen2.5-0.5b-rtn-w4g64" --kernels r2

for set in a18 heldout; do
  for m in 3b 1.5b; do
    [ $m = 1.5b ] && [ $set = a18 ] && continue  # the 1.5B development set is not needed (the draft does not pay there)
    step "draftspec $m $set kmax 7 lookup on" draftspec_${m}_$set.log $L timeout "$(T "draftspec $m" --default 1800)" \
      build/carthage-native draftspec "$M/qwen2.5-$m-m0.cbin" "$M/qwen2.5-0.5b-rtn-w4g64.cbin" \
      research/n5/a18/prompts_$set.json 7 1 256
    tail -1 "$R/draftspec_${m}_$set.log" | cut -c1-200 | sed 's/^/   /' >> "$LOG"
    idle || busy
  done
done
step "predicted vs measured: queue 34" pred_check_q34.log python3 tools/pred_check.py research/n5/predictions/q34.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q34.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 34 done (rc $st)"; exit $st
