#!/bin/bash
# N5 queue 33 (2026-11-06): research/n13-lookup-policy. G157's held-out data, short by design (no suite). No engine source
# changed (the stamps; the kernels = r2's).
#  0. Preflight (queue_lib).
#  1. The held-out set (research/n5/a18/prompts_heldout.json, never used to design or tune a policy): plain greedy streams
#     on both models and the 0.5B draft's teacher-forced argmax on them (tools/spec_streams.py).
#  2. The real lookup on the held-out set (-7:0, both models, 1 warm-up + 2 timed runs, identical to plain greedy or exit
#     1): the simulator's out-of-sample check (its prediction is computed afterwards from the recorded streams, offline).
#  3. tools/pred_check.py on q33.json.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q33; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 33 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
P=research/n5/a18/prompts_heldout.json

preflight --models "qwen2.5-1.5b-m0 qwen2.5-3b-m0 qwen2.5-0.5b-rtn-w4g64" --kernels r2

for m in 1.5b 3b; do
  step "held-out streams $m" streams_$m.log $L timeout "$(T "streams" --default 900)" \
    python3 tools/spec_streams.py streams "$M/qwen2.5-$m-m0.cbin" $P "$R/streams_$m.json" --max-new 256
  idle || busy
  step "held-out draft-tf 0.5b on $m" draft_tf_$m.log $L timeout "$(T "draft-tf" --default 1800)" \
    python3 tools/spec_streams.py draft-tf "$M/qwen2.5-0.5b-rtn-w4g64.cbin" $P "$R/streams_$m.json" "$R/draft_tf_$m.json"
  idle || busy
  step "held-out lookup_bench $m -7:0" lookup_bench_$m.log $L timeout "$(T "lookup_bench $m" --default 1800)" \
    python3 tools/lookup_bench.py "$M/qwen2.5-$m-m0.cbin" $P "$R/lookup_bench_$m.json" --config=-7:0 --reps 3
  grep "^aggregate" "$R/lookup_bench_$m.log" | sed 's/^/   /' >> "$LOG"
  idle || busy
done

step "predicted vs measured: queue 33" pred_check_q33.log python3 tools/pred_check.py research/n5/predictions/q33.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q33.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 33 done (rc $st)"; exit $st
