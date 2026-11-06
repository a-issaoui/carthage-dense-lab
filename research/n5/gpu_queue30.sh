#!/bin/bash
# N5 queue 30 (2026-11-06): research/n12-fusions. Confirm the offline study's shippable lookup setting on the real engine
# (C ABI), short by design (no suite: the branch's one suite runs at its end). No engine source changed (the stamps).
#  0. Preflight (queue_lib).
#  1. tools/lookup_bench.py, both models, 10 prompts: plain vs S6 (-8:3), K <= 7 (-7:3), the longest repeat with K <= 7
#     (-7:0) and with K <= 8 (-8:0); every run identical to plain greedy (exit 1 otherwise); 1 warm-up + 1 timed run
#     (the CLI's repeats agree within 0.02x: queue 29 / S6).
#  2. carthage-native specfixed (the 0.5B draft at fixed K = 2 / 4 on the 1.5B): the draft's real cost per pass incl.
#     its catch-up, and the acceptance histogram (replaces G157b's catch-up estimate).
#  3. tools/pred_check.py on q30.json.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q30; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 30 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
P=research/n5/a18/prompts_a18.json

preflight --models "qwen2.5-1.5b-m0 qwen2.5-3b-m0 qwen2.5-0.5b-rtn-w4g64" --kernels r2

for m in 1.5b 3b; do
  step "lookup_bench $m: plain, -8:3, -7:3, -7:0, -8:0 (10 prompts)" lookup_bench_$m.log \
    $L timeout "$(T "lookup_bench $m" --default 1800)" python3 tools/lookup_bench.py "$M/qwen2.5-$m-m0.cbin" $P \
    "$R/lookup_bench_$m.json" --config=-8:3 --config=-7:3 --config=-7:0 --config=-8:0 --reps 2
  grep "^aggregate" "$R/lookup_bench_$m.log" | sed 's/^/   /' >> "$LOG"
  idle || busy
done
for k in 2 4; do
  step "specfixed 1.5b + 0.5b draft K=$k" specfixed_k$k.log $L timeout "$(T "specfixed" --default 900)" \
    build/carthage-native specfixed "$M/qwen2.5-1.5b-m0.cbin" "$M/qwen2.5-0.5b-rtn-w4g64.cbin" $P $k 256
  idle || busy
done

step "predicted vs measured: queue 30" pred_check_q30.log python3 tools/pred_check.py research/n5/predictions/q30.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q30.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 30 done (rc $st)"; exit $st
