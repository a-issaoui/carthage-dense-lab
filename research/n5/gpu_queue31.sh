#!/bin/bash
# N5 queue 31 (2026-11-06): research/n12-fusions, its one GPU queue with the suite (then the merge). Since master: the
# release_gate flags-equal mode, tools/spec_streams / spec_sim / lookup_bench, ncu_metrics --all / --total, the measured
# lookup default (A8: ngram 0, RECOMMENDED_LOOKUP -7; TRW1 not adopted: below the +1% fusion gate, A15). No engine
# source changed (the stamps; the kernels = r2's).
#  0. Preflight (queue_lib).
#  1. A19's diagnosis: ncu of one verify pass at M = 1, 2, 4, 8 rows (1.5B, context 128): per kernel instantiation and
#     in total, the time, DRAM bytes, L2 bytes, instructions, local-memory loads (spills) and registers. Case A (DRAM
#     bytes grow with M: weights reread) or Case B (flat: the per-row cost is elsewhere) decides A19's design.
#  2. specfixed on the 3B with the 0.5B draft at K = 2 / 4 / 6 (the draft's measured cost where it should pay).
#  3. The recommended lookup (-7:0) again, both models, 1 warm-up + 3 timed runs: its stability.
#  4. The full suite on the merge tree. 5. tools/pred_check.py on q31.json.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q31; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 31 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
P=research/n5/a18/prompts_a18.json

preflight --models "qwen2.5-1.5b-m0 qwen2.5-3b-m0 qwen2.5-0.5b-rtn-w4g64" --kernels r2

# 1. A19
MET="gpu__time_duration.sum,dram__bytes_read.sum,lts__t_bytes.sum,smsp__inst_executed.sum,smsp__sass_inst_executed_op_local_ld.sum"
SUM="$MET,Registers Per Thread"  # the register count is a row of ncu's basic section (--set basic), not an ncu metric
for r in 1 2 4 8; do
  step "ncu A19 1.5b verify M=$r 128" ncu_a19_m$r.log $L timeout "$(T "ncu A19" --default 1200)" \
    python3 tools/profile_decode.py "$M/qwen2.5-1.5b-m0.cbin" --tool ncu --mode vprof --rows $r --context 128 --iterations 1 \
    --launch-count 400 --metrics "$MET" --name q31/ncu_a19_m$r
  idle || busy
  step "A19 summary M=$r" a19_m$r.log python3 tools/ncu_metrics.py "profiles/q31/ncu_a19_m$r.details.csv" --all --total \
    --metrics "$SUM" --out "$R/a19_m$r.json"
done

# 2. the draft where it should pay
for k in 2 4 6; do
  step "specfixed 3b + 0.5b draft K=$k" specfixed_3b_k$k.log $L timeout "$(T "specfixed 3b" --default 1500)" \
    build/carthage-native specfixed "$M/qwen2.5-3b-m0.cbin" "$M/qwen2.5-0.5b-rtn-w4g64.cbin" $P $k 256
  idle || busy
done

# 3. the recommended lookup's stability (host quiet)
for m in 1.5b 3b; do
  step "lookup_bench $m -7:0, 3 timed runs" lookup_bench_$m.log $L timeout "$(T "lookup_bench $m" --default 1800)" \
    python3 tools/lookup_bench.py "$M/qwen2.5-$m-m0.cbin" $P "$R/lookup_bench_$m.json" --config=-7:0 --reps 4
  grep "^aggregate" "$R/lookup_bench_$m.log" | sed 's/^/   /' >> "$LOG"
  idle || busy
done
unset VRAM_KILL_MB

step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 31" pred_check_q31.log python3 tools/pred_check.py research/n5/predictions/q31.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q31.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 31 done (rc $st)"; exit $st
