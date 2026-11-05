#!/bin/bash
# N5 queue 28 (2026-11-06): research/n12-fusions. A15: the existing byte_identical fusions TRW1, PAIR_SILUFUSE and
# HEAD_ARGMAX, configured only for Qwen3-0.6B, on the Qwen2.5 1.5B / 3B; A17's explanation (the q / k / v kernel's SM
# balance). What changed since master (7c3d6be): tools/release_gate.py flags-equal (the shipped Qwen2.5 checks refactored
# into shipped_checks, outputs() unchanged); no engine source or build changed (the stamps; the kernels = r2's).
#  0. Preflight (queue_lib).
#  1. Release gate r2 --sanitize: the refactored gate still matches r2 (byte-identical, shipped rows).
#  2. flags-equal: the shipped Qwen2.5 rows (tfscore from 960, llscore below / from 1,024, detcheck) give the default's
#     exact digests under TRW1, PAIR_SILUFUSE, HEAD_ARGMAX and all three (byte_identical, dispatch.json).
#  3. nsys (positions 129-384: decodeprof 128 + 256 tokens, as decodebench's rows), all three on, both models: the
#     replaced kernels must be gone (proof of dispatch) and the kernel map recorded.
#  4. ncu of the q / k / v tri kernel (1.5B, plain and TRW1): SM-active max / mean (A17: H-imbalance vs H-fixed).
#  5. decodebench 128 (positions 129-384), host quiet: the default vs each flag vs all three, both models, 5 rounds.
#  6. The full suite. 7. tools/pred_check.py on q28.json.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q28; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 28 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ $st -eq 0 ] || { stamp "queue 28 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }
ALL="CARTHAGE_TRW1=1,CARTHAGE_PAIR_SILUFUSE=1,CARTHAGE_HEAD_ARGMAX=1"

preflight --models "qwen2.5-1.5b-m0 qwen2.5-3b-m0" --kernels r2

# 1-2. correctness first
step "release gate r2 --sanitize (the refactored gate, byte-identical)" release_gate.log $L timeout "$(T " --sanitize")" \
  python3 tools/release_gate.py check r2 --sanitize
idle || busy; gate "release gate"
step "flags-equal: TRW1, PAIR_SILUFUSE, HEAD_ARGMAX, all three on the shipped Qwen2.5 rows (A15)" flags_equal.log \
  $L timeout "$(T "flags-equal" --default 3600)" python3 tools/release_gate.py flags-equal --flags CARTHAGE_TRW1=1 \
  --flags CARTHAGE_PAIR_SILUFUSE=1 --flags CARTHAGE_HEAD_ARGMAX=1 --flags "$ALL"
idle || busy; gate "flags-equal"

# 3. dispatch proof and the kernel map
for m in 1.5b 3b; do
  layers=$([ $m = 1.5b ] && echo 28 || echo 36)
  for v in def all; do
    x=""; [ $v = all ] && x="CARTHAGE_TRW1=1 CARTHAGE_PAIR_SILUFUSE=1 CARTHAGE_HEAD_ARGMAX=1"
    # shellcheck disable=SC2086
    step "nsys A15 $m $v 128 256 tokens" nsys_${m}_$v.log env $x $L timeout "$(T "nsys A15" --default 900)" \
      python3 tools/profile_decode.py "$M/qwen2.5-$m-m0.cbin" --tool nsys --mode decodeprof --context 128 --iterations 256 \
      --name q28/${m}_$v
    idle || busy
    step "split $m $v" split_${m}_$v.log python3 tools/token_split.py "profiles/q28/${m}_$v" $layers
  done
  # Codex q28 #1: the replacements must be present (an empty map would pass the absence checks)
  for k in qgemv2_tri_rope_kernel qgemv2_pair_silu_quant_kernel qgemv2_head_argmax_kernel; do
    step "A15 dispatch $m: $k present" present_${m}_$k.log sh -c 'grep -c "$1" "$2"; exit 0' _ "\"$k\"" "profiles/q28/${m}_all.split.json"
  done
  for k in rope_kv_kv1_kernel silu_mul_quant_kernel argmax_partial_kernel; do  # gone under all three: 0 rows
    # grep -c exits 1 on a count of 0, the expected result: the count is the measurement (pred_check reads it)
    step "A15 dispatch $m: $k absent" absent_${m}_$k.log sh -c 'grep -c "$1" "$2"; exit 0' _ "\"$k\"" "profiles/q28/${m}_all.split.json"
  done
done

# 4. A17: the tri kernel's SM balance (1.5B), plain and under TRW1 (whose kernel is qgemv2_tri_rope_kernel)
MET="gpu__time_duration.sum,gpc__cycles_elapsed.max,sm__cycles_active.max,sm__cycles_active.avg,sm__ctas_launched.sum"
for v in plain trw1; do
  x=""; k="tri=qgemv2_tri_kernel"; [ $v = trw1 ] && { x="CARTHAGE_TRW1=1"; k="tri=qgemv2_tri_rope_kernel"; }
  # shellcheck disable=SC2086
  step "ncu A17 1.5b $v 128" ncu_tri_$v.log env $x $L timeout "$(T "ncu A17" --default 600)" \
    python3 tools/profile_decode.py "$M/qwen2.5-1.5b-m0.cbin" --tool ncu --mode decodeprof --context 128 --iterations 4 \
    --kernel "regex:qgemv2_tri" --launch-count 28 --metrics "$MET" --name q28/ncu_tri_$v
  idle || busy
  step "A17 summary $v" tri_$v.log python3 tools/ncu_metrics.py "profiles/q28/ncu_tri_$v.details.csv" --kernel "$k" \
    --metrics "$MET" --ratio imbalance=sm__cycles_active.max/sm__cycles_active.avg --out "$R/tri_$v.json"
done

# 5. end to end (host quiet: nothing else runs)
step "decodebench 128: default vs TRW1 / PAIR_SILUFUSE / HEAD_ARGMAX / all, both models, 5 rounds (A15)" decodebench_128.log \
  bench $L timeout "$(T "decodebench 128 A15" --default 3600)" python3 tools/bench_models.py "$M/qwen2.5-1.5b-m0.cbin" \
  "$M/qwen2.5-3b-m0.cbin" --mode decodebench --prompt 128 --tokens 256 --runs 5 --warmup 1 --variant def:CARTHAGE_TRW1=0 \
  --variant trw1:CARTHAGE_TRW1=1 --variant pair:CARTHAGE_PAIR_SILUFUSE=1 --variant head:CARTHAGE_HEAD_ARGMAX=1 \
  --variant "all:$ALL" --out "$R/decodebench_128.json"
grep "^paired" "$R/decodebench_128.log" | sed 's/^/   /' >> "$LOG"
idle || busy
step "E40 / E44: the report names its models and the device state" meta_check.log \
  python3 tools/bench_meta_check.py "$R/decodebench_128.json"
unset VRAM_KILL_MB

step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 28" pred_check_q28.log python3 tools/pred_check.py research/n5/predictions/q28.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q28.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 28 done (rc $st)"; exit $st
