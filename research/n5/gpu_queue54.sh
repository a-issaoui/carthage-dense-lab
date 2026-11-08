#!/bin/bash
# N5 queue 54 (2026-11-08): research/n30-g168-d12's gate. G168 step 2 (the long attention class from a measured switch
# per GPU and shape, opt-in CARTHAGE_LONG_MIN_POS=auto until these gates pass: the 1.5B 1,515, the 3B 2,940), the
# audit's first fixes (G170 / G171 / G173 / G174 / G177), D20's M > 1 stage; D12's bandwidth scoreboard; the 0.6B's
# G168 miss traced. Fail-fast order (the user, 2026-11-08): correctness and the reassociation gates before any timed row.
#  0. Preflight. 1. The CPU area. 2. The GPU area: plans == captures, the dispatch kernels.
#  3. The release gate r2 --sanitize: the default is byte-identical (auto is opt-in), so run.py may time this build.
#  4. G168's reassociation gates, default vs auto, the 1.5B and 3B: GSM8K set C (docs/GATES.md G5) and the
#     long-context NLL scored over exactly the positions auto changes ([1,024, switch): windows ending at the switch,
#     1,515 / 2,940 tokens, the last 491 / 1,916 scored; gate_plan's 16k / 32k arms score positions auto does not touch). STOP on a failure.
#  5. Timed (the host stays quiet): G168's confirmation A/B (auto vs default) at 5 cells; D12's scoreboard through
#     bench/baselines/run.py (Carthage with auto on the 1.5B / 3B; the 3B wlong:2048 default row is the speed gate's off
#     arm); llama.cpp's reruns (the 1.5B / 3B rows below the clock rule, the missing cells) and the 0.6B anchor; the
#     0.6B's two classes under nsys at 192 / 512 / 960.
#  6. EC1 (the library was rebuilt), the full suite. 7. pred_check.
# A correctness gate reads its own step's rc (ql_rc, E78).
# Invalidated by: a native source or build change (the stamps), the models, tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q54; mkdir -p "$R" profiles/q54; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX \
  CARTHAGE_GEMV_PF CARTHAGE_GEMV_PF_FORCE CARTHAGE_GEMV_NC1 CARTHAGE_GEMV_NC1_PF CARTHAGE_TRI1_NC1 CARTHAGE_MAX_LEN \
  CARTHAGE_LONG_MIN_POS CARTHAGE_KV8V CARTHAGE_ROPE_TABLE OMP_PLACES OMP_PROC_BIND
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 54 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 54 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }

preflight --models "qwen2.5-0.5b-rtn-w4g64 qwen3-0.6b-head-w4g256-prod-gptq qwen2.5-1.5b-m0 qwen2.5-3b-m0"

# shellcheck disable=SC2086  # QL_AREA is a list of paths
step "pytest area (CPU)" fast_tests.log timeout "$(T "pytest area (CPU)" --default 900)" python3 tools/run_suite.py \
  "$R/area_cpu" --files $QL_AREA tests/test_carthage_cost.py tests/test_roofline.py tests/test_reference_sampler.py \
  tests/test_launch_table.py
gate "CPU area tests"
step "pytest GPU: plans == captures, dispatch kernels" gpu_tests.log $L timeout "$(T "pytest GPU area" --default 2400)" \
  python3 tools/run_suite.py "$R/area_gpu" --files tests/test_launch_plan.py tests/test_dispatch_kernels.py
idle || busy; gate "GPU area tests"
step "release gate r2 --sanitize (byte-identical, shipped rows, the C ABI case)" release_gate.log $L timeout \
  "$(T " --sanitize" --default 6118)" python3 tools/release_gate.py check r2 --sanitize
idle || busy; gate "release gate"

# G168's reassociation gates: GSM8K set C, then the NLL over the changed positions
for m in 1.5b 3b; do
  step "gsm8k C $m default" "gsm8k_${m}_def.log" $L timeout 14400 python3 tools/gsm8k_eval.py run "q54_${m}_def" \
    "$M/qwen2.5-$m-m0.cbin" C
  gate "gsm8k C $m default"
  step "gsm8k C $m auto" "gsm8k_${m}_auto.log" env CARTHAGE_LONG_MIN_POS=auto $L timeout 14400 python3 \
    tools/gsm8k_eval.py run "q54_${m}_auto" "$M/qwen2.5-$m-m0.cbin" C
  gate "gsm8k C $m auto"
  python3 tools/gsm8k_eval.py delta "q54_${m}_def" "q54_${m}_auto" C > "$R/gsm8k_${m}_delta.log" 2>&1
  echo "   $(tail -1 "$R/gsm8k_${m}_delta.log" | cut -c1-200)" >> "$LOG"
  # docs/GATES.md G5 at once, not at pred_check (Codex q54 r1 #1): point >= -3.0 and the CI's lower end >= -5.0
  step "gsm8k gate $m (G5)" "gsm8k_${m}_gate.log" python3 -c 'import re, sys
t = open(sys.argv[1]).read(); p = float(re.search(r"= ([+-]?[0-9.]+) pts", t)[1]); lo = float(re.search(r"CI \[([+-]?[0-9.]+),", t)[1])
print(p, lo); sys.exit(0 if p >= -3.0 and lo >= -5.0 else 1)' "$R/gsm8k_${m}_delta.log"
  gate "gsm8k gate $m"
  # the window ends at the model's auto switch, so only the changed positions [1,024, switch) are scored (Codex q54 r1 #2)
  w=$([ $m = 1.5b ] && echo 1515 || echo 2940); n=$((w - 1024))
  for v in def auto; do
    e=(); [ $v = auto ] && e=(--env CARTHAGE_LONG_MIN_POS=auto)
    step "long_nll $m $w scored from 1,024, $v" "long_nll_${m}_$v.log" $L timeout 7200 python3 research/n1/long_nll.py \
      "$R/long_nll_${m}_$v.json" "$M/qwen2.5-$m-m0.cbin" "$PWD/models/hf/Qwen2.5-${m^^}-Instruct" "$w" "$n" 6 "${e[@]}"
    gate "long_nll $m $v"
  done
  python3 research/n1/long_nll.py --delta "$R/long_nll_${m}_def.json" "$R/long_nll_${m}_auto.json" \
    > "$R/long_nll_${m}_delta.log" 2>&1
  grep -E "^(wt2|src):" "$R/long_nll_${m}_delta.log" | sed "s/^/   $m /" >> "$LOG"
done
idle || busy

# timed rows from here: G168's confirmation A/B (auto / default), MAX_LEN as decodeprof sizes it
while read -r m c; do
  step "G168 confirm: $m at $c, auto vs default" "ab_${m}_$c.log" env CARTHAGE_MAX_LEN=$((c + 58)) $L timeout \
    "$(T "g164 A/B 3B" --default 2400)" python3 research/n5/g164_ab.py "$M/$m.cbin" "$R/ab_${m}_$c.json" --reps 5 \
    --context "$c" --arm def: --arm auto:CARTHAGE_LONG_MIN_POS=auto
  idle || busy
done <<'CELLS'
qwen2.5-1.5b-m0 1088
qwen2.5-1.5b-m0 1472
qwen2.5-3b-m0 1088
qwen2.5-3b-m0 2048
qwen2.5-3b-m0 2816
CELLS

# D12's scoreboard (bench/baselines/run.py: both engines end to end, gpu.csv per run); ENGINE CELL WORKLOAD TAG ENV
board() { local eng=$1 cell=$2 wl=$3 tag=$4 cfg=$5
  step "D12 $eng $wl $tag" "d12_${eng}_${wl/:/}_$tag.log" timeout "$(T "D12 run" --default 3600)" bash -c 'cd bench/baselines && for i in $(seq 120); do
    o=$(python3 run.py "$@" 3 2>&1); rc=$?; case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; exit $rc;; esac
    done; exit 1' _ "$eng" "$cell" "$wl" "${tag}_${wl/:/}" "$cfg"
  idle || busy
}
R15='{"env": {"CARTHAGE_ROPE_TABLE": "'$M'/qwen2.5-1.5b-m0.rope32768.bin", "CARTHAGE_LONG_MIN_POS": "auto"}, "max_len": 32256}'
R3='{"env": {"CARTHAGE_ROPE_TABLE": "'$M'/qwen2.5-3b-m0.rope32768.bin", "CARTHAGE_LONG_MIN_POS": "auto"}, "max_len": 32256}'
AUTO='{"env": {"CARTHAGE_LONG_MIN_POS": "auto"}}'
board llamacpp-q4km qwen3-0.6b w1 q54_anchor '{}'
for w in w128 w1 wlong:2048 wlong:4096; do board carthage qwen3-0.6b "$w" q54_def '{}'; done
for m in 1.5b 3b; do
  for w in w128 w1 wlong:2048 wlong:4096; do
    board "carthage-m0-q25-$m" "qwen2.5-$m" "$w" q54_auto "$AUTO"
    board "llamacpp-q4km-q25-$m" "qwen2.5-$m" "$w" q54 '{}'
  done
done
board carthage-m0-q25-3b qwen2.5-3b wlong:2048 q54_def '{}'
board carthage-m0-q25-1.5b qwen2.5-1.5b wlong:32000 q54_auto "$R15"
board carthage-m0-q25-3b qwen2.5-3b wlong:32000 q54_auto "$R3"

# the 0.6B's G168 miss: both classes under nsys (decodeprof) at 192 / 512 / 960
for c in 192 512 960; do
  for v in def long; do
    e=(); [ $v = long ] && e=(CARTHAGE_LONG_MIN_POS=128)
    step "0.6B trace $c $v" "trace_06_${c}_$v.log" env "${e[@]}" $L timeout "$(T "profile decode" --default 1800)" \
      python3 tools/profile_decode.py "$M/qwen3-0.6b-head-w4g256-prod-gptq.cbin" --tool nsys --mode decodeprof \
      --context "$c" --iterations 64 --name "q54/06_${c}_$v"
    idle || busy
  done
done

step "EC1 v1 validator (the library was rebuilt)" ec1v1.log $L timeout "$(T "EC1 v1")" python3 tools/ec1v1_validate.py
idle || busy; gate "EC1"
step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 54" pred_check_q54.log python3 tools/pred_check.py research/n5/predictions/q54.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q54.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 54 done (rc $st)"; exit $st
