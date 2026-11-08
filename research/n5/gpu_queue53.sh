#!/bin/bash
# N5 queue 53 (2026-11-08): research/n29-d20-g168's gate. E76 (tools/launch_table.py's steady bound from the capture's
# own noise) and G168's first step: the short / long attention switch (1,024) becomes the engine's long_min_pos_, moved
# by CARTHAGE_LONG_MIN_POS (default unchanged, so the shipped path is the same), and its crossover is measured.
#  0. Preflight. 1. The CPU area. 2. The GPU area (fail fast): plans == the captures (q43/0.5b_r16 new), the dispatch
#  kernels; the release gate r2 --sanitize (byte-identical: the default path did not move).
#  3. G168's crossover (timed: the host stays quiet): per (model, context) one paired one-row decode, the default
#  class vs the other one (research/n5/g164_ab.py, 5 reps x 50 tokens), CARTHAGE_MAX_LEN = context + 50 + 8 as
#  decodeprof sizes it (queue 46's lines: the 0.6B below 2,048 on its FP16 cache, not KV8V auto).
#  4. EC1 (the library was rebuilt), the full suite. 5. pred_check.
# A correctness gate reads its own step's rc (ql_rc, E78).
# Invalidated by: a native source or build change (the stamps), the models, tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q53; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX \
  CARTHAGE_GEMV_PF CARTHAGE_GEMV_PF_FORCE CARTHAGE_GEMV_NC1 CARTHAGE_GEMV_NC1_PF CARTHAGE_TRI1_NC1 CARTHAGE_MAX_LEN \
  CARTHAGE_LONG_MIN_POS CARTHAGE_KV8V OMP_PLACES OMP_PROC_BIND
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 53 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 53 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }

preflight --models "qwen2.5-0.5b-rtn-w4g64 qwen3-0.6b-head-w4g256-prod-gptq qwen2.5-1.5b-m0 qwen2.5-3b-m0"

# shellcheck disable=SC2086  # QL_AREA is a list of paths
step "pytest area (CPU)" fast_tests.log timeout "$(T "pytest area (CPU)" --default 900)" python3 tools/run_suite.py \
  "$R/area_cpu" --files $QL_AREA tests/test_carthage_cost.py
gate "CPU area tests"
step "pytest GPU: plans == captures, dispatch kernels" gpu_tests.log $L timeout "$(T "pytest GPU area" --default 2400)" \
  python3 tools/run_suite.py "$R/area_gpu" --files tests/test_launch_plan.py tests/test_dispatch_kernels.py
idle || busy; gate "GPU area tests"
step "release gate r2 --sanitize (byte-identical, shipped rows, the C ABI case)" release_gate.log $L timeout \
  "$(T " --sanitize" --default 6118)" python3 tools/release_gate.py check r2 --sanitize
idle || busy; gate "release gate"

# G168: MODEL CONTEXT ARM (the other class: 4096 keeps a 1.5B / 3B row short, 128 makes a 0.6B row long)
while read -r m c arm; do
  step "G168 A/B: $m at $c, default vs CARTHAGE_LONG_MIN_POS=$arm" "ab_${m}_$c.log" env CARTHAGE_MAX_LEN=$((c + 58)) \
    $L timeout "$(T "g164 A/B 3B" --default 2400)" python3 research/n5/g164_ab.py "$M/$m.cbin" "$R/ab_${m}_$c.json" \
    --reps 5 --context "$c" --arm def: --arm "other:CARTHAGE_LONG_MIN_POS=$arm"
  idle || busy
done <<'CELLS'
qwen2.5-3b-m0 1088 4096
qwen2.5-3b-m0 1536 4096
qwen2.5-3b-m0 2048 4096
qwen2.5-3b-m0 3072 4096
qwen2.5-1.5b-m0 1088 4096
qwen2.5-1.5b-m0 1536 4096
qwen2.5-1.5b-m0 2048 4096
qwen3-0.6b-head-w4g256-prod-gptq 192 128
qwen3-0.6b-head-w4g256-prod-gptq 512 128
qwen3-0.6b-head-w4g256-prod-gptq 960 128
CELLS

step "EC1 v1 validator (the library was rebuilt)" ec1v1.log $L timeout "$(T "EC1 v1")" python3 tools/ec1v1_validate.py
idle || busy; gate "EC1"
step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 53" pred_check_q53.log python3 tools/pred_check.py research/n5/predictions/q53.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q53.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 53 done (rc $st)"; exit $st
