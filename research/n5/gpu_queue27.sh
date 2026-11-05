#!/bin/bash
# N5 queue 27 (2026-11-05): research/n11-e47. D18d's open question and the merge suite. What changed since queue 26's
# tree (4d1d616 + docs): tools/step_timeout.py (E47), tools/profile_decode.py --exe, tools/pred_check.py json_diff; no
# engine source or build changed (the stamps), so queue 26's release gate stands.
#  0. Preflight (queue_lib) + the probe binary is not older than its sources.
#  1. D18d: is GB 1's end-to-end cost outside the DT1 blocks? nsys of one decode token stream at 128 (64 tokens), 1.5B,
#     the table vs GB 1, in the shipped build and in the probe build; tools/token_split.py gives the DT1 kernel's
#     in-graph time per token. Queue 26's probe saw GB 1 widen the blocks' span by only ~0.35 us per layer while the
#     shipped kernel costs ~2.75 us more per layer. H-outside: the probe build's DT1 kernel also costs >= 2 us more per
#     layer at GB 1 (the cost lies between launch and the first block, or after the last); H-perturb: <= 1 us (the
#     probe's barrier / atomics hide it).
#  2. The full suite on the merge tree. 3. tools/pred_check.py on q27.json.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q27; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_DT1_PROBE_OUT
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 27 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }

preflight --models "qwen2.5-1.5b-m0" --kernels r2
dry=$(make -n build/carthage-native-probe 2>&1) || ql_refuse "make -n build/carthage-native-probe failed (staleness unknown)"
! grep -q "native/carthage_native.cpp" <<< "$dry" || ql_refuse "build/carthage-native-probe is older than its sources"

# 1. D18d: shipped and probe builds, the table and GB 1 (the probe writes its timeline into the results, never the tree)
for b in ship probe; do
  exe=build/carthage-native; [ $b = probe ] && exe=build/carthage-native-probe
  for g in table 1; do
    gv=""; [ "$g" = table ] || gv=$g
    step "nsys D18d 1.5b $b GB $g 128" nsys_${b}_gb$g.log env CARTHAGE_DT1F_GB=$gv CARTHAGE_DT1_PROBE_OUT="$R/probe_${b}_gb$g.csv" \
      $L timeout "$(T "nsys D18d 1.5b" --default 900)" python3 tools/profile_decode.py "$M/qwen2.5-1.5b-m0.cbin" --tool nsys \
      --mode decodeprof --context 128 --iterations 64 --exe $exe --name q27/1.5b_${b}_gb$g
    idle || busy
    step "split 1.5b $b GB $g" split_${b}_gb$g.log python3 tools/token_split.py "profiles/q27/1.5b_${b}_gb$g" 28
    grep -o '"decode_tiled_quant_kernel": {"ms_per_token": [0-9.]*' "profiles/q27/1.5b_${b}_gb$g.split.json" | sed 's/^/   /' >> "$LOG"
  done
done

step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 27" pred_check_q27.log python3 tools/pred_check.py research/n5/predictions/q27.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q27.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 27 done (rc $st)"; exit $st
