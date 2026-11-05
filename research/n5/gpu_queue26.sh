#!/bin/bash
# N5 queue 26 (2026-11-05): research/n10-d18d-probe. D18d: why 12 working blocks (GB 1) are slower in the graph than the
# table's 6 (1.5B) / 4 (3B) at 128. What changed since r2: a probe macro in kernels/carthage_decode_tiled.cu and a
# decodeprof hook in native/carthage_native.cpp, both under #ifdef CARTHAGE_DT1_PROBE (the shipped kernels' SASS is r2's:
# release_gate kernels r2 MATCH), the probe build target, tools/dt1_probe_report.py. The shipped binaries were rebuilt
# (line tables moved), so the release gate and EC1 run again. Fail fast:
#  0. Preflight (queue_lib) + the probe binary is not older than its sources.
#  1. The DT1 area tests and build/test_dt1_ref (the DT1 tier test). 2. Release gate r2 --sanitize. 3. EC1 v1. Each
#     stops the queue on a failure (no measurement on a tree that fails a gate).
#  4. D18d's timeline (probe build, warm, in the graph, 32 tokens at 128): 1.5B the table (GB 2) and GB 1; 3B the table
#     (GB 4), GB 2 and GB 1; tools/dt1_probe_report.py per run. H-wave: the 3B at GB 1 (16 working blocks, one block per
#     SM) runs a second wave; the 1.5B at GB 1 (12) does not. H-fixed: a working block at GB 1 lasts >= 0.8 of one at
#     the table's GB (the tile loop's latency does not shrink with fewer heads).
#  5. End to end (host quiet, the shipped build): decodebench 128, the table vs GB 1, both models, 5 paired rounds.
#  6. The full suite on the merge tree. 7. tools/pred_check.py on q26.json.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q26; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_DT1_PROBE_OUT
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 26 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ $st -eq 0 ] || { stamp "queue 26 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }  # Codex q26 #1

preflight --models "qwen2.5-1.5b-m0 qwen2.5-3b-m0" --kernels r2
dry=$(make -n build/carthage-native-probe 2>&1) || ql_refuse "make -n build/carthage-native-probe failed (staleness unknown)"
! grep -q "native/carthage_native.cpp" <<< "$dry" || ql_refuse "build/carthage-native-probe is older than its sources"

# 1-3. correctness first
AREA="tests/test_native_dense.py::test_dt1f_heads_per_block_changes_no_token_and_refuses_what_cannot_act
  tests/test_dispatch_table.py tests/test_dispatch_kernels.py tests/test_dt1_probe_report.py tests/test_release_gate.py"
# shellcheck disable=SC2086
step "pytest area: DT1 GB knob, dispatch, probe report, release_gate" fast_tests.log $L timeout "$(T "pytest area: D18d" --default 1800)" \
  python3 -m pytest -q -p no:cacheprovider $AREA
idle || busy; gate "area tests"
step "test_dt1_ref (DT1 vs the fp64 reference, every GB)" test_dt1_ref.log $L timeout "$(T "test_dt1_ref" --default 1800)" ./build/test_dt1_ref
idle || busy; gate "test_dt1_ref"
step "release gate r2 --sanitize (byte-identical, shipped rows)" release_gate.log $L timeout "$(T " --sanitize")" \
  python3 tools/release_gate.py check r2 --sanitize
idle || busy; gate "release gate"
step "EC1 v1 validator (the library was rebuilt)" ec1v1.log $L timeout "$(T "EC1 v1")" python3 tools/ec1v1_validate.py
idle || busy; gate "EC1"

# 4. D18d's timeline
gbs() { [ "$1" = 1.5b ] && echo "table 1" || echo "table 2 1"; }
for m in 1.5b 3b; do
  for g in $(gbs $m); do
    gv=""; [ "$g" = table ] || gv=$g
    step "D18d probe $m GB $g 128" probe_${m}_gb$g.log env CARTHAGE_DT1F_GB=$gv CARTHAGE_DT1_PROBE_OUT="$R/probe_${m}_gb$g.csv" \
      $L timeout "$(T "D18d probe" --default 600)" ./build/carthage-native-probe decodeprof "$M/qwen2.5-$m-m0.cbin" 128 32
    idle || busy
    step "D18d timeline $m GB $g" timeline_${m}_gb$g.log python3 tools/dt1_probe_report.py "$R/probe_${m}_gb$g.csv" \
      --out "$R/timeline_${m}_gb$g.json"
    cut -c1-300 "$R/timeline_${m}_gb$g.log" | sed 's/^/   /' >> "$LOG"
  done
done

# 5. end to end (host quiet: nothing else runs)
step "decodebench 128: the table vs GB 1, both models, 5 rounds (D18d)" decodebench_128.log \
  bench $L timeout "$(T "decodebench 128" --default 2400)" python3 tools/bench_models.py "$M/qwen2.5-1.5b-m0.cbin" \
  "$M/qwen2.5-3b-m0.cbin" --mode decodebench --prompt 128 --tokens 256 --runs 5 --warmup 1 --variant def:CARTHAGE_DT1F_GB= \
  --variant gb1:CARTHAGE_DT1F_GB=1 --out "$R/decodebench_128.json"
grep "^paired" "$R/decodebench_128.log" | sed 's/^/   /' >> "$LOG"
idle || busy
step "E40 / E44: the report names its models and the device state" meta_check.log \
  python3 tools/bench_meta_check.py "$R/decodebench_128.json"
unset VRAM_KILL_MB

step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 26" pred_check_q26.log python3 tools/pred_check.py research/n5/predictions/q26.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q26.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 26 done (rc $st)"; exit $st
