#!/bin/bash
# N5 queue 14 (2026-11-04): merge validation of research/n6-dt1 on the exact commit, with every pending GPU question
# folded in (memory: plan runs wisely). Cheap fail-fast checks first, long runs last.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
#  0. Preflight (E11 / G39 / G40): no tracked change outside results / reports (the exact commit); every stamped
#     build/ binary matches its source; wait while a foreign GPU process runs; log the load average.
#  1. The cases that failed or are new: test_dispatch_kernels (the 7B case of queue 13, E11), the E10 / E12 / D8
#     tool tests.
#  2. D8 + D9 (FIXES): nsys decode profiles (decodeprof: decode tokens only) of the 1.5B / 3B at 8k / 16k / 32k with
#     CARTHAGE_DT1F=1 and at 32k on the default path -> per-token split (tools/token_split.py) and per-kernel spread.
#     Predictions [calc] in research/n5/predictions/q14.json (subtraction from queue 12's kernel bench and queue 13's
#     tok/s); a > 15% miss is a model bug.
#  3. Release gate r1 --sanitize (byte-identical with DT1F off), before step 2: run.py times only a gated build.
#  3b. Stage 2's prerequisite (panel review #1): the frozen speed-matrix cells (w128, w1, wlong:2048 / 4096, w2),
#      DT1F on vs off, both models; predicted ratios in q14.json.
#  4. The full suite (CLAUDE.md: on the exact tree before a merge).
#  5. EC1 v1 validator (the server was rebuilt: engine.h changed).
#  6. tools/pred_check.py on q14.json: predicted vs measured side by side (E12); a miss fails the queue.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q14; mkdir -p $R profiles/q14; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> $R/queue.out 2>&1
L="python3 tools/measuring_lock.py run --"; st=0  # st: 1 if any step failed (the exit status)
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | load $(cut -d' ' -f1-3 /proc/loadavg) | $(sha256sum build/carthage-native build/libcarthage_dense.so build/libcarthage_bpts.so build/carthage-server | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
# every result line of a step's log, not only the last (E16: a long_nll delta log holds one line per corpus)
step() { local name=$1 log=$2; shift 2; stamp "$name"; "$@" > $R/$log 2>&1; local r=$?; [ $r -eq 0 ] || st=1; echo "   rc=$r $(grep -v '^POWER' $R/$log | tail -1 | cut -c1-200)" >> $LOG; }

stamp "preflight"
dirty=$(git status --porcelain --untracked-files=no | awk '{print $NF}' | grep -v -e '^research/[^/]*/results/' -e '^reports/')
[ -z "$dirty" ] || { echo "   REFUSED: tracked changes outside results / reports: $dirty" >> $LOG; exit 1; }
for s in build/*.srcstamp; do b=${s%.srcstamp}; o=$(python3 tools/src_stamp.py check "$b" 2>&1) || { echo "   REFUSED: $o" >> $LOG; exit 1; }; done
for i in $(seq 240); do  # G39: a foreign GPU process (e.g. a cron job) invalidates timing: wait up to 2 h
  f=$(python3 -c "import sys; sys.path.insert(0, 'tools'); import gpu_probe; print(' '.join(map(str, gpu_probe.compute_pids())))")  # NVML (G133)
  [ -z "$f" ] && break; [ $i -eq 1 ] && echo "   waiting for foreign GPU processes: $f" >> $LOG; sleep 30
done
[ -z "$f" ] || { echo "   REFUSED: foreign GPU processes after 2 h: $f" >> $LOG; exit 1; }
echo "   preflight OK: exact commit, $(ls build/*.srcstamp | wc -l) stamps match, GPU idle" >> $LOG

step "fail-fast tests (7B dispatch case, E10 / E12 / D8 tools, G1 / G2 / G4 / G6 / G40 / G46 / G121 / G127 / E13 / E14 / E17)" fast_tests.log timeout 1800 $L python3 -m pytest -q -p no:cacheprovider tests/test_dispatch_kernels.py tests/test_dt1_bench_args.py tests/test_pred_check.py tests/test_token_split.py tests/test_bpts_abi_guards.py tests/test_fixes_register.py tests/test_dispatch_table.py tests/test_gptq_window.py tests/test_long_gates_score.py tests/test_arch_inventory.py tests/test_knobs.py tests/test_kv8v_dt1_path.py tests/test_kv8v_auto.py tests/test_dense_graph_warm.py tests/test_qgemm_eq.py tests/test_measuring_lock_nested.py tests/test_gpu_probe.py
[ $st -eq 0 ] || { stamp "queue 14 stopped after the fail-fast tests (rc 1)"; exit 1; }

# the release gate before anything run.py times (it times only a gated build)
step "release gate r1 --sanitize" release_gate.log timeout 7200 $L python3 tools/release_gate.py check r1 --sanitize
for m in 1.5b 3b; do
  for c in def:32000 dt1f:8192 dt1f:16384 dt1f:32000; do
    v=${c%%:*}; n=${c##*:}; layers=$([ $m = 1.5b ] && echo 28 || echo 36)
    x=""; [ $v = dt1f ] && x="CARTHAGE_DT1F=1"
    step "D8 profile $m $v $n" prof_${m}_${v}_${n}.log env $x CARTHAGE_ROPE_TABLE=$M/qwen2.5-$m-m0.rope32768.bin timeout 3600 $L \
      python3 tools/profile_decode.py $M/qwen2.5-$m-m0.cbin --tool nsys --mode decodeprof --context $n --iterations 64 --name q14/${m}_${v}_${n}
    step "D8 split $m $v $n" split_${m}_${v}_${n}.log python3 tools/token_split.py profiles/q14/${m}_${v}_${n} $layers
    echo "   $(head -1 $R/split_${m}_${v}_${n}.log)" >> $LOG
  done
done

# stage-2 prerequisite (panel review #1): the frozen speed-matrix cells, DT1F on vs off, both models (GATES section 4)
run() { for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || { echo "FAILED (rc $rc): $*"; st=1; }; return;; esac; done; }
for m in 1.5b 3b; do
  for w in w128 w1 wlong:2048 wlong:4096 w2; do
    for v in def dt1f; do
      x=""; [ $v = dt1f ] && x='"env": {"CARTHAGE_DT1F": "1"}'
      stamp "speed $w $m $v"; cd bench/baselines
      run carthage-m0-q25-$m qwen2.5-$m $w n6_${v}_${w/:/} "{$x}" 3 >> $R/speed.log
      echo "   $(tail -1 $R/speed.log | cut -c1-200)" >> ../../$LOG; cd ../..
    done
  done
done

step "full suite" suite.log timeout 14400 $L python3 tools/run_suite.py $R/suite
step "EC1 v1 validator" ec1v1.log timeout 3600 python3 tools/ec1v1_validate.py
step "predicted vs measured (E12)" pred_check.log python3 tools/pred_check.py research/n5/predictions/q14.json
grep -E "MODEL BUG|UNMEASURED" $R/pred_check.log | sed 's/^/   /' >> $LOG
stamp "queue 14 done (rc $st)"; exit $st
