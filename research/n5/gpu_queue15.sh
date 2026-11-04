#!/bin/bash
# N5 queue 15 (2026-11-04): merge validation of research/n6-dt1 after the Codex branch review (12 accepted fixes:
# research/n5/results/codex_branch_review.md) and queue 14's two harness slips (E19 parser, E20 speed cells refused),
# on the exact commit. Everything pending on the GPU is folded in (memory: plan runs wisely).
#  0. Preflight (E11 / G39 / G40): exact commit, every stamp, an idle GPU (NVML).
#  1. Fail-fast: the Codex fixes' tests and the tools' tests.
#  2. Release gate r1 --sanitize (the engine binaries changed; outputs must stay byte-identical with DT1F off).
#  3. The stage-2 speed cells, DT1F on vs off, both models, with VRAM_KILL_MB declared (E20).
#  4. The full suite (CLAUDE.md: on the exact tree before a merge). 5. EC1 v1 (the server changed).
#  6. tools/pred_check.py on q14.json (queue 14's D8 / D9 rows, splits recomputed by E19's parser) and q15.json.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q15; mkdir -p $R; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> $R/queue.out 2>&1
export VRAM_KILL_MB=3400  # E20: run.py refuses an undeclared cap (as queue 13 / speed_matrix.sh)
L="python3 tools/measuring_lock.py run --"; st=0
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | load $(cut -d' ' -f1-3 /proc/loadavg) | $(sha256sum build/carthage-native build/libcarthage_dense.so build/libcarthage_bpts.so build/carthage-server | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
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

step "fail-fast tests (Codex fixes, tools)" fast_tests.log timeout 2400 $L python3 -m pytest -q -p no:cacheprovider tests/test_gpu_probe.py tests/test_measuring_lock_nested.py tests/test_redteam_tools.py tests/test_dt1_bench_args.py tests/test_qgemm_eq.py tests/test_dense_graph_warm.py tests/test_bpts_abi_guards.py tests/test_dispatch_kernels.py tests/test_dispatch_table.py tests/test_fixes_register.py tests/test_token_split.py tests/test_cost_model.py tests/test_pred_check.py tests/test_dt1r_rows.py
[ $st -eq 0 ] || { stamp "queue 15 stopped after the fail-fast tests (rc 1)"; exit 1; }
step "release gate r1 --sanitize" release_gate.log timeout 7200 $L python3 tools/release_gate.py check r1 --sanitize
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
for m in 1.5b 3b; do for c in def_32000 dt1f_8192 dt1f_16384 dt1f_32000; do python3 tools/token_split.py profiles/q14/${m}_$c $([ $m = 1.5b ] && echo 28 || echo 36) > /dev/null; done; done
step "predicted vs measured: queue 14 (D8 / D9)" pred_check_q14.log python3 tools/pred_check.py research/n5/predictions/q14.json
step "predicted vs measured: queue 15 (speed cells)" pred_check_q15.log python3 tools/pred_check.py research/n5/predictions/q15.json
grep -hE "MODEL BUG|UNMEASURED" $R/pred_check_q14.log $R/pred_check_q15.log | sed 's/^/   /' >> $LOG
stamp "queue 15 done (rc $st)"; exit $st
