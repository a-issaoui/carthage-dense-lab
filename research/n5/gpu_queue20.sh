#!/bin/bash
# N5 queue 20 (2026-11-05): the gates of B6 (46b397c: CARTHAGE_CACHECFG checked at engine load), which queue 19b's full
# suite found, before the r2 merge. The change is host code run once at load (no device work, no timed-path change
# [calc]), so queue 19 / 19b's sanitizer, drill and decodebench results stay valid; tools/gate_plan.py 2fc757b --tier
# byte_identical --merge lists the rest, plus EC1 (FIXES E32: the library was rebuilt, so its identity changed):
#  0. Preflight (exact commit, stamps, idle GPU).
#  1. tests/test_dispatch_table.py, tests/test_dispatch_kernels.py and the CS2 test (the B6 check).
#  2. Release gate r1 --sanitize (byte-identical). 3. EC1 v1. 4. The full suite. 5. tools/pred_check.py on q20.json.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q20; mkdir -p $R; LOG=research/n5/results/gpu_queue.log
exec >> $R/queue.out 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F
L="python3 tools/measuring_lock.py run --"; st=0
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | load $(cut -d' ' -f1-3 /proc/loadavg) | $(sha256sum build/carthage-native build/libcarthage_dense.so build/libcarthage_bpts.so build/carthage-server build/test_dt1_ref | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
step() { local name=$1 log=$2; shift 2; stamp "$name"; "$@" > $R/$log 2>&1; local r=$?; [ $r -eq 0 ] || st=1; echo "   rc=$r $(grep -v '^POWER' $R/$log | tail -1 | cut -c1-200)" >> $LOG; }

stamp "preflight"
dirty=$(git status --porcelain --untracked-files=no | awk '{print $NF}' | grep -v -e '^research/[^/]*/results/' -e '^reports/')
[ -z "$dirty" ] || { echo "   REFUSED: tracked changes outside results / reports: $dirty" >> $LOG; exit 1; }
for s in build/*.srcstamp; do b=${s%.srcstamp}; o=$(python3 tools/src_stamp.py check "$b" 2>&1) || { echo "   REFUSED: $o" >> $LOG; exit 1; }; done
for i in $(seq 240); do  # G39: a foreign GPU process invalidates timing: wait up to 2 h
  f=$(python3 -c "import sys; sys.path.insert(0, 'tools'); import gpu_probe; print(' '.join(map(str, gpu_probe.compute_pids())))") ||
    { echo "   REFUSED: the GPU probe failed (a failed probe is not an idle GPU)" >> $LOG; exit 1; }
  [ -z "$f" ] && break; [ $i -eq 1 ] && echo "   waiting for foreign GPU processes: $f" >> $LOG; sleep 30
done
[ -z "$f" ] || { echo "   REFUSED: foreign GPU processes after 2 h: $f" >> $LOG; exit 1; }
echo "   preflight OK: exact commit, $(ls build/*.srcstamp | wc -l) stamps match, GPU idle" >> $LOG

idle() {  # G153: a killed step's orphan must not overlap the next one; a hung or failed probe counts as busy
  local i f
  for i in $(seq 120); do
    f=$(timeout 60 python3 -c "import sys; sys.path.insert(0, 'tools'); import gpu_probe; print(' '.join(map(str, gpu_probe.compute_pids())))") ||
      { echo "   GPU probe failed or hung (counted as busy)" >> $LOG; return 1; }
    [ -z "$f" ] && return 0; sleep 5
  done
  echo "   GPU still busy after 10 min: $f" >> $LOG; return 1
}
step "pytest dispatch table / kernels + the CS2 check (B6)" fast_tests.log $L timeout 3600 python3 -m pytest -q \
  -p no:cacheprovider tests/test_dispatch_table.py tests/test_dispatch_kernels.py tests/test_native_dense.py::test_cs2_carveout_preference_changes_no_token_and_refuses_a_bad_value
idle || st=1
[ $st -eq 0 ] || { stamp "queue 20 stopped after the fast tests (rc 1)"; exit 1; }
step "release gate r1 --sanitize (byte-identical)" release_gate.log $L timeout 7200 python3 tools/release_gate.py check r1 --sanitize
idle || st=1
step "EC1 v1 validator (the library was rebuilt)" ec1v1.log $L timeout 3600 python3 tools/ec1v1_validate.py
idle || st=1
[ $st -eq 0 ] || { stamp "queue 20 stopped after the release gate / EC1 (rc 1)"; exit 1; }
unset VRAM_KILL_MB
step "full suite" suite.log $L timeout 14400 python3 tools/run_suite.py $R/suite
step "predicted vs measured: queue 20" pred_check_q20.log python3 tools/pred_check.py research/n5/predictions/q20.json
grep -hE "MODEL BUG|UNMEASURED" $R/pred_check_q20.log | sed 's/^/   /' >> $LOG
stamp "queue 20 done (rc $st)"; exit $st
