#!/bin/bash
# N5 queue 24b (2026-11-05): the merge suite for research/n8-dt1-short after queue 24. Since queue 24's tree (9320133):
# tools/pred_check.py's dotted-key fix (E42, its test), queue 24's offline stall summary (E41) and docs; no engine source or
# build changed (the stamps). tools/gate_plan.py 9320133 --merge asks for the register lint, test_gate_plan / test_pred_check
# (run on the CPU: 21 passed), pred_check re-run on the last validated build (pred_check_q24_offline.log: 10 / 13 OK, the
# three misses explained in FIXES D18c) and the full suite on the exact tree, which is this queue's one GPU step.
#  0. Preflight: as queue 24's (clean tree, queue_lint, stamps, test_dt1_ref fresh, pinned models, SASS = r2's, idle GPU).
#  1. The full suite. 2. tools/pred_check.py on q24b.json (the suite: 0 failed).
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q24b; mkdir -p $R; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> $R/queue.out 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB
L="python3 tools/measuring_lock.py run --"; st=0
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | load $(cut -d' ' -f1-3 /proc/loadavg) | $(sha256sum build/carthage-native build/libcarthage_dense.so build/libcarthage_bpts.so build/carthage-server build/test_dt1_ref | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
step() { local name=$1 log=$2; shift 2; stamp "$name"; "$@" > $R/$log 2>&1; local r=$?; [ $r -eq 0 ] || st=1; echo "   rc=$r $(grep -v '^POWER' $R/$log | tail -1 | cut -c1-200)" >> $LOG; }
T() { python3 tools/step_timeout.py "$@" 2>> $R/timeouts.log || echo none; }  # E29; "none": timeout refuses (rc 125)
bench() { "$@"; local r=$?; echo "-> ${*: -1}"; return $r; }  # N5 E36; E38: bench wraps the lock, never the reverse

stamp "preflight"
o=$(python3 tools/queue_lint.py "$0" 2>&1) || { echo "   REFUSED: $o" >> $LOG; exit 1; }  # E38
dirty=$(git status --porcelain --no-renames | awk '{print $NF}' | grep -v -e '^research/[^/]*/results/' -e '^reports/')
[ -z "$dirty" ] || { echo "   REFUSED: changed or untracked files outside results / reports (E43): $dirty" >> $LOG; exit 1; }
ign=$(git ls-files --others --ignored --exclude-standard tests tools native kernels | grep -E '\.(py|cu|cuh|h|cpp|sh)$')  # Codex q24b r2 #1
[ -z "$ign" ] || { echo "   REFUSED: ignored source files the suite could load (E43): $ign" >> $LOG; exit 1; }
BINS="build/carthage-native build/libcarthage_dense.so build/libcarthage_bpts.so build/carthage-server build/carthage-bpts"  # a missing stamp refuses
for b in $BINS; do o=$(python3 tools/src_stamp.py check "$b" 2>&1) || { echo "   REFUSED: $b: $o" >> $LOG; exit 1; }; done
dry=$(make -n build/test_dt1_ref 2>&1) || { echo "   REFUSED: make -n build/test_dt1_ref failed (staleness unknown)" >> $LOG; exit 1; }
! grep -q "native/test_dt1_ref.cu" <<< "$dry" || { echo "   REFUSED: build/test_dt1_ref is older than its sources" >> $LOG; exit 1; }
# Codex q24 #3 (E40): the models are untracked; their hashes are the ones queues 14 / 16 recorded (profiles/q1[46]/*.metadata.json)
for mh in "qwen2.5-1.5b-m0 c47d715f400de097cdd9ca09246b35d9487ae57f9f7482d0f3d6bb89db58e452" "qwen2.5-3b-m0 f88968c80997db104dbe70f19d03600a83bf1a470b78d85287bf1d6bbac12dfc"; do
  set -- $mh; [ "$(sha256sum $M/$1.cbin | cut -d' ' -f1)" = "$2" ] || { echo "   REFUSED: $M/$1.cbin is not the measured model ($2)" >> $LOG; exit 1; }
done
o=$(python3 tools/release_gate.py kernels r2 2>&1) || { echo "   REFUSED: the kernels differ from r2's: $(echo "$o" | head -3)" >> $LOG; exit 1; }
for i in $(seq 240); do  # G39: a foreign GPU process invalidates timing: wait up to 2 h
  f=$(timeout 60 python3 -c "import sys; sys.path.insert(0, 'tools'); import gpu_probe; print(' '.join(map(str, gpu_probe.compute_pids())))") ||
    { echo "   REFUSED: the GPU probe failed or hung (a failed probe is not an idle GPU)" >> $LOG; exit 1; }
  [ -z "$f" ] && break; [ $i -eq 1 ] && echo "   waiting for foreign GPU processes: $f" >> $LOG; sleep 30
done
[ -z "$f" ] || { echo "   REFUSED: foreign GPU processes after 2 h: $f" >> $LOG; exit 1; }
echo "   preflight OK: clean tree at $(git rev-parse --short HEAD) (Codex q24 #2: the stamps carry the commit), queue_lint clean, models pinned, $(echo $BINS | wc -w) stamps match, SASS = r2's, GPU idle" >> $LOG

idle() {  # G153: a killed step's orphan must not overlap the next one; a hung or failed probe counts as busy
  local i f
  for i in $(seq 120); do
    f=$(timeout 60 python3 -c "import sys; sys.path.insert(0, 'tools'); import gpu_probe; print(' '.join(map(str, gpu_probe.compute_pids())))") ||
      { echo "   GPU probe failed or hung (counted as busy)" >> $LOG; return 1; }
    [ -z "$f" ] && return 0; sleep 5
  done
  echo "   GPU still busy after 10 min: $f" >> $LOG; return 1
}
busy() { st=1; stamp "queue 24b stopped: the GPU is not idle after a step (rc 1)"; exit 1; }

unset VRAM_KILL_MB  # as queue 24: the suite runs without the decodebench VRAM guard
step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py $R/suite
idle || busy
step "predicted vs measured: queue 24b" pred_check_q24b.log python3 tools/pred_check.py research/n5/predictions/q24b.json
grep -hE "MODEL BUG|UNMEASURED" $R/pred_check_q24b.log | sed 's/^/   /' >> $LOG
stamp "queue 24b done (rc $st)"; exit $st
