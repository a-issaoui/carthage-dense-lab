#!/bin/bash
# N5 queue 19b (2026-11-04): the unfinished part of queue 19 (the DT1F default flip, release r2), on the same binaries.
# Queue 19 stopped at the 3B sanitizers on two harness faults, no hazard (FIXES E29, G153): the racecheck llscore hit
# an unsized 2 h timeout, and the timeout killed only the lock's Python, so the orphaned sanitizer held the GPU when
# synccheck started (out of memory). Valid and kept (never re-measured): the fast tests, both rollback drills, every 1.5B
# sanitizer, the 3B memcheck / initcheck, and the 3B racecheck tfscore (complete: its scores equal memcheck's, 0 hazards).
#  0. Preflight as queue 19, plus: build/carthage-native is the binary queue 19 measured (sha256 prefix 4d21be5517d6).
#  1. racecheck 3b llscore (6 h bound: 2x the 160 min calculated from the 1.5B's 80 min) with the kept tfscore half;
#     synccheck 3b (both halves). `timeout` runs inside the lock and every sanitizer step waits for an idle GPU after.
#  2-6. Queue 19's remaining steps, unchanged: release gate r1 --sanitize, EC1 v1, decodebench 128 / 1,024 / 4,096
#     (reports/prereg/R2_DT1F_DEFAULT.md), the full suite, tools/pred_check.py on q19b.json.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q19b; Q=$PWD/research/n5/results/q19; mkdir -p $R; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
OLD=/tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/wt7623/build/carthage-native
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
[ "$(git -C "$(dirname $OLD)/.." rev-parse --short HEAD)" = 7623ab3 ] && (cd "$(dirname $OLD)/.." && python3 tools/src_stamp.py check build/carthage-native) > /dev/null 2>&1 ||
  { echo "   REFUSED: the previous binary $OLD is not 7623ab3's build" >> $LOG; exit 1; }
echo "   previous binary (7623ab3) sha256 $(sha256sum $OLD | cut -c1-16)" >> $LOG
[ "$(sha256sum build/carthage-native | cut -c1-12)" = 4d21be5517d6 ] || { echo "   REFUSED: build/carthage-native is not the binary queue 19 measured" >> $LOG; exit 1; }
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
clean1() {  # exactly one summary line in the file, and it reads 0 (each half proves its own completion)
  [ "$(grep -c -E "ERROR SUMMARY|RACECHECK SUMMARY" "$1")" -eq 1 ] && grep -q -E "(ERROR|RACECHECK) SUMMARY: 0 " "$1"
}
san() {  # Compute Sanitizer on the default (auto: DT1F) path; clean = rc 0 and each half's one summary 0
  local tool=$1 m=$2 parts=$3 b=$M/qwen2.5-$2-m0.cbin r=0 tf
  if [[ $parts == *tf* ]]; then
    tf=$R/san_${tool}_${m}_tf.out
    CARTHAGE_MAX_LEN=1100 $L timeout 21600 compute-sanitizer --tool=$tool --error-exitcode=99 build/carthage-native tfscore $b 1000 1048 \
      < $Q/tf_1048.txt > $tf 2>&1 || r=1
    idle || { echo "$tool $m: GPU not idle after tfscore, failures 1"; return 1; }
  else  # the kept half: queue 19's run, complete (its score records equal memcheck's on the same binary, at least one)
    local a z na nz
    tf=$Q/san_${tool}_${m}_tf.out
    na=$(grep -c '^{' $tf); nz=$(grep -c '^{' $Q/san_memcheck_${m}_tf.out)
    a=$(grep '^{' $tf | sha256sum | cut -c1-16); z=$(grep '^{' $Q/san_memcheck_${m}_tf.out | sha256sum | cut -c1-16)
    echo "$tool $m tfscore: kept from queue 19 ($na records, scores $a; memcheck's $nz, $z)"
    [ "$na" -ge 1 ] && [ "$na" = "$nz" ] && [ "$a" = "$z" ] || r=1
  fi
  CARTHAGE_MAX_LEN=1100 $L timeout 21600 compute-sanitizer --tool=$tool --error-exitcode=99 build/carthage-native llscore $b \
    $Q/ll_rows.txt $R/san_${tool}_${m}_ll.txt > $R/san_${tool}_${m}_ll.out 2>&1 || r=1
  idle || { echo "$tool $m: GPU not idle after llscore, failures 1"; return 1; }
  echo "$tool $m: $(grep -h -E "ERROR SUMMARY|RACECHECK SUMMARY" $tf $R/san_${tool}_${m}_ll.out | tr '\n' ' ')"
  [ $r -eq 0 ] && clean1 $tf && clean1 $R/san_${tool}_${m}_ll.out && echo "$tool $m: clean, failures 0" && return 0
  echo "$tool $m: NOT clean (rc $r, or a half without exactly one zero summary), failures 1"; return 1
}
step "sanitize racecheck 3b (DT1F default): llscore, tfscore kept from queue 19" san_racecheck_3b.log san racecheck 3b ll
[ $st -eq 0 ] || { stamp "queue 19b stopped after racecheck 3b (rc 1)"; exit 1; }
step "sanitize synccheck 3b (DT1F default)" san_synccheck_3b.log san synccheck 3b tf,ll
[ $st -eq 0 ] || { stamp "queue 19b stopped after the sanitizer (rc 1)"; exit 1; }
step "release gate r1 --sanitize (its models resolve auto off)" release_gate.log $L timeout 7200 python3 tools/release_gate.py check r1 --sanitize
idle || st=1
[ $st -eq 0 ] || { stamp "queue 19b stopped after the release gate (rc 1)"; exit 1; }
step "EC1 v1 validator" ec1v1.log $L timeout 3600 python3 tools/ec1v1_validate.py
idle || st=1
[ $st -eq 0 ] || { stamp "queue 19b stopped after EC1 (rc 1)"; exit 1; }

# 5. decodebench (host quiet: nothing else runs)
for c in 128 1024 4096; do
  step "decodebench $c: previous chain vs default, both models, 10 rounds" decodebench_$c.log $L timeout 7200 python3 tools/bench_models.py \
    $M/qwen2.5-1.5b-m0.cbin $M/qwen2.5-3b-m0.cbin --mode decodebench --prompt $c --tokens 256 --runs 10 --warmup 1 \
    --variant prev:CARTHAGE_DT1F=0 --variant default:CARTHAGE_DT1F= --out $R/decodebench_$c.json
  grep "^paired" $R/decodebench_$c.log | sed 's/^/   /' >> $LOG
done
unset VRAM_KILL_MB

step "full suite" suite.log $L timeout 14400 python3 tools/run_suite.py $R/suite
step "predicted vs measured: queue 19 + 19b" pred_check_q19b.log python3 tools/pred_check.py research/n5/predictions/q19b.json
grep -hE "MODEL BUG|UNMEASURED" $R/pred_check_q19b.log | sed 's/^/   /' >> $LOG
stamp "queue 19b done (rc $st)"; exit $st
