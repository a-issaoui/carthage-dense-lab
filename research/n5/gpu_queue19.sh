#!/bin/bash
# N5 queue 19 (2026-11-04): the DT1F default flip (stage 2, release r2). CARTHAGE_DT1F unset = auto: on where
# native/engine_load.cu kDt1fShort lists the GPU and shape (the Qwen2.5 1.5B / 3B on the GTX 1650), off elsewhere.
# Queue 18 measured this exact path under CARTHAGE_DT1F=1 (same kernels; the flip is host code), so its quality and
# speed cells stay valid; this queue gates what the flip itself changes. Fail fast first:
#  0. Preflight (E11 / G39 / G40): exact commit, every stamp, an idle GPU (NVML; a failed probe refuses).
#  1. The flip's own tests: tests/test_dispatch_kernels.py (auto on / off / forced / rollback, which kernels launch) and
#     tests/test_dt1r_rows.py; the rollback drill: tfscore (one-row decode across pos 1,024) of the new binary with
#     CARTHAGE_DT1F=0 byte-identical to the previous binary (7623ab3, queue 18's validated default), auto identical to
#     =1, and auto different from =0 (the default moved), both models.
#  2. Compute Sanitizer on the shipped DT1F path (never sanitized on a real model: the gate's model is the 0.6B), both
#     models: memcheck / initcheck / racecheck / synccheck on tfscore across 1,024 and llscore rows (DT1R) both classes.
#  3. Release gate r1 --sanitize: the gate's models (Qwen3-0.6B, golden) resolve auto off -> byte-identical (FIXES G152:
#     the gate does not cover the Qwen2.5 path at all).
#  4. EC1 v1 (the served default changed).
#  5. ROADMAP rule 9 / G44: decodebench at context 128 / 1,024 / 4,096, both models, the previous chain
#     (CARTHAGE_DT1F=0) vs the default, 10 interleaved rounds, paired bootstrap CI (reports/prereg/R2_DT1F_DEFAULT.md).
#  6. The full suite (before a merge). 7. tools/pred_check.py on q19.json.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q19; mkdir -p $R; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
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
for i in $(seq 240); do  # G39: a foreign GPU process invalidates timing: wait up to 2 h
  f=$(python3 -c "import sys; sys.path.insert(0, 'tools'); import gpu_probe; print(' '.join(map(str, gpu_probe.compute_pids())))") ||
    { echo "   REFUSED: the GPU probe failed (a failed probe is not an idle GPU)" >> $LOG; exit 1; }
  [ -z "$f" ] && break; [ $i -eq 1 ] && echo "   waiting for foreign GPU processes: $f" >> $LOG; sleep 30
done
[ -z "$f" ] || { echo "   REFUSED: foreign GPU processes after 2 h: $f" >> $LOG; exit 1; }
echo "   preflight OK: exact commit, $(ls build/*.srcstamp | wc -l) stamps match, GPU idle" >> $LOG

# inputs (CPU): one WikiText-2 window cut for one-row decode across 1,024, and llscore items for DT1R rows in both classes
W=reports/quality/longctx/items_wt2.txt
head -1 $W | cut -d' ' -f1-1100 > $R/tf_1100.txt; head -1 $W | cut -d' ' -f1-1048 > $R/tf_1048.txt
head -1 $W | awk '{s=""; for (i=1;i<=516;i++) s=s $i " "; s=s "|"; for (i=517;i<=524;i++) s=s " " $i; print s;
                   s=""; for (i=1;i<=1020;i++) s=s $i " "; s=s "|"; for (i=1021;i<=1028;i++) s=s " " $i; print s}' > $R/ll_rows.txt

step "pytest dispatch_kernels (auto / forced / rollback) + dt1r_rows" fast_tests.log timeout 3600 $L python3 -m pytest -q \
  -p no:cacheprovider tests/test_dispatch_kernels.py tests/test_dt1r_rows.py
drill() {  # the rollback drill: one-row decode scores of the new binary vs the previous one
  local m=$1 b=$M/qwen2.5-$1-m0.cbin r=0
  for v in old new0 auto new1; do
    case $v in old) e="$OLD";; new0) e="env CARTHAGE_DT1F=0 build/carthage-native";;
               auto) e="build/carthage-native";; new1) e="env CARTHAGE_DT1F=1 build/carthage-native";; esac
    $L $e tfscore $b 960 1100 < $R/tf_1100.txt > $R/drill_${m}_$v.out 2> $R/drill_${m}_$v.err || r=1
    grep '^{' $R/drill_${m}_$v.out | sha256sum | cut -c1-16 > $R/drill_${m}_$v.sha
  done
  local o z a f
  o=$(cat $R/drill_${m}_old.sha); z=$(cat $R/drill_${m}_new0.sha); a=$(cat $R/drill_${m}_auto.sha); f=$(cat $R/drill_${m}_new1.sha)
  echo "$m: previous $o, new =0 $z, auto $a, new =1 $f"
  [ $r -eq 0 ] && [ "$o" = "$z" ] && [ "$a" = "$f" ] && [ "$a" != "$z" ] && echo "$m: rollback drill PASS, failures 0" && return 0
  echo "$m: rollback drill FAIL, failures 1"; return 1
}
for m in 1.5b 3b; do step "rollback drill $m (tfscore 960-1100: previous = new =0, auto = =1 != =0)" drill_$m.log drill $m; done
san() {  # Compute Sanitizer on the default (auto: DT1F) path; clean = rc 0 and every summary 0
  local tool=$1 m=$2 b=$M/qwen2.5-$2-m0.cbin r=0
  CARTHAGE_MAX_LEN=1100 timeout 7200 $L compute-sanitizer --tool=$tool --error-exitcode=99 build/carthage-native tfscore $b 1000 1048 \
    < $R/tf_1048.txt > $R/san_${tool}_${m}_tf.out 2>&1 || r=1
  CARTHAGE_MAX_LEN=1100 timeout 7200 $L compute-sanitizer --tool=$tool --error-exitcode=99 build/carthage-native llscore $b \
    $R/ll_rows.txt $R/san_${tool}_${m}_ll.txt > $R/san_${tool}_${m}_ll.out 2>&1 || r=1
  local sm n bad
  sm=$(grep -h -E "ERROR SUMMARY|RACECHECK SUMMARY" $R/san_${tool}_${m}_tf.out $R/san_${tool}_${m}_ll.out | tr '\n' ' ')
  n=$(grep -h -E "ERROR SUMMARY|RACECHECK SUMMARY" $R/san_${tool}_${m}_tf.out $R/san_${tool}_${m}_ll.out | wc -l)
  bad=$(grep -h -E "ERROR SUMMARY|RACECHECK SUMMARY" $R/san_${tool}_${m}_tf.out $R/san_${tool}_${m}_ll.out | grep -v -c "SUMMARY: 0 ")
  echo "$tool $m: $sm"
  [ $r -eq 0 ] && [ "$n" -ge 2 ] && [ "$bad" -eq 0 ] && echo "$tool $m: clean, failures 0" && return 0
  echo "$tool $m: NOT clean (rc $r, $n summaries, $bad nonzero), failures 1"; return 1
}
for m in 1.5b 3b; do for t in memcheck initcheck racecheck synccheck; do step "sanitize $t $m (DT1F default)" san_${t}_$m.log san $t $m; done; done
[ $st -eq 0 ] || { stamp "queue 19 stopped after the flip's tests, drill and sanitizer (rc 1)"; exit 1; }
step "release gate r1 --sanitize (its models resolve auto off)" release_gate.log timeout 7200 $L python3 tools/release_gate.py check r1 --sanitize
step "EC1 v1 validator" ec1v1.log timeout 3600 python3 tools/ec1v1_validate.py
[ $st -eq 0 ] || { stamp "queue 19 stopped after the release gate / EC1 (rc 1)"; exit 1; }

# 5. decodebench (host quiet: nothing else runs)
for c in 128 1024 4096; do
  step "decodebench $c: previous chain vs default, both models, 10 rounds" decodebench_$c.log timeout 7200 $L python3 tools/bench_models.py \
    $M/qwen2.5-1.5b-m0.cbin $M/qwen2.5-3b-m0.cbin --mode decodebench --prompt $c --tokens 256 --runs 10 --warmup 1 \
    --variant prev:CARTHAGE_DT1F=0 --variant default:CARTHAGE_DT1F= --out $R/decodebench_$c.json
  grep "^paired" $R/decodebench_$c.log | sed 's/^/   /' >> $LOG
done
unset VRAM_KILL_MB

step "full suite" suite.log timeout 14400 $L python3 tools/run_suite.py $R/suite
step "predicted vs measured: queue 19" pred_check_q19.log python3 tools/pred_check.py research/n5/predictions/q19.json
grep -hE "MODEL BUG|UNMEASURED" $R/pred_check_q19.log | sed 's/^/   /' >> $LOG
stamp "queue 19 done (rc $st)"; exit $st
