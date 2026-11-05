#!/bin/bash
# N5 queue 21 (2026-11-05): research/n7-harness, the first branch after r2. What changed since r2 (74946e8, validated by
# queue 20): G153 (the lock outlives its child), G152 (the release gate covers the shipped Qwen2.5 default path), E29 /
# E32 / E33 / E34 (tools), bench_models EXE= variants, and D18b (CS2 on the DT1 / DT1R launches: an engine change,
# byte_identical [calc], FIXES D18b's prediction). tools/gate_plan.py 74946e8 --tier byte_identical --merge lists the
# gates; every timeout comes from tools/step_timeout.py (E29: 2 x the last completed duration; a stated default only
# where no run is logged). Fail fast first:
#  0. Preflight (exact commit, stamps, idle GPU).
#  1. The area tests on the GPU: dispatch table / kernels, DT1R rows (bit-identical to one-row DT1), the CS2 test, the
#     lock's signal tests (G153).
#     native test_dt1_ref (DT1 vs fp64, the GB splits bitwise, DT1R rows vs one-row; not in the suite).
#  2. Release gate r2 --sanitize: byte-identical to r2 on every check, the new shipped rows included (G152: the DT1F
#     default path, where D18b acts), and Compute Sanitizer on the candidate.
#  3. G152's negative control: check r1 must FAIL on the shipped rows only (r1 predates N1's PA2 prefill and the DT1F
#     default), so the new rows see a numerics change the old gate passed.
#  4. EC1 v1 (the library was rebuilt).
#  5. D18b's A/B (host quiet): decodebench 128 / 1,024 / 4,096, both models, releases/r2's binary (the baseline) vs this
#     build, 10 interleaved rounds, paired CI95. Kept only if every row's upper CI95 bound is >= 0.999 (no regression beyond
#     the 0.1% between-build floor) and every lower bound >= 0.99 (ROADMAP rule 9); the 128 rows decide H1 vs H0.
#  6. The full suite. 7. tools/pred_check.py on q21.json.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q21; mkdir -p $R; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
PREV=$PWD/releases/r2/carthage-native
exec >> $R/queue.out 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG
L="python3 tools/measuring_lock.py run --"; st=0
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | load $(cut -d' ' -f1-3 /proc/loadavg) | $(sha256sum build/carthage-native build/libcarthage_dense.so build/libcarthage_bpts.so build/carthage-server build/test_dt1_ref | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
step() { local name=$1 log=$2; shift 2; stamp "$name"; "$@" > $R/$log 2>&1; local r=$?; [ $r -eq 0 ] || st=1; echo "   rc=$r $(grep -v '^POWER' $R/$log | tail -1 | cut -c1-200)" >> $LOG; }
T() { python3 tools/step_timeout.py "$@" 2>> $R/timeouts.log || echo none; }  # E29; "none": timeout refuses (rc 125)

stamp "preflight"
dirty=$(git status --porcelain --untracked-files=no | awk '{print $NF}' | grep -v -e '^research/[^/]*/results/' -e '^reports/')
[ -z "$dirty" ] || { echo "   REFUSED: tracked changes outside results / reports: $dirty" >> $LOG; exit 1; }
for s in build/*.srcstamp; do b=${s%.srcstamp}; o=$(python3 tools/src_stamp.py check "$b" 2>&1) || { echo "   REFUSED: $o" >> $LOG; exit 1; }; done
[ "$(python3 -c "import json; print(json.load(open('reports/release/r2.json'))['files']['carthage-native'])")" = "$(sha256sum $PREV | cut -d' ' -f1)" ] ||
  { echo "   REFUSED: $PREV is not r2's frozen binary" >> $LOG; exit 1; }
for i in $(seq 240); do  # G39: a foreign GPU process invalidates timing: wait up to 2 h
  f=$(timeout 60 python3 -c "import sys; sys.path.insert(0, 'tools'); import gpu_probe; print(' '.join(map(str, gpu_probe.compute_pids())))") ||
    { echo "   REFUSED: the GPU probe failed or hung (a failed probe is not an idle GPU)" >> $LOG; exit 1; }
  [ -z "$f" ] && break; [ $i -eq 1 ] && echo "   waiting for foreign GPU processes: $f" >> $LOG; sleep 30
done
[ -z "$f" ] || { echo "   REFUSED: foreign GPU processes after 2 h: $f" >> $LOG; exit 1; }
echo "   preflight OK: exact commit, $(ls build/*.srcstamp | wc -l) stamps match, r2's binary present, GPU idle" >> $LOG

idle() {  # G153: a killed step's orphan must not overlap the next one; a hung or failed probe counts as busy
  local i f
  for i in $(seq 120); do
    f=$(timeout 60 python3 -c "import sys; sys.path.insert(0, 'tools'); import gpu_probe; print(' '.join(map(str, gpu_probe.compute_pids())))") ||
      { echo "   GPU probe failed or hung (counted as busy)" >> $LOG; return 1; }
    [ -z "$f" ] && return 0; sleep 5
  done
  echo "   GPU still busy after 10 min: $f" >> $LOG; return 1
}
step "pytest area: dispatch, DT1R rows, CS2, lock signals" fast_tests.log $L timeout "$(T "pytest area: dispatch, DT1R" --default 3600)" \
  python3 -m pytest -q -p no:cacheprovider tests/test_dispatch_table.py tests/test_dispatch_kernels.py tests/test_dt1r_rows.py \
  tests/test_native_dense.py::test_cs2_carveout_preference_changes_no_token_and_refuses_a_bad_value \
  tests/test_measuring_lock_signal.py tests/test_measuring_lock_nested.py
idle || st=1
step "test_dt1_ref (DT1 vs fp64, GB splits bitwise, DT1R rows; native/test_dt1_ref.cu, gate_plan's area test)" dt1_ref.log \
  $L timeout "$(T "test_dt1_ref (" --default 1800)" build/test_dt1_ref
idle || st=1
[ $st -eq 0 ] || { stamp "queue 21 stopped after the fast tests (rc 1)"; exit 1; }
step "release gate r2 --sanitize (byte-identical, shipped rows)" release_gate.log $L timeout "$(T " --sanitize")" \
  python3 tools/release_gate.py check r2 --sanitize
idle || st=1
[ $st -eq 0 ] || { stamp "queue 21 stopped after the release gate (rc 1)"; exit 1; }
negative() {  # G152: r1 differs from today's build on the shipped path only; each model's rows must see it
  $L timeout "$(T "negative control" --default 3600)" python3 tools/release_gate.py check r1; local r=$?
  python3 - "$r" "reports/release/check-r1-$(git rev-parse HEAD | cut -c1-12).json" <<'EOF'
import json, sys
rc, rep = int(sys.argv[1]), json.load(open(sys.argv[2]))
d = rep["differing"]
shipped, other = [k for k in d if k.startswith("q25_")], [k for k in d if not k.startswith("q25_")]
ok = rc == 1 and not other and all(any(k.startswith(m + "/") for k in shipped) for m in ("q25_1.5b", "q25_3b"))
print(f"negative control: check r1 rc {rc}, shipped differing {len(shipped)} {shipped}, other differing {len(other)} {other}")
print(f"negative control {'PASS' if ok else 'FAIL'}, failures {0 if ok else 1}")
sys.exit(0 if ok else 1)
EOF
}
step "negative control: check r1 fails on the shipped rows only (G152)" negative_r1.log negative
idle || st=1
step "EC1 v1 validator (the library was rebuilt)" ec1v1.log $L timeout "$(T "EC1 v1")" python3 tools/ec1v1_validate.py
idle || st=1
[ $st -eq 0 ] || { stamp "queue 21 stopped after the negative control / EC1 (rc 1)"; exit 1; }

# 5. D18b's A/B (host quiet: nothing else runs)
for c in 128 1024 4096; do
  step "decodebench $c: r2's binary vs D18b, both models, 10 rounds" decodebench_$c.log $L timeout "$(T "decodebench $c")" \
    python3 tools/bench_models.py $M/qwen2.5-1.5b-m0.cbin $M/qwen2.5-3b-m0.cbin --mode decodebench --prompt $c --tokens 256 \
    --runs 10 --warmup 1 --variant r2:EXE=$PREV --variant d18b:EXE=$PWD/build/carthage-native --out $R/decodebench_$c.json
  grep "^paired" $R/decodebench_$c.log | sed 's/^/   /' >> $LOG
done
unset VRAM_KILL_MB

step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py $R/suite
step "predicted vs measured: queue 21" pred_check_q21.log python3 tools/pred_check.py research/n5/predictions/q21.json
grep -hE "MODEL BUG|UNMEASURED" $R/pred_check_q21.log | sed 's/^/   /' >> $LOG
stamp "queue 21 done (rc $st)"; exit $st
