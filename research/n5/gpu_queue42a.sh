#!/bin/bash
# N5 queue 42a (2026-11-07): research/n18-gemv-prefetch's merge gate, with G164's PF v2 measured. PF v2 (a ring of PFD + 1
# step buffers, qgemv2_pf_kernel<B, PFD>, PFD 1-3) replaces PF v1 (queue 41: 7-12% slower per launch); it is off by
# default (CARTHAGE_GEMV_PF=0, class candidate) until this queue's A/B, so the gates below run the shipped path
# (G165's TRI-NC1 on, PF off) and PF's correctness runs forced at every depth (E69). Fail fast:
#  0. Preflight; the kernels vs r2 (NEW only: the six PF instantiations); the CPU area ($QL_AREA first: E65).
#  1. Correctness: the GEMV reference x9 settings (each depth forced), the dispatch kernels; compute-sanitizer on
#     test_gemv_ref with each depth forced (ragged widths, dead lanes) and on the 0.5B decode at each depth (real shapes).
#  2. Timed, the host settled first (E67): the 0.5B vprof A/B over depths 0-3; the 1.5B with PF declined and forced
#     (the residency rule's premise); nsys captures + launch tables per depth and G166's pairs (V alone); the 3B
#     hybrid at depth 0 (exactness on these binaries) and 2.
#  3. The merge gates on the shipped path: the release gate r2 --sanitize, EC1, the full suite.
#  4. E52 / E66: racecheck on the 3B prefill at 64 and 175 rows, then the whole 350 rows bounded by their fit (last:
#     long, accuracy-only). 5. pred_check.
# Invalidated by: a native source or build change (the stamps), the models, tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q42a; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX \
  CARTHAGE_GEMV_PF CARTHAGE_GEMV_PF_FORCE CARTHAGE_TRI1_NC1 OMP_PLACES OMP_PROC_BIND
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 42a stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ $st -eq 0 ] || { stamp "queue 42a stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }
D=$M/qwen2.5-0.5b-rtn-w4g64.cbin
REC=research/x5/results/forensics/ec1v1_20261106_225319.json

preflight --models "qwen2.5-0.5b-rtn-w4g64 qwen2.5-1.5b-m0 qwen2.5-3b-m0"

# 0. only new symbols (every existing kernel's SASS is r2's)
step "kernels vs r2: NEW symbols only" kernels_r2.log bash -c \
  'o=$(python3 tools/release_gate.py kernels r2); echo "$o"; [ -n "$o" ] && ! echo "$o" | grep -v ": NEW "'
gate "kernels vs r2"
# shellcheck disable=SC2086  # QL_AREA is a list of paths
step "pytest area (CPU): inventory, PF SASS, launch roles, queue lib" fast_tests.log $L timeout "$(T "pytest area (CPU)" \
  --default 900)" python3 tools/run_suite.py "$R/area_cpu" --files $QL_AREA tests/test_gemv_pf_sass.py \
  tests/test_cost_model.py tests/test_queue_lib.py tests/test_pred_check.py tests/test_gate_plan.py
gate "CPU area tests"

# 1. correctness
step "pytest GPU: GEMV reference x9 settings (PF depths forced), dispatch kernels" gpu_tests.log $L timeout "$(T \
  "pytest GPU area" --default 3600)" python3 tools/run_suite.py "$R/area_gpu" --files tests/test_gemv_nc_exact.py \
  tests/test_dispatch_kernels.py
idle || busy; gate "GEMV reference / dispatch kernels"
# [calc] queue 41: the 0.5B vprof took 5 s (memcheck) to 126 s (racecheck); test_gemv_ref is smaller. The deepest ring
# gets racecheck / synccheck (the PF loop touches no shared memory; the reduction is the plain kernel's)
for d in 1 2 3; do
  tools="memcheck initcheck"; [ $d = 3 ] && tools="memcheck initcheck racecheck synccheck"
  for tool in $tools; do
    step "compute-sanitizer $tool on test_gemv_ref, PF depth $d forced" sanref_d${d}_$tool.log env CARTHAGE_GEMV_PF=$d \
      CARTHAGE_GEMV_PF_FORCE=1 $L timeout "$(T "sanref $tool" --default 1800)" compute-sanitizer --tool=$tool \
      --error-exitcode=99 build/test_gemv_ref
    grep -h "SUMMARY" "$R/sanref_d${d}_$tool.log" | sed 's/^/   /' >> "$LOG"
    idle || busy
    # forced: an instrumented binary may answer the occupancy query differently (E69; Codex r2 #1)
    step "compute-sanitizer $tool on the 0.5B decode, PF depth $d forced" san05_d${d}_$tool.log env CARTHAGE_GEMV_PF=$d \
      CARTHAGE_GEMV_PF_FORCE=1 $L \
      timeout "$(T "san05 $tool" --default 4034)" compute-sanitizer --tool=$tool --error-exitcode=99 \
      build/carthage-native vprof "$D" 1 3 same 128
    grep -h "SUMMARY\|GEMV PF" "$R/san05_d${d}_$tool.log" | sed 's/^/   /' >> "$LOG"
    idle || busy
  done
done
gate "sanitizers (PF forced / per depth)"
unset VRAM_KILL_MB

# 2. timed rows: nothing else runs
A="--arm d0: --arm d1:CARTHAGE_GEMV_PF=1 --arm d2:CARTHAGE_GEMV_PF=2 --arm d3:CARTHAGE_GEMV_PF=3"
settle || st=1  # a disturbed host fails the queue's rc; the row still runs, labelled (Codex r2 #2)
# shellcheck disable=SC2086  # A is a list of arguments
step "G164 v2: 0.5B one-row decode A/B over PF depths 0-3 (x5)" ab_0.5b.log $L timeout "$(T "g164 ab" --default 1800)" \
  python3 research/n5/g164_ab.py "$D" "$R/ab_0.5b.json" --reps 5 $A
idle || busy
settle || st=1  # a disturbed host fails the queue's rc; the row still runs, labelled (Codex r2 #2)
step "G164 v2: 1.5B A/B, PF declined vs forced (the residency rule)" ab_1.5b.log $L timeout "$(T "g164 ab 1.5b" \
  --default 1800)" python3 research/n5/g164_ab.py "$M/qwen2.5-1.5b-m0.cbin" "$R/ab_1.5b.json" --reps 5 --arm d0: \
  --arm d1:CARTHAGE_GEMV_PF=1 --arm d1f:CARTHAGE_GEMV_PF=1,CARTHAGE_GEMV_PF_FORCE=1
idle || busy
for c in d0:0:1 d1:1:1 d2:2:1 d3:3:1 v0:0:0 v2:2:0; do  # name : PF depth : TRI1_NC1 (G166: 0 runs V alone)
  IFS=: read -r n pf tri <<< "$c"
  settle || st=1
  step "profile 0.5b decode 128 ($n: PF $pf, TRI1_NC1 $tri)" prof_$n.log env CARTHAGE_GEMV_PF=$pf CARTHAGE_TRI1_NC1=$tri \
    $L timeout "$(T "profile decode" --default 1800)" python3 tools/profile_decode.py "$D" --tool nsys --mode decodeprof \
    --context 128 --iterations 128 --name q42a/0.5b_${n}_128
  idle || busy
  step "launch table 0.5b 128 ($n)" table_$n.log python3 tools/launch_table.py profiles/q42a/0.5b_${n}_128 "$D"
done
for cfg in d0 d2; do
  settle || st=1
  step "lookup_bench 3b heldout -7:0:3 ($cfg)" lookup_bench_$cfg.log env CARTHAGE_GEMV_PF=${cfg#d} $L timeout "$(T \
    "lookup_bench 3b heldout" --default 1800)" python3 tools/lookup_bench.py "$M/qwen2.5-3b-m0.cbin" \
    research/n5/a18/prompts_heldout.json "$R/lookup_bench_$cfg.json" --config=-7:0:3 --draft "$D" --reps 3
  grep "^aggregate" "$R/lookup_bench_$cfg.log" | sed 's/^/   /' >> "$LOG"
  idle || busy
done
gate "timed rows / lookup_bench exactness"

# 3. the merge gates (the shipped path: PF off)
export VRAM_KILL_MB=3400
g0=$(date +%s)
step "release gate r2 --sanitize (byte-identical, shipped rows, E53's C ABI case)" release_gate.log $L timeout \
  "$(T " --sanitize" --default 6118)" python3 tools/release_gate.py check r2 --sanitize
echo "gate seconds: $(( $(date +%s) - g0 ))" > "$R/gate_seconds.txt"
idle || busy; gate "release gate"
step "EC1 v1 validator (the library was rebuilt)" ec1v1.log $L timeout "$(T "EC1 v1")" python3 tools/ec1v1_validate.py
idle || busy; gate "EC1"
step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy  # no gate: E52's racecheck below tests the 3B prefill, which no change of this branch touches, so its
              # evidence stands whatever the suite says (queue 41's suite failure was E65's inventory); st stays 1

# 4. E66: racecheck on the 3B prefill at 64 and 175 rows (half the case), a + b x rows, the whole 350 rows at 2 x the
# fit; a slope that is not positive cannot be extrapolated, so the step gets its maximum (4 h), logged
: > "$R/e52_race_calibration.txt"  # a rerun in this directory must not append to the fit's two rows (Codex r1 #6)
for p in 64 175; do
  t0=$(date +%s)
  step "E66: racecheck calibration, 3B prefill $p rows" e52_race_p$p.log $L timeout "$(T "e52 racecheck p$p" --default 7200)" \
    compute-sanitizer --tool=racecheck --error-exitcode=99 python3 research/n5/e52_case.py $REC "$M/qwen2.5-3b-m0.cbin" 1 \
    "$R/e52_race_p$p.json" 0 $p
  echo "$p $(( $(date +%s) - t0 ))" >> "$R/e52_race_calibration.txt"
  grep -h "SUMMARY" "$R/e52_race_p$p.log" | sed 's/^/   /' >> "$LOG"
  idle || busy
done
B=$(python3 -c "
(p1, t1), (p2, t2) = [map(int, l.split()) for l in open('$R/e52_race_calibration.txt')]
b = (t2 - t1) / (p2 - p1)
print(int(2 * (t1 + b * (350 - p1))) if b > 0 else 14400)" 2>> "$R/timeouts.log" || echo 14400)
echo "e52 racecheck 350: bound $B s from $(tr '\n' ' ' < "$R/e52_race_calibration.txt")" >> "$R/timeouts.log"
step "E52: racecheck on the 3B prefill (350 rows, steps 0)" e52_race_350.log $L timeout "$B" \
  compute-sanitizer --tool=racecheck --error-exitcode=99 python3 research/n5/e52_case.py $REC "$M/qwen2.5-3b-m0.cbin" 1 \
  "$R/e52_race_350.json" 0
grep -h "SUMMARY" "$R/e52_race_350.log" | sed 's/^/   /' >> "$LOG"
idle || busy
step "predicted vs measured: queue 42a" pred_check_q42a.log python3 tools/pred_check.py research/n5/predictions/q42a.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q42a.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 42a done (rc $st)"; exit $st
