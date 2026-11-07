#!/bin/bash
# N5 queue 41 (2026-11-07): research/n18-gemv-prefetch. G164's prefetching one-row GEMV (qgemv2_pf_kernel) and G165's
# TRI with q / k at NC 1 (qgemv2_tri_nc1_kernel): new symbols only, release_gate kernels r2 lists nothing but NEW lines.
# Both are byte_identical by construction; on the GTX 1650 they launch on the 0.5B draft only (dispatch.json). With E52
# (X-DET, correctness first) and E62 (racecheck sized by a calibration). Fail fast:
#  0. Preflight; the kernels vs r2 (NEW only); the CPU area tests.
#  1. Correctness: the GEMV reference (6 settings, TRI at the 0.5B shape, E63's poisoned outputs), the dispatch kernels
#     (nsys: what launches), compute-sanitizer x4 on the 0.5B's decode (the new kernels on their real shapes; the gate's
#     cases never run them, the E53 class), the release gate r2 --sanitize, EC1.
#  2. E52: the 3B prefill alone x3000 (the scope every event diverged in) and racecheck's calibration at 24 / 48 rows.
#  3. Timed (the host stays quiet): the 0.5B vprof A/B (base / g165 / pf / both, interleaved x5), an nsys capture +
#     D19's launch table (PF's own per-SM rate), the 3B hybrid lookup_bench held-out, base vs default.
#  4. The full suite; 5. E52's racecheck on the whole 350-row prefill, bounded by 2) (long, accuracy-only: last).
# Invalidated by: a native source or build change (the stamps), the models, tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q41; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX \
  CARTHAGE_GEMV_PF CARTHAGE_TRI1_NC1 OMP_PLACES OMP_PROC_BIND
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 41 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ $st -eq 0 ] || { stamp "queue 41 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }
D=$M/qwen2.5-0.5b-rtn-w4g64.cbin
REC=research/x5/results/forensics/ec1v1_20261106_225319.json

preflight --models "qwen2.5-0.5b-rtn-w4g64 qwen2.5-1.5b-m0 qwen2.5-3b-m0"

# 0. only new symbols (every existing kernel's SASS is r2's)
step "kernels vs r2: NEW symbols only" kernels_r2.log bash -c \
  'o=$(python3 tools/release_gate.py kernels r2); echo "$o"; [ -n "$o" ] && ! echo "$o" | grep -v ": NEW "'
gate "kernels vs r2"
step "pytest area (CPU): SASS order, dispatch table, register" fast_tests.log $L timeout "$(T "pytest area (CPU)" \
  --default 900)" python3 tools/run_suite.py "$R/area_cpu" --files tests/test_gemv_pf_sass.py tests/test_dispatch_table.py \
  tests/test_fixes_register.py tests/test_gate_plan.py
gate "CPU area tests"

# 1. correctness
step "pytest GPU: GEMV reference x6 settings, dispatch kernels" gpu_tests.log $L timeout "$(T "pytest GPU area" \
  --default 3600)" python3 tools/run_suite.py "$R/area_gpu" --files tests/test_gemv_nc_exact.py tests/test_dispatch_kernels.py
idle || busy; gate "GEMV reference / dispatch kernels"
# the new kernels on their real shapes: the 0.5B's 128-row prefill and 3 one-row steps ([calc] <= E57's 0.6B C ABI case,
# 2,017 s racecheck / 104 s memcheck at 256 rows; the bound 2 x the racecheck)
for tool in memcheck initcheck racecheck synccheck; do
  step "compute-sanitizer $tool on the 0.5B decode (PF + TRI NC 1)" san05_$tool.log $L timeout \
    "$(T "san05 $tool" --default 4034)" compute-sanitizer --tool=$tool --error-exitcode=99 build/carthage-native vprof "$D" 1 3 same 128
  grep -h "SUMMARY" "$R/san05_$tool.log" | sed 's/^/   /' >> "$LOG"
  idle || busy
done
gate "sanitizers on the 0.5B"
g0=$(date +%s)
step "release gate r2 --sanitize (byte-identical, shipped rows, E53's C ABI case)" release_gate.log $L timeout \
  "$(T " --sanitize" --default 6118)" python3 tools/release_gate.py check r2 --sanitize
echo "gate seconds: $(( $(date +%s) - g0 ))" > "$R/gate_seconds.txt"
idle || busy; gate "release gate"
step "EC1 v1 validator (the library was rebuilt)" ec1v1.log $L timeout "$(T "EC1 v1")" python3 tools/ec1v1_validate.py
idle || busy; gate "EC1"

# 2. E52: the prefill alone ([calc] ~0.45 s each from queue 40's x300, 390 s less 64 decode steps), then the calibration
step "E52: the 3B prefill alone x3000" e52_prefill_x3000.log $L timeout "$(T "e52 prefill x3000" --default 3600)" \
  python3 research/n5/e52_case.py $REC "$M/qwen2.5-3b-m0.cbin" 3000 "$R/e52_prefill_x3000.json" 0
idle || busy
for p in 24 48; do  # [calc] 2,017 s x 5 (3.1 B / 0.6 B parameters) x p / 256 rows; the bound 2 x that at 48
  t0=$(date +%s)
  step "E62: racecheck calibration, 3B prefill $p rows" e52_race_p$p.log $L timeout "$(T "e52 racecheck p$p" --default 3800)" \
    compute-sanitizer --tool=racecheck --error-exitcode=99 python3 research/n5/e52_case.py $REC "$M/qwen2.5-3b-m0.cbin" 1 \
    "$R/e52_race_p$p.json" 0 $p
  echo "$p $(( $(date +%s) - t0 ))" >> "$R/e52_race_calibration.txt"
  grep -h "SUMMARY" "$R/e52_race_p$p.log" | sed 's/^/   /' >> "$LOG"
  idle || busy
done
unset VRAM_KILL_MB

# 3. timed rows: nothing else runs
step "G164 / G165: 0.5B one-row decode A/B (base / g165 / pf / both x5)" ab_0.5b.log $L timeout "$(T "g164 ab" \
  --default 1800)" python3 research/n5/g164_ab.py "$D" "$R/ab_0.5b.json" --reps 5
idle || busy
step "profile 0.5b decode 128 (PF + TRI NC 1)" prof_0.5b.log $L timeout "$(T "profile decode" --default 1800)" \
  python3 tools/profile_decode.py "$D" --tool nsys --mode decodeprof --context 128 --iterations 128 --name q41/0.5b_def_128
idle || busy
s0=$st
step "launch table 0.5b 128" table_0.5b.log python3 tools/launch_table.py profiles/q41/0.5b_def_128 "$D"
st=$s0  # a launch order the table does not know is a finding to read (tools/launch_table.py roles), not a failed run
for cfg in base default; do
  if [ $cfg = base ]; then E="CARTHAGE_GEMV_PF=0 CARTHAGE_TRI1_NC1=0"; else E=""; fi  # base: master's launches
  step "lookup_bench 3b heldout -7:0:3 ($cfg)" lookup_bench_$cfg.log env $E $L timeout "$(T "lookup_bench 3b heldout" \
    --default 1800)" python3 tools/lookup_bench.py "$M/qwen2.5-3b-m0.cbin" research/n5/a18/prompts_heldout.json \
    "$R/lookup_bench_$cfg.json" --config=-7:0:3 --draft "$D" --reps 3
  grep "^aggregate" "$R/lookup_bench_$cfg.log" | sed 's/^/   /' >> "$LOG"
  idle || busy
done
gate "lookup_bench (exactness)"

# 4. the full suite
step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy

# 5. E52's racecheck on the whole prefill: a + b x rows fitted on the calibration, at 350 rows, x2
B=$(python3 -c "
import sys
(p1, t1), (p2, t2) = [map(int, l.split()) for l in open('$R/e52_race_calibration.txt')]
b = (t2 - t1) / (p2 - p1); print(int(2 * (t1 + b * (350 - p1))))" 2>> "$R/timeouts.log" || echo none)
echo "e52 racecheck 350: bound $B s from $(tr '\n' ' ' < "$R/e52_race_calibration.txt")" >> "$R/timeouts.log"
export VRAM_KILL_MB=3400
step "E52: racecheck on the 3B prefill (350 rows, steps 0)" e52_race_350.log $L timeout "$B" \
  compute-sanitizer --tool=racecheck --error-exitcode=99 python3 research/n5/e52_case.py $REC "$M/qwen2.5-3b-m0.cbin" 1 \
  "$R/e52_race_350.json" 0
grep -h "SUMMARY" "$R/e52_race_350.log" | sed 's/^/   /' >> "$LOG"
idle || busy
step "predicted vs measured: queue 41" pred_check_q41.log python3 tools/pred_check.py research/n5/predictions/q41.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q41.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 41 done (rc $st)"; exit $st
