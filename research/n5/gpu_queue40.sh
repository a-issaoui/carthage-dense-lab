#!/bin/bash
# N5 queue 40 (2026-11-06): research/n17-per-launch-model, E52 first (correctness before speed): queue 39's X-DET on
# the 3B (a 350-token fresh prefill at align 512 without reuse, research/x5/results/forensics/ec1v1_20261106_225319.json).
# The two hypotheses, each with a deterministic test:
#  (b) a VRAM bit error (no ECC; only the 3B fills the high addresses): research/n5/vram_test.py over the free memory
#      (3.49 GB of 3.72), 7 patterns (constant, address-dependent, hashed), 150 passes (~10 min, the card warm).
#  (a) a race / uninitialised read on a 3B path: compute-sanitizer initcheck and racecheck on that exact prompt
#      (research/n5/e52_case.py N = 1; OpenMP unbound, E57), then the case x300 in one engine against its reference.
# Then tests/test_ec1v1_reuse.py again on the same binaries (queue 35b's precedent for an X-DET suite failure).
# Invalidated by: a native source or build change (the stamps), the 3B model.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q40; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX OMP_PLACES OMP_PROC_BIND
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 40 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
REC=research/x5/results/forensics/ec1v1_20261106_225319.json

preflight --models "qwen2.5-3b-m0 qwen2.5-1.5b-m0" --kernels r2

unset VRAM_KILL_MB  # the memory test fills the card on purpose
step "E52 (b): VRAM pattern test, 150 passes" vram.log $L timeout "$(T "vram test" --default 3600)" \
  python3 research/n5/vram_test.py 150 "$R/vram.json"
idle || busy
export VRAM_KILL_MB=3400
for tool in initcheck racecheck; do
  step "E52 (a): compute-sanitizer $tool on the 3B case" sanitize_$tool.log $L timeout "$(T "e52 sanitize $tool" --default 7200)" \
    compute-sanitizer --tool=$tool --error-exitcode=99 python3 research/n5/e52_case.py $REC "$M/qwen2.5-3b-m0.cbin" 1 "$R/sanitize_$tool.json"
  grep -h "ERROR SUMMARY" "$R/sanitize_$tool.log" | sed 's/^/   /' >> "$LOG"
  idle || busy
done
step "E52: the 3B case x300 in one engine" case_x300.log $L timeout "$(T "e52 case x300" --default 3600)" \
  python3 research/n5/e52_case.py $REC "$M/qwen2.5-3b-m0.cbin" 300 "$R/case_x300.json"
idle || busy
unset VRAM_KILL_MB
step "EC1 again (tests/test_ec1v1_reuse.py, same binaries)" ec1.log $L timeout "$(T "ec1 again" --default 3600)" \
  python3 tools/run_suite.py "$R/ec1" --files tests/test_ec1v1_reuse.py
idle || busy
step "predicted vs measured: queue 40" pred_check_q40.log python3 tools/pred_check.py research/n5/predictions/q40.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q40.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 40 done (rc $st)"; exit $st
