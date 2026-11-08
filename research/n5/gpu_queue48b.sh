#!/bin/bash
# N5 queue 48b (2026-11-08): queue 48's steps its EC1 stop skipped, on the same binaries (the stamps match queue 48's:
# 1da9578's native tree; this branch since changed only tests and tools). Queue 48's kernels, CPU / GPU areas, the W6
# decode A/B and the release gate r2 --sanitize (38 checks, PASS) stay valid and are not re-run. Folded in:
#  E52  EC1 again (its third X-DET, 3B 'LCP 512 align 64 (k 512)', the reused request the outlier), now with the replay
#       forensics: a mismatching reused request is replayed twice and its layer trace compared mark by mark.
#  E87  the HB GEMM's speed, which queue 48's decodeprof capture could not see (its range is decode only): the W6
#       artifact's 512-row prefill (prefillprof, 3 repetitions) under nsys, r2 vs the candidate, interleaved; the HB
#       GEMM's ratio over the SASS-identical W4 / W8 kernels of the same capture (kernel_ab's control). Timed.
# Then the full suite and pred_check. Fail fast: preflight, the CPU area, the timed A/B, EC1, the suite.
# Invalidated by: a native source or build change (the stamps), the models, tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q48b; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX \
  CARTHAGE_GEMV_PF CARTHAGE_GEMV_PF_FORCE CARTHAGE_TRI1_NC1 CARTHAGE_MAX_LEN OMP_PLACES OMP_PROC_BIND
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 48b stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 48b stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }

preflight --models "qwen2.5-0.5b-rtn-w4g64 qwen2.5-1.5b-m0 qwen2.5-1.5b-m0h8 qwen2.5-1.5b-w4g64-v8-vdown-head8 qwen2.5-3b-m0 qwen3-0.6b-head-w4g256-prod-gptq qwen3-0.6b-gptq-had qwen3-0.6b-w8g128-had qwen3-0.6b-head-w4g256-v4wide13-gu128safe13 qwen3-0.6b-head-w4g256-v4wide13-gu128safe13-down6"

# shellcheck disable=SC2086  # QL_AREA is a list of paths
step "pytest area (CPU)" fast_tests.log timeout "$(T "pytest area (CPU)" --default 900)" python3 tools/run_suite.py \
  "$R/area_cpu" --files $QL_AREA tests/test_kernel_ab.py  # the EC1 file's CPU tests run in EC1 (run_suite takes files)
gate "CPU area tests"

# E87: the HB GEMM in the W6 artifact's prefill (timed: nothing else runs)
W6=qwen3-0.6b-head-w4g256-v4wide13-gu128safe13-down6
QENV="CARTHAGE_PAIR_SILUFUSE=1 CARTHAGE_O_RESFUSE=1 CARTHAGE_HEAD_ARGMAX=1 CARTHAGE_TRW1=1"
mkdir -p profiles/q48b
for i in 1 2; do
  for b in r2 new; do
    exe=$PWD/build/carthage-native; [ $b = r2 ] && exe=$PWD/releases/r2/carthage-native
    p=profiles/q48b/w6pf_${b}_$i; rm -f "$p".*  # a failed capture leaves nothing for kernel_ab to read (Codex r1 #2)
    # shellcheck disable=SC2086  # QENV is a list of assignments
    step "profile W6 prefill $b $i" prof_w6pf_${b}_$i.log env $QENV $L timeout "$(T "nsys prefill" --default 900)" \
      bash -c "nsys profile --force-overwrite=true --trace=cuda --sample=none --output $p $exe prefillprof $M/$W6.cbin \
      512 3 && nsys stats --force-export=true --report cuda_gpu_kern_sum --format csv $p.nsys-rep > $p.kernels.csv"
    idle || busy
  done
done
rm -f "$R/kernel_ab_w6pf.json"  # a refused comparison leaves nothing for pred_check (Codex r1 #3)
step "kernel A/B: the HB GEMM in prefill, candidate / r2, over the identical kernels" kernel_ab_w6pf.log python3 \
  tools/kernel_ab.py --kernel "_hb_kernel" --base profiles/q48b/w6pf_r2_1 profiles/q48b/w6pf_r2_2 \
  --cand profiles/q48b/w6pf_new_1 profiles/q48b/w6pf_new_2 --out "$R/kernel_ab_w6pf.json"
grep -E "total over|other kernels" "$R/kernel_ab_w6pf.log" | sed 's/^/   /' >> "$LOG"

step "EC1 v1 validator (queue 48's EC1 stopped on E52's X-DET)" ec1v1.log $L timeout "$(T "EC1 v1")" \
  python3 tools/ec1v1_validate.py
idle || busy; gate "EC1"
step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 48b" pred_check_q48b.log python3 tools/pred_check.py research/n5/predictions/q48b.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q48b.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 48b done (rc $st)"; exit $st
