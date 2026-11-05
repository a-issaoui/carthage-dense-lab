#!/bin/bash
# N5 queue 25 (2026-11-05): research/n9-harness. No engine source or build changed since r2 (the stamps; the kernels =
# r2's at preflight), so the release gate stands. The first queue on research/n5/queue_lib.sh (E43 / E44 / E40). Fail fast:
#  0. Preflight (queue_lib): clean tree (tools/tree_check.py), the lock shared with the original tree, the stamps,
#     test_dt1_ref fresh, the 1.5B / 3B pinned in research/n5/models.sha256, kernels = r2's, no foreign GPU process.
#  1. D18d: where DT1's short class idles. ncu of one decode token at 128, DT1 (the table) vs kv1_quant (CARTHAGE_DT1F=0),
#     both models: per-SM active cycles (max / avg), elapsed cycles (GPC and SM), CTAs and warps launched. H-tail (the
#     last-arriving block's merge runs while the other SMs are empty) predicts that the busiest SM is active for most of
#     the kernel: sm__cycles_active.max / gpc__cycles_elapsed.max >= 0.8; H-launch (dispatch / teardown outside any
#     SM's work) predicts it is not (<= 0.6). The summary is tools/ncu_metrics.py (E45: no inline summarizer).
#  2. E40 / E44 live (host quiet): decodebench 128, both models, the table only, 3 rounds; its report must carry the
#     pinned hashes and the device state and refuse no row (tools/bench_meta_check.py); tok/s repeats queue 19b's.
#  3. The full suite on the merge tree. 4. tools/pred_check.py on q25.json.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q25; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 25 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }

preflight --models "qwen2.5-1.5b-m0 qwen2.5-3b-m0" --kernels r2

# 1. D18d's counters
MET="gpu__time_duration.sum,gpc__cycles_elapsed.max,sm__cycles_elapsed.max,sm__cycles_active.max,sm__cycles_active.avg"
MET="$MET,sm__ctas_launched.sum,smsp__warps_launched.sum"
for m in 1.5b 3b; do
  nl=$([ $m = 1.5b ] && echo 28 || echo 36)
  for v in def dt1f0; do
    x=""; k="dt1=decode_tiled_quant_kernel"
    [ $v = dt1f0 ] && { x="CARTHAGE_DT1F=0"; k="kv1=decode_attention_kv1_quant_kernel"; }
    # shellcheck disable=SC2086
    step "ncu D18d $m $v 128" ncu_d18d_${m}_$v.log env $x $L timeout "$(T "ncu D18d $m" --default 600)" \
      python3 tools/profile_decode.py "$M/qwen2.5-$m-m0.cbin" --tool ncu --mode decodeprof --context 128 --iterations 4 \
      --kernel "regex:decode_tiled_quant_kernel|decode_attention_kv1_quant_kernel" --launch-count $nl --metrics "$MET" \
      --name q25/ncu_d18d_${m}_$v
    idle || busy
    step "D18d summary $m $v" d18d_${m}_$v.log python3 tools/ncu_metrics.py "profiles/q25/ncu_d18d_${m}_$v.details.csv" \
      --kernel "$k" --metrics "$MET" --ratio busy_max=sm__cycles_active.max/gpc__cycles_elapsed.max \
      --ratio busy_avg=sm__cycles_active.avg/gpc__cycles_elapsed.max --out "$R/d18d_${m}_$v.json"
    sed 's/^/   /' "$R/d18d_${m}_$v.log" | cut -c1-300 >> "$LOG"
  done
done

# 2. E40 / E44 on real rows (host quiet: nothing else runs)
step "decodebench 128: the table, both models, 3 rounds (E40 / E44 live)" decodebench_128.log \
  bench $L timeout "$(T "decodebench 128" --default 1200)" python3 tools/bench_models.py "$M/qwen2.5-1.5b-m0.cbin" \
  "$M/qwen2.5-3b-m0.cbin" --mode decodebench --prompt 128 --tokens 256 --runs 3 --warmup 1 --variant def:CARTHAGE_DT1F_GB= \
  --out "$R/decodebench_128.json"
grep "tok/s" "$R/decodebench_128.log" | sed 's/^/   /' >> "$LOG"
idle || busy
step "E40 / E44: the report names its models and the device state" meta_check.log \
  python3 tools/bench_meta_check.py "$R/decodebench_128.json"
unset VRAM_KILL_MB

step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 25" pred_check_q25.log python3 tools/pred_check.py research/n5/predictions/q25.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q25.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 25 done (rc $st)"; exit $st
