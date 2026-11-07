#!/bin/bash
# N5 queue 43 (2026-11-07): research/n19-launch-plan's gate (Phase A): the PF default at depth 1 (G164; the 0.6B W4 is new
# to it), ABI 12's pass-structure counters (E68), the launch plan by capture (H28), and the drills Phase A carries.
# Fail fast:
#  0. Preflight; the kernels vs r2 (NEW only: the default flip changes no SASS); the CPU area.
#  1. Correctness: the GEMV reference (each PF depth forced), dispatch kernels, the plan == 13 captures on record,
#     ABI 12's token identity, the wrapper.
#  2. H28 at M > 1: plans at 2 / 4 / 8 / 16 rows on four models against nsys vprof captures (16 rows: eager, E75's check).
#  3. Timed, the host settled first (E67): the 0.6B W4 / W8 and the 0.5B one-row A/B, depth 0 vs the default (an empty
#     arm is depth 1 now: E72's note); the 3B hybrid interleaved (tools/lookup_ab.py, E71) depth 0 vs 1, counters exact;
#     G139's feasibility toy (grid barrier, the 0.5B's GEMV chain three ways).
#  4. Drills (ncu fixes its own clocks: ratios only): D19's o / down at depth 0 vs 1 (stalls, DRAM, source counters);
#     D20's attention bytes on the 0.5B at context 1,024 / 4,096 (DRAM vs L2 -> L1).
#  5. The merge gates: the release gate r2 --sanitize (host code + the C ABI changed), EC1, the full suite. 6. pred_check.
# Invalidated by: a native source or build change (the stamps), the models, tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q43; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX \
  CARTHAGE_GEMV_PF CARTHAGE_GEMV_PF_FORCE CARTHAGE_TRI1_NC1 OMP_PLACES OMP_PROC_BIND
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 43 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ $st -eq 0 ] || { stamp "queue 43 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }
D=$M/qwen2.5-0.5b-rtn-w4g64.cbin
W4=$M/qwen3-0.6b-head-w4g256-prod-gptq.cbin; W8=$M/qwen3-0.6b-w8g128-had.cbin

preflight --models "qwen2.5-0.5b-rtn-w4g64 qwen2.5-1.5b-m0 qwen2.5-3b-m0 qwen3-0.6b-head-w4g256-prod-gptq qwen3-0.6b-w8g128-had"

# 0. only new symbols (every existing kernel's SASS is r2's)
step "kernels vs r2: NEW symbols only" kernels_r2.log bash -c \
  'o=$(python3 tools/release_gate.py kernels r2); echo "$o"; [ -n "$o" ] && ! echo "$o" | grep -v ": NEW "'
gate "kernels vs r2"
# shellcheck disable=SC2086  # QL_AREA is a list of paths
step "pytest area (CPU): inventory, lookup_ab, g164_ab, plan_vs_capture, pred_check" fast_tests.log $L timeout "$(T \
  "pytest area (CPU)" --default 900)" python3 tools/run_suite.py "$R/area_cpu" --files $QL_AREA tests/test_lookup_ab.py \
  tests/test_g164_ab.py tests/test_plan_vs_capture.py tests/test_pred_check.py tests/test_spec_sim.py \
  tests/test_gemv_pf_sass.py tests/test_queue_lib.py tests/test_gate_plan.py
gate "CPU area tests"

# 1. correctness
step "pytest GPU: GEMV reference x9, dispatch kernels, plan == captures, ABI 12, wrapper" gpu_tests.log $L timeout "$(T \
  "pytest GPU area" --default 3600)" python3 tools/run_suite.py "$R/area_gpu" --files tests/test_gemv_nc_exact.py \
  tests/test_dispatch_kernels.py tests/test_launch_plan.py tests/test_dense_draft.py tests/test_verify_stats.py \
  tests/test_native_dense_wrapper.py
idle || busy; gate "GPU area tests"

# 2. H28 at M > 1 (accuracy-only: captures under nsys are not timed rows)
mkdir -p profiles/q43
for spec in 0.5b:qwen2.5-0.5b-rtn-w4g64 0.6b:qwen3-0.6b-head-w4g256-prod-gptq 1.5b:qwen2.5-1.5b-m0 3b:qwen2.5-3b-m0; do
  IFS=: read -r m f <<< "$spec"
  for rows in 2 4 8 16; do
    step "plan $m $rows rows" plan_${m}_$rows.log bash -c "$L build/carthage-native plan $M/$f.cbin $rows > profiles/q43/${m}_r${rows}.plan.json"
    step "profile $m vprof $rows rows" prof_${m}_$rows.log $L timeout "$(T "profile vprof" --default 1800)" python3 \
      tools/profile_decode.py "$M/$f.cbin" --tool nsys --mode vprof --rows $rows --context 128 --iterations 128 \
      --name q43/${m}_r${rows}
    idle || busy
    # the timing table is informational here: eager passes (16 rows) jitter past its steady rule (E76)
    python3 tools/launch_table.py profiles/q43/${m}_r${rows} "$M/$f.cbin" > "$R/table_${m}_$rows.log" 2>&1
    step "plan == capture $m $rows rows" pvc_${m}_$rows.log python3 tools/plan_vs_capture.py \
      profiles/q43/${m}_r${rows}.plan.json profiles/q43/${m}_r${rows}.sqlite
    python3 tools/plan_vs_capture.py --exact-regs profiles/q43/${m}_r${rows}.plan.json \
      profiles/q43/${m}_r${rows}.sqlite > "$R/regs_${m}_$rows.json"
  done
done
python3 - "$R" <<'EOF' >> "$R/pvc_summary.log" 2>&1
import glob, json, sys
r = sys.argv[1]
fails = sum("plan == capture" not in open(f).read() for f in glob.glob(f"{r}/pvc_[0-9]*.log")  # not pvc_summary.log, being written (N5 E79))
regs = {f.rsplit("regs_", 1)[1][:-5]: json.load(open(f)) for f in glob.glob(f"{r}/regs_*.json")}
json.dump({"pvc_failures": fails, "cases": len(regs), "all_round_up": all(v["all_round_up"] for v in regs.values()),
           "differ_at_or_above_16": sum(v["at_or_above_16"] for v in regs.values())}, open(f"{r}/pvc_summary.json", "w"))
EOF
gate "plans == captures at M > 1"

# 3. timed rows: nothing else runs
for spec in 0.6b_w4:$W4 0.6b_w8:$W8 0.5b:$D; do
  IFS=: read -r m f <<< "$spec"
  settle || st=1  # a disturbed host fails the queue's rc; the row still runs, labelled
  step "G164 default: $m one-row decode A/B, depth 0 vs 1 (x5)" ab_$m.log $L timeout "$(T "g164 ab" --default 1800)" \
    python3 research/n5/g164_ab.py "$f" "$R/ab_$m.json" --reps 5 --arm d0:CARTHAGE_GEMV_PF=0 --arm d1:
  idle || busy
done
settle || st=1
step "E71: 3B hybrid -7:0:3 held-out, depth 0 vs 1 interleaved (4 rounds)" lookup_ab.log $L timeout "$(T "lookup_ab 3b" \
  --default 3600)" python3 tools/lookup_ab.py "$M/qwen2.5-3b-m0.cbin" research/n5/a18/prompts_heldout.json "$R/lookup_ab" \
  --arm d0:CARTHAGE_GEMV_PF=0 --arm d1: --rounds 4 --config=-7:0:3 --draft "$D"
idle || busy
step "build the G139 toy" g139_build.log nvcc -O3 -std=c++17 -arch=sm_75 -o build/g139_feas research/n5/g139_feas.cu
settle || st=1
step "G139: grid barrier" g139_barrier.log $L build/g139_feas barrier
idle || busy
settle || st=1
step "G139: the 0.5B's GEMV chain (graph / persistent / persistent + L2 prefetch)" g139_chain.log $L \
  build/g139_feas chain 1152x896,896x896,9728x896,896x4864 24
idle || busy
python3 - "$R" <<'EOF' >> "$R/g139_summary.log" 2>&1
import json, sys
r = sys.argv[1]
c = next(json.loads(s) for s in open(f"{r}/g139_chain.log") if s.startswith('{"mode": "chain"'))
best = max(c["persistent"], key=lambda p: p["pf"]["share"])
json.dump({"graph_share": c["graph"]["share"], "best_pf_share": best["pf"]["share"], "best_blocks_per_sm": best["blocks_per_sm"],
           "best_plain_share": max(p["plain"]["share"] for p in c["persistent"]),
           "us_per_barrier_1bps": c["persistent"][0]["us_per_barrier"]}, open(f"{r}/g139_summary.json", "w"))
EOF
gate "timed rows / lookup_ab exactness"

# 4. drills (ncu: ratios only)
MET="gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,smsp__warps_active.avg.pct_of_peak_sustained_active,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio,smsp__issue_active.avg.pct_of_peak_sustained_active,launch__grid_size,launch__registers_per_thread"
for pf in 0 1; do
  step "ncu D19 drill 0.5B GEMVs, PF $pf" ncu_pf$pf.log env CARTHAGE_GEMV_PF=$pf $L timeout "$(T "ncu drill" --default 1800)" \
    python3 tools/profile_decode.py "$D" --tool ncu --mode vprof --rows 1 --context 128 --iterations 1 --kernel "regex:qgemv2" \
    --launch-count 130 --section WarpStateStats --section SchedulerStats --section SourceCounters --metrics "$MET" \
    --name q43/ncu_pf$pf
  idle || busy
  step "ncu D19 drill summary PF $pf" ncu_sum_pf$pf.log python3 tools/ncu_metrics.py "profiles/q43/ncu_pf$pf.details.csv" \
    --all --metrics "$MET" --out "$R/ncu_pf$pf.json"
done
AMET="gpu__time_duration.sum,dram__bytes_read.sum,lts__t_sectors_srcunit_tex_op_read.sum,launch__grid_size"
for ctx in 1024 4096; do
  step "ncu D20 attention 0.5B ctx $ctx" ncu_att_$ctx.log $L timeout "$(T "ncu attention" --default 1800)" python3 \
    tools/profile_decode.py "$D" --tool ncu --mode vprof --rows 1 --context $ctx --iterations 1 \
    --kernel "regex:decode_attention" --launch-count 24 --metrics "$AMET" --name q43/ncu_att_$ctx
  idle || busy
  step "ncu D20 attention summary ctx $ctx" ncu_att_sum_$ctx.log python3 tools/ncu_metrics.py \
    "profiles/q43/ncu_att_$ctx.details.csv" --all --total --metrics "$AMET" --out "$R/ncu_att_$ctx.json"
done

# 5. the merge gates (the shipped path: PF depth 1)
g0=$(date +%s)
step "release gate r2 --sanitize (byte-identical, shipped rows, E53's C ABI case)" release_gate.log $L timeout \
  "$(T " --sanitize" --default 6118)" python3 tools/release_gate.py check r2 --sanitize
echo "gate seconds: $(( $(date +%s) - g0 ))" > "$R/gate_seconds.txt"
idle || busy; gate "release gate"
step "EC1 v1 validator (the library was rebuilt)" ec1v1.log $L timeout "$(T "EC1 v1")" python3 tools/ec1v1_validate.py
idle || busy; gate "EC1"
step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 43" pred_check_q43.log python3 tools/pred_check.py research/n5/predictions/q43.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q43.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 43 done (rc $st)"; exit $st
