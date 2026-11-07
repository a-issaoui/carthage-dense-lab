#!/bin/bash
# N5 queue 43b (2026-11-07): what queue 43 left unmeasured, on the same binaries (its release gate r2 --sanitize passed:
# reports/release/check-r2-ead8ee937cad.json, 34 checks, 0 differing, sanitizers clean; the stamps are unchanged).
#  0. Preflight; the kernels vs r2 (NEW only).
#  1. D20's attention bytes on the 0.5B at context 1,024 / 4,096 (ncu: DRAM vs L2 -> L1). Queue 43's two runs failed
#     before profiling: vprof needs context + rows <= CARTHAGE_MAX_LEN (default 1,024; N5 E77), now set to exactly that.
#  2. G139's toy again (3 s), without the barrier after the last stage (Codex r3 #2): one barrier fewer.
#  3. The merge gates queue 43 never reached (N5 E78): EC1, the full suite. 4. pred_check.
# A correctness gate reads its own step's rc (ql_rc), never the sticky st (E78).
# Invalidated by: a native source or build change (the stamps), the models, tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q43b; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX \
  CARTHAGE_GEMV_PF CARTHAGE_GEMV_PF_FORCE CARTHAGE_TRI1_NC1 CARTHAGE_MAX_LEN OMP_PLACES OMP_PROC_BIND
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 43b stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 43b stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }
D=$M/qwen2.5-0.5b-rtn-w4g64.cbin

preflight --models "qwen2.5-0.5b-rtn-w4g64"

step "kernels vs r2: NEW symbols only" kernels_r2.log bash -c \
  'o=$(python3 tools/release_gate.py kernels r2); echo "$o"; [ -n "$o" ] && ! echo "$o" | grep -v ": NEW "'
# ^ the tool exits 1 whenever a kernel differs, NEW included, so its rc cannot gate; an error prints nothing on stdout,
#   which the non-empty check refuses (E78: Codex q43b #2 refuted; the 13:16 run stopped on that 'fix')
gate "kernels vs r2"

# 1. D20 (ncu: its own clocks; bytes and sectors, not times)
AMET="gpu__time_duration.sum,dram__bytes_read.sum,lts__t_sectors_srcunit_tex_op_read.sum,launch__grid_size"
for ctx in 1024 4096; do
  step "ncu D20 attention 0.5B ctx $ctx" ncu_att_$ctx.log env CARTHAGE_MAX_LEN=$((ctx + 1)) $L timeout \
    "$(T "ncu attention" --default 1800)" python3 tools/profile_decode.py "$D" --tool ncu --mode vprof --rows 1 \
    --context $ctx --iterations 1 --kernel "regex:decode_attention" --launch-count 24 --metrics "$AMET" \
    --name q43b/ncu_att_$ctx
  idle || busy
  step "ncu D20 attention summary ctx $ctx" ncu_att_sum_$ctx.log python3 tools/ncu_metrics.py \
    "profiles/q43b/ncu_att_$ctx.details.csv" --all --total --metrics "$AMET" --out "$R/ncu_att_$ctx.json"
done

# 2. G139's toy (timed: the host settled first)
step "build the G139 toy" g139_build.log nvcc -O3 -std=c++17 -arch=sm_75 -o build/g139_feas research/n5/g139_feas.cu
settle || st=1
step "G139: the 0.5B's GEMV chain, no barrier after the last stage" g139_chain.log $L \
  build/g139_feas chain 1152x896,896x896,9728x896,896x4864 24
idle || busy
rm -f "$R/g139_summary.json"  # never a stale summary (Codex q43b #1)
python3 - "$R" <<'PYEOF' >> "$R/g139_summary.log" 2>&1 || st=1
import json, sys
r = sys.argv[1]
c = next(json.loads(s) for s in open(f"{r}/g139_chain.log") if s.startswith('{"mode": "chain"'))
best = max(c["persistent"], key=lambda p: p["pf"]["share"])
json.dump({"graph_share": c["graph"]["share"], "best_pf_share": best["pf"]["share"], "best_blocks_per_sm": best["blocks_per_sm"],
           "best_plain_share": max(p["plain"]["share"] for p in c["persistent"]),
           "us_per_barrier_1bps": c["persistent"][0]["us_per_barrier"]}, open(f"{r}/g139_summary.json", "w"))
PYEOF

# 3. the merge gates
step "EC1 v1 validator" ec1v1.log $L timeout "$(T "EC1 v1")" python3 tools/ec1v1_validate.py
idle || busy; gate "EC1"
step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 43b" pred_check_q43b.log python3 tools/pred_check.py research/n5/predictions/q43b.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q43b.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 43b done (rc $st)"; exit $st
