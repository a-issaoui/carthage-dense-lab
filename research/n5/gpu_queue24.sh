#!/bin/bash
# N5 queue 24 (2026-11-05): research/n8-dt1-short after queue 23. What changed since queue 23's tree (4089ce2): tools/queue_lint.py
# (E38), queue 23's offline ncu summary (E39), docs. No engine source or build changed (the stamps; tools/gate_plan.py
# 4089ce2 --merge: the register lint, test_queue_lint and the full suite), so queue 23's release gate r2 --sanitize and EC1
# stand and are not re-run. Fail fast first:
#  0. Preflight: exact commit, queue_lint on this script (E38), stamps, test_dt1_ref fresh, SASS = r2's, idle GPU.
#  1. D18c's stall drill: ncu of one decode token at 128, the short class's DT1 (the table) vs decode_attention_kv1_quant
#     (CARTHAGE_DT1F=0), both models: warp-stall reasons per issued instruction, latency per instruction, instructions
#     executed. H-code (the 2x larger SASS fetched on a cold L2) predicts DT1's no_instruction stall >= 1.5 x kv1's; H-chain
#     (the serial tile chain) predicts its long_scoreboard >= 1.5 x kv1's (FIXES D18c).
#  2. D18c's bound (host quiet): decodebench 256 / 512, 256 tokens, kv1's chain vs the table, both models, 10 interleaved
#     rounds, paired CI95 (128 / 1,024 are queue 19b's). It sizes option (a) for the stage-4 ranking; no engine change follows
#     from this queue.
#  3. The full suite on the merge tree. 4. tools/pred_check.py on q24.json.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q24; mkdir -p $R; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> $R/queue.out 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB
L="python3 tools/measuring_lock.py run --"; st=0
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | load $(cut -d' ' -f1-3 /proc/loadavg) | $(sha256sum build/carthage-native build/libcarthage_dense.so build/libcarthage_bpts.so build/carthage-server build/test_dt1_ref | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
step() { local name=$1 log=$2; shift 2; stamp "$name"; "$@" > $R/$log 2>&1; local r=$?; [ $r -eq 0 ] || st=1; echo "   rc=$r $(grep -v '^POWER' $R/$log | tail -1 | cut -c1-200)" >> $LOG; }
T() { python3 tools/step_timeout.py "$@" 2>> $R/timeouts.log || echo none; }  # E29; "none": timeout refuses (rc 125)
bench() { "$@"; local r=$?; echo "-> ${*: -1}"; return $r; }  # N5 E36; E38: bench wraps the lock, never the reverse

stamp "preflight"
o=$(python3 tools/queue_lint.py "$0" 2>&1) || { echo "   REFUSED: $o" >> $LOG; exit 1; }  # E38
dirty=$(git status --porcelain --untracked-files=no | awk '{print $NF}' | grep -v -e '^research/[^/]*/results/' -e '^reports/')
[ -z "$dirty" ] || { echo "   REFUSED: tracked changes outside results / reports: $dirty" >> $LOG; exit 1; }
BINS="build/carthage-native build/libcarthage_dense.so build/libcarthage_bpts.so build/carthage-server build/carthage-bpts"  # a missing stamp refuses
for b in $BINS; do o=$(python3 tools/src_stamp.py check "$b" 2>&1) || { echo "   REFUSED: $b: $o" >> $LOG; exit 1; }; done
dry=$(make -n build/test_dt1_ref 2>&1) || { echo "   REFUSED: make -n build/test_dt1_ref failed (staleness unknown)" >> $LOG; exit 1; }
! grep -q "native/test_dt1_ref.cu" <<< "$dry" || { echo "   REFUSED: build/test_dt1_ref is older than its sources" >> $LOG; exit 1; }
# Codex q24 #3 (E40): the models are untracked; their hashes are the ones queues 14 / 16 recorded (profiles/q1[46]/*.metadata.json)
for mh in "qwen2.5-1.5b-m0 c47d715f400de097cdd9ca09246b35d9487ae57f9f7482d0f3d6bb89db58e452" "qwen2.5-3b-m0 f88968c80997db104dbe70f19d03600a83bf1a470b78d85287bf1d6bbac12dfc"; do
  set -- $mh; [ "$(sha256sum $M/$1.cbin | cut -d' ' -f1)" = "$2" ] || { echo "   REFUSED: $M/$1.cbin is not the measured model ($2)" >> $LOG; exit 1; }
done
o=$(python3 tools/release_gate.py kernels r2 2>&1) || { echo "   REFUSED: the kernels differ from r2's: $(echo "$o" | head -3)" >> $LOG; exit 1; }
for i in $(seq 240); do  # G39: a foreign GPU process invalidates timing: wait up to 2 h
  f=$(timeout 60 python3 -c "import sys; sys.path.insert(0, 'tools'); import gpu_probe; print(' '.join(map(str, gpu_probe.compute_pids())))") ||
    { echo "   REFUSED: the GPU probe failed or hung (a failed probe is not an idle GPU)" >> $LOG; exit 1; }
  [ -z "$f" ] && break; [ $i -eq 1 ] && echo "   waiting for foreign GPU processes: $f" >> $LOG; sleep 30
done
[ -z "$f" ] || { echo "   REFUSED: foreign GPU processes after 2 h: $f" >> $LOG; exit 1; }
echo "   preflight OK: clean tree at $(git rev-parse --short HEAD) (Codex q24 #2: the stamps carry the commit), queue_lint clean, models pinned, $(echo $BINS | wc -w) stamps match, SASS = r2's, GPU idle" >> $LOG

idle() {  # G153: a killed step's orphan must not overlap the next one; a hung or failed probe counts as busy
  local i f
  for i in $(seq 120); do
    f=$(timeout 60 python3 -c "import sys; sys.path.insert(0, 'tools'); import gpu_probe; print(' '.join(map(str, gpu_probe.compute_pids())))") ||
      { echo "   GPU probe failed or hung (counted as busy)" >> $LOG; return 1; }
    [ -z "$f" ] && return 0; sleep 5
  done
  echo "   GPU still busy after 10 min: $f" >> $LOG; return 1
}
busy() { st=1; stamp "queue 24 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }

# 1. D18c's stall drill (ncu replays each kernel with flushed caches: a cold start, as queue 23)
S=smsp__average_warps_issue_stalled
MET="gpu__time_duration.sum,smsp__inst_executed.sum,smsp__average_warp_latency_per_inst_issued.ratio"
for r in no_instruction long_scoreboard short_scoreboard barrier wait math_pipe_throttle mio_throttle lg_throttle branch_resolving imc_miss not_selected; do
  MET="$MET,${S}_${r}_per_issue_active.ratio"
done
stalls() {  # $1 model: DT1 (def) and kv1 (dt1f0) rows and the DT1 / kv1 ratios; units through launch_histogram.SCALE (E39)
  python3 - "$1" "$MET" <<'EOF'
import csv, json, sys
sys.path.insert(0, "tools")
from launch_histogram import SCALE, _num
m = sys.argv[1]
out = {}
for v, k in (("def", "decode_tiled_quant_kernel"), ("dt1f0", "kv1_quant")):
    row = {}
    for r in csv.DictReader(open(f"profiles/q24/ncu_stall_{m}_{v}.details.csv")):
        if k not in r["Kernel Name"]:
            continue
        name, u = r["Metric Name"], r["Metric Unit"].strip()
        if name.endswith(".ratio"):  # a count per instruction or per issue: no unit to convert
            x = _num(r["Average"])
        elif u in SCALE:
            x = _num(r["Average"]) * SCALE[u] * (1e6 if name.startswith("gpu__time") else 1)
        elif u.lower() in ("inst", "instruction", "warp", "cycle"):
            x = _num(r["Average"])
        else:
            sys.exit(f"{m} {v}: ncu unit not understood for {name}: {u!r}")
        short = name.replace("smsp__average_warps_issue_stalled_", "stall_").replace("_per_issue_active.ratio", "")
        row[short] = round(x, 4)
        row["calls"] = int(r["Invocations"])
    want = {n.replace("smsp__average_warps_issue_stalled_", "stall_").replace("_per_issue_active.ratio", "") for n in sys.argv[2].split(",")}
    if want - set(row):  # Codex q24 #1: a missing metric fails the step, never a silently shorter JSON
        sys.exit(f"{m} {v}: {k} lacks {sorted(want - set(row))}")
    out["dt1" if v == "def" else "kv1"] = row
# a zero kv1 term has no ratio: null, so pred_check reports it UNMEASURED rather than reading a made-up number
out["ratio_dt1_over_kv1"] = {k: (round(out["dt1"][k] / out["kv1"][k], 3) if out["kv1"][k] else None)
                             for k in sorted(out["dt1"]) if k != "calls"}
json.dump(out, open(f"research/n5/results/q24/d18c_{m}.json", "w"), indent=1)
top = sorted(((k, v) for k, v in out["dt1"].items() if k.startswith("stall_")), key=lambda kv: -kv[1])[:4]
print(f"D18c {m}: DT1 {out['dt1'].get('gpu__time_duration.sum')} us vs kv1 {out['kv1'].get('gpu__time_duration.sum')} us; "
      f"DT1's top stalls (per issue) {top}; DT1 / kv1: no_instruction {out['ratio_dt1_over_kv1'].get('stall_no_instruction')}, "
      f"long_scoreboard {out['ratio_dt1_over_kv1'].get('stall_long_scoreboard')}, inst {out['ratio_dt1_over_kv1'].get('smsp__inst_executed.sum')}")
EOF
}
for m in 1.5b 3b; do
  nl=$([ $m = 1.5b ] && echo 28 || echo 36)
  for v in def dt1f0; do
    x=""; [ $v = dt1f0 ] && x="CARTHAGE_DT1F=0"
    # shellcheck disable=SC2086
    step "ncu D18c stalls $m $v 128" ncu_stall_${m}_$v.log env $x $L timeout "$(T "ncu D18c stalls $m" --default 600)" \
      python3 tools/profile_decode.py $M/qwen2.5-$m-m0.cbin --tool ncu --mode decodeprof --context 128 --iterations 4 \
      --kernel "regex:decode_tiled_quant_kernel|decode_attention_kv1_quant_kernel" --launch-count $nl --metrics "$MET" \
      --name q24/ncu_stall_${m}_$v
    idle || busy
  done
  step "D18c stalls $m" d18c_$m.log stalls $m
  sed 's/^/   /' $R/d18c_$m.log >> $LOG
done

# 2. D18c's bound (host quiet: nothing else runs)
for c in 256 512; do
  step "decodebench $c: kv1's chain vs the table, both models, 10 rounds (D18c)" decodebench_$c.log \
    bench $L timeout "$(T "decodebench $c" --default 2400)" python3 tools/bench_models.py $M/qwen2.5-1.5b-m0.cbin \
    $M/qwen2.5-3b-m0.cbin --mode decodebench --prompt $c --tokens 256 --runs 10 --warmup 1 --variant def:CARTHAGE_DT1F_GB= \
    --variant dt1f0:CARTHAGE_DT1F=0 --out $R/decodebench_$c.json
  grep "^paired" $R/decodebench_$c.log | sed 's/^/   /' >> $LOG
  idle || busy
done
unset VRAM_KILL_MB

step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py $R/suite
idle || busy  # Codex q24 #4
step "predicted vs measured: queue 24" pred_check_q24.log python3 tools/pred_check.py research/n5/predictions/q24.json
grep -hE "MODEL BUG|UNMEASURED" $R/pred_check_q24.log | sed 's/^/   /' >> $LOG
stamp "queue 24 done (rc $st)"; exit $st
