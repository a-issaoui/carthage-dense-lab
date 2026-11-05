#!/bin/bash
# N5 queue 23 (2026-11-05): research/n8-dt1-short. What changed since queue 22's validated tree (c0765d3): E37 (pytest hides
# the GPU outside the lock), E35 (gate_plan names the newest release), E25 (release_gate.py same-build) and the
# CARTHAGE_DT1F_GB knob (N5 D18: the DT1F short class's query heads per block, for an in-graph sweep; unset = today's
# table; host code only, byte_identical [calc]: every GB is bit-identical to the whole group, A14 / test_dt1_ref).
# tools/gate_plan.py c0765d3 --tier byte_identical --merge lists the gates. Fail fast first:
#  0. Preflight: exact commit, stamps, and the kernels' SASS equal r2's (`release_gate.py kernels r2`: the change is host
#     code only, so any SASS difference refuses).
#  1. The area tests (GB knob, CS2, dispatch table / kernels, conftest, knobs, gate_plan, release_gate).
#  2. Release gate r2 --sanitize; 3. EC1 v1 (the library was rebuilt).
#  4. D18's sweep (host quiet): decodebench 128 / 512 (both short-class regions; 256 tokens), 10 interleaved rounds,
#     paired CI95 against the table's GB: 1.5B GB 1 / 6 (GQ 6; the table has 2), 3B GB 1 / 2 / 8 (GQ 8; the table has 4),
#     and CARTHAGE_DT1F=0 (kv1_quant's chain, the residual's reference). Then nsys at 128 per variant (token_split: the
#     attention time per layer) and ncu of DT1 / kv1_quant over one token (time, DRAM bytes, achieved occupancy; ncu's
#     cold cache). The adoption rule is FIXES D18's, written before the run.
#  5. The full suite. 6. tools/pred_check.py on q23.json.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q23; mkdir -p $R; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> $R/queue.out 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB
L="python3 tools/measuring_lock.py run --"; st=0
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | load $(cut -d' ' -f1-3 /proc/loadavg) | $(sha256sum build/carthage-native build/libcarthage_dense.so build/libcarthage_bpts.so build/carthage-server build/test_dt1_ref | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
step() { local name=$1 log=$2; shift 2; stamp "$name"; "$@" > $R/$log 2>&1; local r=$?; [ $r -eq 0 ] || st=1; echo "   rc=$r $(grep -v '^POWER' $R/$log | tail -1 | cut -c1-200)" >> $LOG; }
T() { python3 tools/step_timeout.py "$@" 2>> $R/timeouts.log || echo none; }  # E29; "none": timeout refuses (rc 125)
bench() { "$@"; local r=$?; echo "-> ${*: -1}"; return $r; }  # N5 E36: the rc line names the output, not a paired row

stamp "preflight"
dirty=$(git status --porcelain --untracked-files=no | awk '{print $NF}' | grep -v -e '^research/[^/]*/results/' -e '^reports/')
[ -z "$dirty" ] || { echo "   REFUSED: tracked changes outside results / reports: $dirty" >> $LOG; exit 1; }
BINS="build/carthage-native build/libcarthage_dense.so build/libcarthage_bpts.so build/carthage-server build/carthage-bpts"  # a missing stamp refuses
for b in $BINS; do o=$(python3 tools/src_stamp.py check "$b" 2>&1) || { echo "   REFUSED: $b: $o" >> $LOG; exit 1; }; done
# Codex q23 #5: the suite runs build/test_dt1_ref, which has no stamp; make's dry run prints its nvcc line only when a source
# is newer (`make -q` cannot tell: the rule's order-only check-arch is phony)
dry=$(make -n build/test_dt1_ref 2>&1) || { echo "   REFUSED: make -n build/test_dt1_ref failed (staleness unknown)" >> $LOG; exit 1; }  # Codex q23 r2 #1
! grep -q "native/test_dt1_ref.cu" <<< "$dry" || { echo "   REFUSED: build/test_dt1_ref is older than its sources" >> $LOG; exit 1; }
o=$(python3 tools/release_gate.py kernels r2 2>&1) || { echo "   REFUSED: the kernels differ from r2's (a host-only change keeps the SASS): $(echo "$o" | head -3)" >> $LOG; exit 1; }
for i in $(seq 240); do  # G39: a foreign GPU process invalidates timing: wait up to 2 h
  f=$(timeout 60 python3 -c "import sys; sys.path.insert(0, 'tools'); import gpu_probe; print(' '.join(map(str, gpu_probe.compute_pids())))") ||
    { echo "   REFUSED: the GPU probe failed or hung (a failed probe is not an idle GPU)" >> $LOG; exit 1; }
  [ -z "$f" ] && break; [ $i -eq 1 ] && echo "   waiting for foreign GPU processes: $f" >> $LOG; sleep 30
done
[ -z "$f" ] || { echo "   REFUSED: foreign GPU processes after 2 h: $f" >> $LOG; exit 1; }
echo "   preflight OK: exact commit, $(echo $BINS | wc -w) stamps match, SASS = r2's, GPU idle" >> $LOG

idle() {  # G153: a killed step's orphan must not overlap the next one; a hung or failed probe counts as busy
  local i f
  for i in $(seq 120); do
    f=$(timeout 60 python3 -c "import sys; sys.path.insert(0, 'tools'); import gpu_probe; print(' '.join(map(str, gpu_probe.compute_pids())))") ||
      { echo "   GPU probe failed or hung (counted as busy)" >> $LOG; return 1; }
    [ -z "$f" ] && return 0; sleep 5
  done
  echo "   GPU still busy after 10 min: $f" >> $LOG; return 1
}
busy() { st=1; stamp "queue 23 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }  # Codex q23 #4: never overlap

# 1. the area tests
AREA="tests/test_native_dense.py::test_dt1f_heads_per_block_changes_no_token_and_refuses_what_cannot_act
  tests/test_native_dense.py::test_cs2_carveout_preference_changes_no_token_and_refuses_a_bad_value
  tests/test_dispatch_table.py tests/test_dispatch_kernels.py tests/test_conftest_gpu_lock.py tests/test_knobs.py
  tests/test_gate_plan.py tests/test_release_gate.py"
# shellcheck disable=SC2086
step "pytest area: D18 GB knob, CS2, dispatch, conftest, knobs, gate_plan, release_gate" fast_tests.log $L timeout "$(T "pytest area: D18" --default 1800)" \
  python3 -m pytest -q -p no:cacheprovider $AREA
idle || busy
[ $st -eq 0 ] || { stamp "queue 23 stopped after the fast tests (rc 1)"; exit 1; }
# 2-3. the release gate and EC1
step "release gate r2 --sanitize (byte-identical, shipped rows)" release_gate.log $L timeout "$(T " --sanitize")" \
  python3 tools/release_gate.py check r2 --sanitize
idle || busy
step "EC1 v1 validator (the library was rebuilt)" ec1v1.log $L timeout "$(T "EC1 v1")" python3 tools/ec1v1_validate.py
idle || busy
[ $st -eq 0 ] || { stamp "queue 23 stopped after the release gate / EC1 (rc 1)"; exit 1; }

# 4. D18's sweep (host quiet: nothing else runs)
gbs() { [ "$1" = 1.5b ] && echo "1 6" || echo "1 2 8"; }
for m in 1.5b 3b; do
  vs="--variant def:CARTHAGE_DT1F_GB="; for g in $(gbs $m); do vs="$vs --variant gb$g:CARTHAGE_DT1F_GB=$g"; done
  vs="$vs --variant dt1f0:CARTHAGE_DT1F=0"
  for c in 128 512; do
    # shellcheck disable=SC2086
    step "d18 sweep $m $c: GB variants vs the table, 10 rounds" sweep_${m}_$c.log $L timeout "$(T "d18 sweep $m $c" --default 3600)" \
      bench python3 tools/bench_models.py $M/qwen2.5-$m-m0.cbin --mode decodebench --prompt $c --tokens 256 --runs 10 \
      --warmup 1 $vs --out $R/sweep_${m}_$c.json
    grep "^paired" $R/sweep_${m}_$c.log | sed 's/^/   /' >> $LOG
    idle || busy
  done
done

split_us() {  # $1 model, $2 layers, $3 variant: the attention time per layer (us) from the token_split output
  python3 - "$@" <<'EOF'
import json, sys
m, n, v = sys.argv[1], int(sys.argv[2]), sys.argv[3]
s = json.load(open(f"profiles/q23/{m}_{v}_128.split.json"))
out = {"model": m, "variant": v, "wall_us_per_layer": round(s["wall_ms"] * 1e3 / n, 3),
       "attn_us_per_layer": round(s["attn_ms"] * 1e3 / n, 3), "attention_kernels": s["attention_kernels"]}
json.dump(out, open(f"research/n5/results/q23/split_{m}_{v}.json", "w"), indent=1)
print(f"split {m} {v}: wall {out['wall_us_per_layer']} us per layer, attention {out['attn_us_per_layer']} ({', '.join(s['attention_kernels'])})")
EOF
}
for m in 1.5b 3b; do
  layers=$([ $m = 1.5b ] && echo 28 || echo 36)
  for v in def $(for g in $(gbs $m); do echo gb$g; done) dt1f0; do
    x=""; case $v in gb*) x="CARTHAGE_DT1F_GB=${v#gb}";; dt1f0) x="CARTHAGE_DT1F=0";; esac
    # shellcheck disable=SC2086
    step "profile $m $v 128" prof_${m}_${v}.log env $x $L timeout "$(T "profile $m $v 128" --default 600)" \
      python3 tools/profile_decode.py $M/qwen2.5-$m-m0.cbin --tool nsys --mode decodeprof --context 128 --iterations 256 --name q23/${m}_${v}_128
    idle || busy
    step "split $m $v 128" split_${m}_${v}.log python3 tools/token_split.py profiles/q23/${m}_${v}_128 $layers
    step "split us $m $v" split_us_${m}_${v}.log split_us $m $layers $v
    tail -1 $R/split_us_${m}_${v}.log | sed 's/^/   /' >> $LOG
  done
done

ncu_sum() {  # $1 tag: one row per attention kernel (ncu flushes the caches before each kernel: a cold start)
  python3 - "$1" <<'EOF'
import collections, csv, json, sys
tag = sys.argv[1]
U = {"nsecond": 1e-3, "usecond": 1.0, "msecond": 1e3, "byte": 1e-3, "kbyte": 1.0, "mbyte": 1e3, "%": 1.0}
want = {"gpu__time_duration.sum": "us", "dram__bytes_read.sum": "dram_read_kb",
        "sm__warps_active.avg.pct_of_peak_sustained_active": "occupancy_pct"}
out = collections.defaultdict(dict)
for r in csv.DictReader(open(f"profiles/q23/ncu_{tag}.details.csv")):
    name = r["Kernel Name"]
    k = "dt1" if "decode_tiled_quant_kernel" in name else "kv1" if "kv1_quant" in name else None
    if k and r["Metric Name"] in want:
        out[k][want[r["Metric Name"]]] = round(float(r["Average"].replace(",", "")) * U[r["Metric Unit"].strip().lower()], 3)
        out[k]["calls"] = int(r["Invocations"])
if not out:
    sys.exit("no attention kernel in the report")
json.dump(out, open(f"research/n5/results/q23/ncu_{tag}.json", "w"), indent=1)
for k, v in out.items():
    print(f"ncu {tag} {k}: " + ", ".join(f"{a} {b}" for a, b in sorted(v.items())))
EOF
}
for m in 1.5b 3b; do
  nl=$([ $m = 1.5b ] && echo 28 || echo 36)
  for v in def gb1 dt1f0; do
    x=""; case $v in gb1) x="CARTHAGE_DT1F_GB=1";; dt1f0) x="CARTHAGE_DT1F=0";; esac
    # shellcheck disable=SC2086
    step "ncu D18 $m $v 128" ncu_${m}_$v.log env $x $L timeout "$(T "ncu D18 $m" --default 1800)" \
      python3 tools/profile_decode.py $M/qwen2.5-$m-m0.cbin --tool ncu --mode decodeprof --context 128 --iterations 4 \
      --kernel "regex:decode_tiled_quant_kernel|decode_attention_kv1_quant_kernel" --launch-count $nl \
      --metrics gpu__time_duration.sum,dram__bytes_read.sum,sm__warps_active.avg.pct_of_peak_sustained_active --name q23/ncu_${m}_$v
    idle || busy
    step "ncu sum $m $v" ncu_sum_${m}_$v.log ncu_sum ${m}_$v
    sed 's/^/   /' $R/ncu_sum_${m}_$v.log >> $LOG
  done
done
unset VRAM_KILL_MB

step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py $R/suite
step "predicted vs measured: queue 23" pred_check_q23.log python3 tools/pred_check.py research/n5/predictions/q23.json
grep -hE "MODEL BUG|UNMEASURED" $R/pred_check_q23.log | sed 's/^/   /' >> $LOG
stamp "queue 23 done (rc $st)"; exit $st
