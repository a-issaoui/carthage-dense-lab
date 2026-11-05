#!/bin/bash
# N5 queue 22 (2026-11-05): research/n7-harness after D18b's revert (queue 21: 1.5B w128 x0.9984 CI95 [0.9981, 0.9985],
# under its preregistered keep bound). The engine sources equal r2's (74946e8) again; the rebuild equals releases/r2's
# files except the build id, nvcc's temp names and one source mtime (research/n5/results/q22pre/same_build.log, E25), so
# queue 21's release gate, EC1 and A/B results of r2's engine stand and are not re-run. This queue:
#  0. Preflight (exact commit, stamps, engine sources = 74946e8, idle GPU).
#  1. D18b's H3 (FIXES D18b): ncu launch statistics of one decode token at 128, both models, r2's chain: H3 predicts one
#     shared-memory configuration across the chain (no CS2 kernel on it), so D18b's max-shared DT1 was the odd one out.
#  2. D18's drill (FIXES D18): nsys decodeprof at 128 (256 tokens, decodebench's span), auto vs CARTHAGE_DT1F=0, both
#     models; tools/token_split.py; per layer (auto - =0): wall, attention, other kernels, gaps, and the per-kernel deltas.
#  3. The full suite on the merge tree. 4. tools/pred_check.py on q22.json.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q22; mkdir -p $R; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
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
BINS="build/carthage-native build/libcarthage_dense.so build/libcarthage_bpts.so build/carthage-server build/carthage-bpts"  # Codex q22 #3: a missing stamp is a refusal, not a skip (test_dt1_ref has none: not run here)
for b in $BINS; do o=$(python3 tools/src_stamp.py check "$b" 2>&1) || { echo "   REFUSED: $b: $o" >> $LOG; exit 1; }; done
git diff --quiet 74946e8 HEAD -- kernels native Makefile || { echo "   REFUSED: the engine sources differ from r2's (74946e8), or git diff failed" >> $LOG; exit 1; }  # Codex q22 #2
for i in $(seq 240); do  # G39: a foreign GPU process invalidates timing: wait up to 2 h
  f=$(timeout 60 python3 -c "import sys; sys.path.insert(0, 'tools'); import gpu_probe; print(' '.join(map(str, gpu_probe.compute_pids())))") ||
    { echo "   REFUSED: the GPU probe failed or hung (a failed probe is not an idle GPU)" >> $LOG; exit 1; }
  [ -z "$f" ] && break; [ $i -eq 1 ] && echo "   waiting for foreign GPU processes: $f" >> $LOG; sleep 30
done
[ -z "$f" ] || { echo "   REFUSED: foreign GPU processes after 2 h: $f" >> $LOG; exit 1; }
echo "   preflight OK: exact commit, $(echo $BINS | wc -w) stamps match, engine sources = 74946e8, GPU idle" >> $LOG

idle() {  # G153: a killed step's orphan must not overlap the next one; a hung or failed probe counts as busy
  local i f
  for i in $(seq 120); do
    f=$(timeout 60 python3 -c "import sys; sys.path.insert(0, 'tools'); import gpu_probe; print(' '.join(map(str, gpu_probe.compute_pids())))") ||
      { echo "   GPU probe failed or hung (counted as busy)" >> $LOG; return 1; }
    [ -z "$f" ] && return 0; sleep 5
  done
  echo "   GPU still busy after 10 min: $f" >> $LOG; return 1
}

# 1. D18b's H3: the shared-memory configuration of every kernel of one decode token (257 / 329 launches: the q16 lists)
configs() {  # $1: the ncu per-kernel details CSV
  python3 - "$1" <<'EOF'
import collections, csv, sys
UNIT = {"byte": 1, "kbyte": 1e3, "kibyte": 1024, "mbyte": 1e6, "mibyte": 1024 ** 2}
def nbytes(v, u):  # Codex q22 #1: one size under two names or units is one configuration; ncu's Kbyte is 1,000 bytes
    return round(float(v.replace(",", "")) * UNIT[u.strip().lower()] / 1024)  # whole KiB: 32 KiB = 32.77 Kbyte
cfg, hit = collections.defaultdict(set), {}
for r in csv.DictReader(open(sys.argv[1])):
    k = r["Kernel Name"][:110]
    if r["Metric Name"] in ("Shared Memory Configuration Size", "launch__shared_mem_config_size"):
        cfg[k] |= {nbytes(r["Minimum"], r["Metric Unit"]), nbytes(r["Maximum"], r["Metric Unit"])}
    if r["Metric Name"] == "l1tex__t_sector_hit_rate.pct":
        hit[k] = r["Average"]
if not cfg:
    sys.exit("no shared-memory configuration metric in the report")
for k in sorted(cfg):
    print(f"  {k}: config {sorted(cfg[k])} KiB, L1 sector hit {hit.get(k, '-')} %")
sizes = set().union(*cfg.values())
print(f"distinct shared-memory configurations: {len(sizes)} {sorted(sizes)} KiB over {len(cfg)} kernels")
EOF
}
for m in 1.5b 3b; do
  n=$([ $m = 1.5b ] && echo 257 || echo 329)
  step "ncu launch statistics $m 128 (D18b H3)" ncu_$m.log $L timeout "$(T "ncu launch statistics $m" --default 3600)" \
    python3 tools/profile_decode.py $M/qwen2.5-$m-m0.cbin --tool ncu --mode decodeprof --context 128 --iterations 4 \
    --launch-count $n --metrics launch__shared_mem_config_size,l1tex__t_sector_hit_rate.pct --name q22/ncu_$m
  idle || st=1
  step "configurations $m" configs_$m.log configs profiles/q22/ncu_$m.details.csv
  echo "   $(tail -1 $R/configs_$m.log | cut -c1-200)" >> $LOG
done

# 2. D18's drill: where the short-class residual is (host quiet: the profiles' wall time is one of the terms)
split_delta() {  # $1 model, $2 layers: auto - DT1F=0 per layer (us), from the two token_split outputs
  python3 - "$1" "$2" profiles/q22/$1_def_128.split.json profiles/q22/$1_dt1f0_128.split.json $R/d18_$1.json <<'EOF'
import json, sys
m, n = sys.argv[1], int(sys.argv[2])
a, b = (json.load(open(p)) for p in sys.argv[3:5])
us = lambda x, y: round((x - y) * 1e3 / n, 3)
d = {k: us(a[k], b[k]) for k in ("wall_ms", "attn_ms", "rest_ms", "gap_ms")}
d["rest_gap_ms"] = round(d["rest_ms"] + d["gap_ms"], 3)
names = sorted(set(a["kernels"]) | set(b["kernels"]))
per = {k: us(a["kernels"].get(k, {}).get("ms_per_token", 0), b["kernels"].get(k, {}).get("ms_per_token", 0)) for k in names}
out = {"model": m, "layers": n, "us_per_layer_auto_minus_dt1f0": d, "kernels_us_per_layer": per,
       "wall_ms": [a["wall_ms"], b["wall_ms"]], "attention_kernels": [a["attention_kernels"], b["attention_kernels"]]}
json.dump(out, open(sys.argv[5], "w"), indent=1)
print(f"D18 {m}: per layer (auto - DT1F=0), us: " + ", ".join(f"{k[:-3]} {v:+.2f}" for k, v in d.items()))
for k, v in sorted(per.items(), key=lambda kv: -abs(kv[1]))[:6]:
    print(f"  {k}: {v:+.3f} us per layer")
EOF
}
for m in 1.5b 3b; do
  layers=$([ $m = 1.5b ] && echo 28 || echo 36)
  for v in def dt1f0; do
    x=""; [ $v = dt1f0 ] && x="CARTHAGE_DT1F=0"
    pat="profile $m $v 128"; [ $v = dt1f0 ] && pat="profile $m dt1f 128"  # E29: q16's nearest logged run of this step
    step "profile $m $v 128" prof_${m}_${v}.log env $x $L timeout "$(T "$pat")" \
      python3 tools/profile_decode.py $M/qwen2.5-$m-m0.cbin --tool nsys --mode decodeprof --context 128 --iterations 256 --name q22/${m}_${v}_128
    idle || st=1
    step "split $m $v 128" split_${m}_${v}.log python3 tools/token_split.py profiles/q22/${m}_${v}_128 $layers
  done
  step "D18 split delta $m" d18_$m.log split_delta $m $layers
  head -1 $R/d18_$m.log | sed 's/^/   /' >> $LOG
done
unset VRAM_KILL_MB

step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py $R/suite
step "predicted vs measured: queue 22" pred_check_q22.log python3 tools/pred_check.py research/n5/predictions/q22.json
grep -hE "MODEL BUG|UNMEASURED" $R/pred_check_q22.log | sed 's/^/   /' >> $LOG
stamp "queue 22 done (rc $st)"; exit $st
