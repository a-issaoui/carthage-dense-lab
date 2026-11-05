#!/bin/bash
# N5 queue 18 (2026-11-04): A14 step 2 (the measured short-class launch, kDt1fShort) and the stage-2 gate set for
# DT1F as the default, merge-ready (tools/gate_plan.py: engine, reassociation, --merge). Fail fast first:
#  0. Preflight (E11 / G39 / G40): exact commit, every stamp, an idle GPU (NVML; a failed probe refuses).
#  1. Exactness: test_dt1_ref (the part rule: DT1R rows vs one-row, rows across 1024), pytest DT1R / dispatch / tools.
#  2. Release gate r1 --sanitize (DT1F off: byte-identical; this also keeps q13's default GSM8K / long_nll arms valid).
#  3. Speculation exact under DT1F (dense lookup + draft, as q13).
#  4. Speed cells DT1F on vs off, both models (w128, w1, wlong 2048 / 4096 / 8192, w2): the stage-2 gate.
#  5. Quality of the new short class: long_nll at a 1024 window scoring 960 positions (64 - 1023: the short class),
#     default vs DT1F, both models; GSM8K set C with DT1F against q13's default arms.
#  6. The full suite (before a merge). 7. tools/pred_check.py on q18.json.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q18; mkdir -p $R; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> $R/queue.out 2>&1
export VRAM_KILL_MB=3400  # E20
L="python3 tools/measuring_lock.py run --"; st=0
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | load $(cut -d' ' -f1-3 /proc/loadavg) | $(sha256sum build/carthage-native build/libcarthage_dense.so build/libcarthage_bpts.so build/carthage-server build/test_dt1_ref | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
step() { local name=$1 log=$2; shift 2; stamp "$name"; "$@" > $R/$log 2>&1; local r=$?; [ $r -eq 0 ] || st=1; echo "   rc=$r $(grep -v '^POWER' $R/$log | tail -1 | cut -c1-200)" >> $LOG; }

stamp "preflight"
dirty=$(git status --porcelain --untracked-files=no | awk '{print $NF}' | grep -v -e '^research/[^/]*/results/' -e '^reports/')
[ -z "$dirty" ] || { echo "   REFUSED: tracked changes outside results / reports: $dirty" >> $LOG; exit 1; }
for s in build/*.srcstamp; do b=${s%.srcstamp}; o=$(python3 tools/src_stamp.py check "$b" 2>&1) || { echo "   REFUSED: $o" >> $LOG; exit 1; }; done
for i in $(seq 240); do  # G39: a foreign GPU process invalidates timing: wait up to 2 h
  f=$(python3 -c "import sys; sys.path.insert(0, 'tools'); import gpu_probe; print(' '.join(map(str, gpu_probe.compute_pids())))") ||
    { echo "   REFUSED: the GPU probe failed (a failed probe is not an idle GPU)" >> $LOG; exit 1; }
  [ -z "$f" ] && break; [ $i -eq 1 ] && echo "   waiting for foreign GPU processes: $f" >> $LOG; sleep 30
done
[ -z "$f" ] || { echo "   REFUSED: foreign GPU processes after 2 h: $f" >> $LOG; exit 1; }
echo "   preflight OK: exact commit, $(ls build/*.srcstamp | wc -l) stamps match, GPU idle" >> $LOG

step "test_dt1_ref (accuracy, splits, DT1R rows with the part rule)" dt1_ref.log timeout 1800 $L build/test_dt1_ref
step "pytest DT1R / dispatch / gate_plan / cost_model / fixes" fast_tests.log timeout 3600 $L python3 -m pytest -q -p no:cacheprovider \
  tests/test_dt1r_rows.py tests/test_dispatch_table.py tests/test_dispatch_kernels.py tests/test_gate_plan.py tests/test_cost_model.py \
  tests/test_fixes_register.py tests/test_dt1_bench_args.py
[ $st -eq 0 ] || { stamp "queue 18 stopped after the exactness tests (rc 1)"; exit 1; }
step "release gate r1 --sanitize" release_gate.log timeout 7200 $L python3 tools/release_gate.py check r1 --sanitize
[ $st -eq 0 ] || { stamp "queue 18 stopped after the release gate (rc 1)"; exit 1; }
step "pytest dense_lookup + dense_draft, CARTHAGE_DT1F=1" spec_tests_dt1f.log env CARTHAGE_DT1F=1 timeout 5400 $L \
  python3 -m pytest -q -p no:cacheprovider tests/test_dense_lookup.py tests/test_dense_draft.py
[ $st -eq 0 ] || { stamp "queue 18 stopped: speculation not exact under DT1F (rc 1)"; exit 1; }

# 4. the stage-2 speed cells (host quiet: nothing else runs)
run() { for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || { echo "FAILED (rc $rc): $*"; st=1; }; return;; esac; done
  echo "FAILED (GPU busy for 120 attempts): $*"; st=1; }
for m in 1.5b 3b; do
  for w in w128 w1 wlong:2048 wlong:4096 wlong:8192 w2; do
    for v in def dt1f; do
      e=""; [ $v = dt1f ] && e='"CARTHAGE_DT1F": "1"'
      [ $w = wlong:8192 ] && e="${e:+$e, }\"CARTHAGE_ROPE_TABLE\": \"$M/qwen2.5-$m-m0.rope32768.bin\""  # as q13's long cells
      x=""; [ -n "$e" ] && x="\"env\": {$e}"
      stamp "speed $w $m $v"; cd bench/baselines
      run carthage-m0-q25-$m qwen2.5-$m $w n7_${v}_${w/:/} "{$x}" 3 >> $R/speed.log
      echo "   $(tail -1 $R/speed.log | cut -c1-200)" >> ../../$LOG; cd ../..
    done
  done
done

# 5. quality of the short class
for m in 1.5b 3b; do
  b=$M/qwen2.5-$m-m0.cbin; t=models/hf/Qwen2.5-${m^^}-Instruct
  for v in def dt1f; do
    e=""; [ $v = dt1f ] && e="--env CARTHAGE_DT1F=1"
    step "long_nll $m 1024 / 960 $v" long_nll_${m}_1024_$v.log timeout 7200 $L \
      python3 research/n1/long_nll.py $R/long_nll_${m}_1024_$v.json $b $t 1024 960 24 $e
  done
  python3 research/n1/long_nll.py --delta $R/long_nll_${m}_1024_def.json $R/long_nll_${m}_1024_dt1f.json > $R/long_nll_${m}_1024_delta.log 2>&1
  echo "   delta $m 1024: $(tail -1 $R/long_nll_${m}_1024_delta.log | cut -c1-200)" >> $LOG
  step "gsm8k C $m dt1f (A14)" gsm8k_${m}_dt1f.log env CARTHAGE_DT1F=1 timeout 14400 $L \
    python3 tools/gsm8k_eval.py run n7_${m}_dt1f $M/qwen2.5-$m-m0.cbin C
  python3 tools/gsm8k_eval.py delta n6_${m}_def n7_${m}_dt1f C > $R/gsm8k_${m}_delta.log 2>&1  # q13's default arm
  echo "   $(tail -1 $R/gsm8k_${m}_delta.log | cut -c1-220)" >> $LOG
done
unset VRAM_KILL_MB

step "full suite" suite.log timeout 14400 $L python3 tools/run_suite.py $R/suite
step "predicted vs measured: queue 18" pred_check_q18.log python3 tools/pred_check.py research/n5/predictions/q18.json
grep -hE "MODEL BUG|UNMEASURED" $R/pred_check_q18.log | sed 's/^/   /' >> $LOG
stamp "queue 18 done (rc $st)"; exit $st
