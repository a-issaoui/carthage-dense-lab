#!/bin/bash
# N5 queue 17 (2026-11-04): A14 step 1 - the DT1 group split (GB query heads per block). The engine still launches
# GB = 0 (the whole group); the kernel's indexing changed, so the byte_identical tier's gate is due (FIXES E24: the
# release gate), and the 4 steps queue 16 lost (E26) are folded in. Fail fast, then measure:
#  0. Preflight (E11 / G39 / G40): exact commit, every stamp, an idle GPU (NVML).
#  1. test_dt1_ref: the fp64-reference accuracy test, every split bitwise equal to the whole group (output and the
#     fused quantiser), DT1R rows vs one-row DT1.
#  2. tests/test_dt1r_rows.py and tests/test_dt1_bench_args.py (the engine's DT1R exactness, the bench's arguments).
#  3. The bench: time(GB, P, ctx) for both shapes (12 / 2 and 16 / 2) at 64 .. 4096 - the data for the short-class rule.
#  4. Release gate r1 --sanitize (outputs byte-identical with DT1F off: the default's KV8 DT1 runs the changed kernel).
#  5. E26's lost steps: w2n16 default on both models; the O19 long_nll arms at 16k against q13's default / DT1F runs.
#  6. tools/pred_check.py on q17.json.
# Invalidated by: any change to the kernels, the engine sources or the build (the stamps).
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q17; mkdir -p $R; LOG=research/n5/results/gpu_queue.log
exec >> $R/queue.out 2>&1
L="python3 tools/measuring_lock.py run --"; st=0
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | load $(cut -d' ' -f1-3 /proc/loadavg) | $(sha256sum build/carthage-native build/libcarthage_dense.so build/test_dt1_ref | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
step() { local name=$1 log=$2; shift 2; stamp "$name"; "$@" > $R/$log 2>&1; local r=$?; [ $r -eq 0 ] || st=1; echo "   rc=$r $(grep -v '^POWER' $R/$log | tail -1 | cut -c1-200)" >> $LOG; }

stamp "preflight"
dirty=$(git status --porcelain --untracked-files=no | awk '{print $NF}' | grep -v -e '^research/[^/]*/results/' -e '^reports/')
[ -z "$dirty" ] || { echo "   REFUSED: tracked changes outside results / reports: $dirty" >> $LOG; exit 1; }
for s in build/*.srcstamp; do b=${s%.srcstamp}; o=$(python3 tools/src_stamp.py check "$b" 2>&1) || { echo "   REFUSED: $o" >> $LOG; exit 1; }; done
for i in $(seq 240); do  # G39: a foreign GPU process invalidates timing: wait up to 2 h
  f=$(python3 -c "import sys; sys.path.insert(0, 'tools'); import gpu_probe; print(' '.join(map(str, gpu_probe.compute_pids())))") ||
    { echo "   REFUSED: the GPU probe failed (Codex A14 #3: a failed probe is not an idle GPU)" >> $LOG; exit 1; }
  [ -z "$f" ] && break; [ $i -eq 1 ] && echo "   waiting for foreign GPU processes: $f" >> $LOG; sleep 30
done
[ -z "$f" ] || { echo "   REFUSED: foreign GPU processes after 2 h: $f" >> $LOG; exit 1; }
echo "   preflight OK: exact commit, $(ls build/*.srcstamp | wc -l) stamps match, GPU idle" >> $LOG

step "test_dt1_ref (accuracy, group split bitwise, DT1R rows)" dt1_ref.log timeout 1800 $L build/test_dt1_ref
step "pytest dt1r_rows + dt1_bench_args" tests.log timeout 3600 $L python3 -m pytest -q -p no:cacheprovider tests/test_dt1r_rows.py tests/test_dt1_bench_args.py
[ $st -eq 0 ] || { stamp "queue 17 stopped after the exactness tests (rc 1)"; exit 1; }
step "release gate r1 --sanitize" release_gate.log timeout 7200 $L python3 tools/release_gate.py check r1 --sanitize
[ $st -eq 0 ] || { stamp "queue 17 stopped after the release gate (rc 1)"; exit 1; }
for hk in "12 2" "16 2"; do
  step "test_dt1_ref bench $hk (GB x P)" dt1_bench_${hk/ /_}.log env DT1_BENCH_T=64,128,192,256,384,512,640,768,896,1024,1536,2048,4096 \
    timeout 1800 $L build/test_dt1_ref bench $hk
done
export VRAM_KILL_MB=3400  # E20
run() { for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || { echo "FAILED (rc $rc): $*"; st=1; }; return;; esac; done
  echo "FAILED (GPU busy for 120 attempts): $*"; st=1; }  # Codex q16 #1
M=$PWD/models/cbin
for m in 1.5b 3b; do
  stamp "speed w2n16 $m def"; cd bench/baselines
  run carthage-m0-q25-$m qwen2.5-$m w2n16 n6_def_w2n16 "{}" 3 >> $R/speed.log
  echo "   $(tail -1 $R/speed.log | cut -c1-200)" >> ../../$LOG; cd ../..
done
Q13=research/n5/results/q13
for m in 1.5b 3b; do
  b=$M/qwen2.5-$m-m0.cbin; t=models/hf/Qwen2.5-${m^^}-Instruct; sc=$M/qwen2.5-$m-m0.rope32768.bin
  step "long_nll $m 16384 o19" long_nll_${m}_16384_o19.log env CARTHAGE_ROPE_TABLE=$sc timeout 7200 $L \
    python3 research/n1/long_nll.py $R/long_nll_${m}_16384_o19.json $b $t 16384 256 6 --env CARTHAGE_O19=1
  for base in def dt1f; do
    python3 research/n1/long_nll.py --delta $Q13/long_nll_${m}_16384_$base.json $R/long_nll_${m}_16384_o19.json \
      > $R/long_nll_${m}_16384_o19_vs_$base.log 2>&1
    echo "   delta $m 16384 o19 vs $base: $(tail -1 $R/long_nll_${m}_16384_o19_vs_$base.log | cut -c1-200)" >> $LOG
  done
done
unset VRAM_KILL_MB
step "predicted vs measured: queue 17" pred_check_q17.log python3 tools/pred_check.py research/n5/predictions/q17.json
grep -hE "MODEL BUG|UNMEASURED" $R/pred_check_q17.log | sed 's/^/   /' >> $LOG
stamp "queue 17 done (rc $st)"; exit $st
