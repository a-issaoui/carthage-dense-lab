#!/bin/bash
# N5 queue 16 (2026-11-04): the model campaign - measurement only, no merge gates (no engine source changes: the only
# build change is test_dt1_ref's bench part list, 1 / 3 / 5 added for E24). Everything the model needs, in one pass:
#  0. Preflight (E11 / G39 / G40): exact commit, every stamp, an idle GPU (NVML).
#  1. Fail-fast: the bench's argument test.
#  2. E24 / A3: DT1 kernel time vs part count x context, both shapes (12 / 2 and 16 / 2), production and AS1 beside it.
#  3. D5 / D8 / D12: nsys decode profiles, default vs DT1F, contexts 128 .. 32000, both models, then token_split: the
#     per-kernel table, the gaps and the non-attention constant on the same binaries.
#  4. TTFT model: bench_prefill, both models, 128 .. 4096, A / A (its noise floor); 8k - 32k TTFT is q13's wlong rows.
#  5. Serving model: w2n16 default (n = 4 / 8 are q15's, still valid on the same binaries).
#  6. Quality margins (H3): the O19 summation order at 16k, both models, against q13's default and DT1F runs.
#  7. tools/pred_check.py on q16.json.
# Host quiet during the timed rows (steps 2 - 5): no builds or test suites.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to the profiling tools.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q16; mkdir -p $R; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> $R/queue.out 2>&1
export VRAM_KILL_MB=3400  # E20
L="python3 tools/measuring_lock.py run --"; st=0
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | load $(cut -d' ' -f1-3 /proc/loadavg) | $(sha256sum build/carthage-native build/libcarthage_dense.so build/test_dt1_ref | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
step() { local name=$1 log=$2; shift 2; stamp "$name"; "$@" > $R/$log 2>&1; local r=$?; [ $r -eq 0 ] || st=1; echo "   rc=$r $(grep -v '^POWER' $R/$log | tail -1 | cut -c1-200)" >> $LOG; }

stamp "preflight"
dirty=$(git status --porcelain --untracked-files=no | awk '{print $NF}' | grep -v -e '^research/[^/]*/results/' -e '^reports/')
[ -z "$dirty" ] || { echo "   REFUSED: tracked changes outside results / reports: $dirty" >> $LOG; exit 1; }
for s in build/*.srcstamp; do b=${s%.srcstamp}; o=$(python3 tools/src_stamp.py check "$b" 2>&1) || { echo "   REFUSED: $o" >> $LOG; exit 1; }; done
for i in $(seq 240); do  # G39: a foreign GPU process invalidates timing: wait up to 2 h
  f=$(python3 -c "import sys; sys.path.insert(0, 'tools'); import gpu_probe; print(' '.join(map(str, gpu_probe.compute_pids())))")
  [ -z "$f" ] && break; [ $i -eq 1 ] && echo "   waiting for foreign GPU processes: $f" >> $LOG; sleep 30
done
[ -z "$f" ] || { echo "   REFUSED: foreign GPU processes after 2 h: $f" >> $LOG; exit 1; }
echo "   preflight OK: exact commit, $(ls build/*.srcstamp | wc -l) stamps match, GPU idle" >> $LOG

step "fail-fast tests" fast_tests.log timeout 1200 $L python3 -m pytest -q -p no:cacheprovider tests/test_dt1_bench_args.py
[ $st -eq 0 ] || { stamp "queue 16 stopped after the fail-fast tests (rc 1)"; exit 1; }

# 2. E24 / A3: the kernel alone (no graph, no other kernels): which part of E24's 7.5 us per layer is the kernel's
for hk in "12 2" "16 2"; do
  step "test_dt1_ref bench $hk" dt1_bench_${hk/ /_}.log env DT1_BENCH_T=64,128,192,256,384,512,768,1024,1536,2048,3072,4096,8192,16384,32000 \
    timeout 1800 $L build/test_dt1_ref bench $hk
done

# 3. the decode profiles; the RoPE sidecar only where the context needs it (q14 set it everywhere; <= 4096 matches the
#    speed cells, which run without it)
for m in 1.5b 3b; do
  layers=$([ $m = 1.5b ] && echo 28 || echo 36)
  for n in 128 256 512 1024 2048 4096 8192 16384 32000; do
    for v in def dt1f; do
      x=""; [ $v = dt1f ] && x="CARTHAGE_DT1F=1"
      rt=""; [ $n -gt 4096 ] && rt="CARTHAGE_ROPE_TABLE=$M/qwen2.5-$m-m0.rope32768.bin"
      step "profile $m $v $n" prof_${m}_${v}_${n}.log env $x $rt timeout 3600 $L \
        python3 tools/profile_decode.py $M/qwen2.5-$m-m0.cbin --tool nsys --mode decodeprof --context $n --iterations 64 --name q16/${m}_${v}_${n}
      step "split $m $v $n" split_${m}_${v}_${n}.log python3 tools/token_split.py profiles/q16/${m}_${v}_${n} $layers
      echo "   $(head -1 $R/split_${m}_${v}_${n}.log)" >> $LOG
    done
  done
done

# 4. TTFT (prefill) vs prompt length, the production configuration, twice (bench_prefill pairs variants): the A / A
#    ratio is TTFT's noise floor
for m in 1.5b 3b; do
  step "prefill $m" prefill_$m.log timeout 3600 python3 tools/bench_prefill.py $M/qwen2.5-$m-m0.cbin --variant def:CARTHAGE_PA2=1 --variant def_aa:CARTHAGE_PA2=1 \
    --lengths 128,256,512,1024,2048,4096 --runs 3 --out $R/prefill_$m.json
done

# 5. serving: one more batch size (n = 16) for the w2 model
run() { for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || { echo "FAILED (rc $rc): $*"; st=1; }; return;; esac; done
  echo "FAILED (GPU busy for 120 attempts): $*"; st=1; }  # Codex q16 #1: the loop must not fall through as a pass
for m in 1.5b 3b; do
  stamp "speed w2n16 $m def"; cd bench/baselines
  run carthage-m0-q25-$m qwen2.5-$m w2n16 n6_def_w2n16 "{}" 3 >> $R/speed.log
  echo "   $(tail -1 $R/speed.log | cut -c1-200)" >> ../../$LOG; cd ../..
done

# 6. H3 quality margins: a third legitimate summation order (O19 split attention) at 16k, paired with q13's runs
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

step "predicted vs measured: queue 16" pred_check_q16.log python3 tools/pred_check.py research/n5/predictions/q16.json
grep -hE "MODEL BUG|UNMEASURED" $R/pred_check_q16.log | sed 's/^/   /' >> $LOG
stamp "queue 16 done (rc $st)"; exit $st
