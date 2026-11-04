#!/bin/bash
# N5 queue 13 (2026-11-04): A1 / A2 gates - fp16 DT1 / DT1R wired opt-in (CARTHAGE_DT1F=1), run on the uncommitted
# tree (an optimization is committed only after its gates). Predictions [calc] (research/n5/FIXES.md A1 / A13):
#  - exactness: speculative == plain greedy with DT1F (DT1R rows bit-identical to one-row DT1); detcheck axes identical.
#  - kernels: decode_tiled_quant_kernel launches, the per-head FP16 decode kernels do not (qwen2.5-1.5b+dt1f).
#  - decode at 32k: 78-86 tok/s (1.5B; default 42.5), 45-52 (3B; default 24.3); 16k ~105 / ~60; 8k ~126 / ~72.
#  - long-context NLL (reassociation only): |delta| well under the +0.05 nats bound at 16k / 32k.
#  - GSM8K set C: within the declared -3.0 pts (KV8's study found DT1's arithmetic not implicated in its loss).
# The release gate first: the default is byte-identical (DT1F off), and run.py times only a gated build.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q13; mkdir -p $R; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> $R/queue.out 2>&1
L="python3 tools/measuring_lock.py run --"; st=0
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | $(sha256sum build/carthage-native build/libcarthage_dense.so build/test_dt1_ref | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
step() { local name=$1 log=$2; shift 2; stamp "$name"; "$@" > $R/$log 2>&1; local r=$?; [ $r -eq 0 ] || st=1; echo "   rc=$r $(grep -v '^POWER' $R/$log | tail -1 | cut -c1-200)" >> $LOG; }
step "release gate r1 --sanitize" release_gate.log timeout 7200 $L python3 tools/release_gate.py check r1 --sanitize
step "test_dt1_ref" dt1_ref.log timeout 1800 $L build/test_dt1_ref
step "pytest dt1r_rows + dispatch_kernels + knobs + dispatch_table" tests.log timeout 5400 $L python3 -m pytest -q -p no:cacheprovider tests/test_dt1r_rows.py tests/test_dispatch_kernels.py tests/test_knobs.py tests/test_dispatch_table.py
export CARTHAGE_DT1F=1
step "pytest dense_lookup + dense_draft, CARTHAGE_DT1F=1" spec_tests_dt1f.log timeout 5400 $L python3 -m pytest -q -p no:cacheprovider tests/test_dense_lookup.py tests/test_dense_draft.py
for m in 1.5b 3b; do
  step "long_gates $m, CARTHAGE_DT1F=1" long_gates_$m.log timeout 7200 $L python3 research/n1/long_gates.py $M/qwen2.5-$m-m0.cbin $M/qwen2.5-$m-m0.rope32768.bin 32768 models/hf/Qwen2.5-${m^^}-Instruct $R/long_gates_$m.txt
done
unset CARTHAGE_DT1F
for m in 1.5b 3b; do
  b=$M/qwen2.5-$m-m0.cbin; t=models/hf/Qwen2.5-${m^^}-Instruct; sc=$M/qwen2.5-$m-m0.rope32768.bin
  for w in "16384 6" "32768 4"; do
    set -- $w
    for v in def dt1f; do
      e=""; [ $v = dt1f ] && e="--env CARTHAGE_DT1F=1"
      step "long_nll $m $1 $v" long_nll_${m}_$1_$v.log env CARTHAGE_ROPE_TABLE=$sc timeout 7200 $L python3 research/n1/long_nll.py $R/long_nll_${m}_$1_$v.json $b $t $1 256 $2 $e
    done
    python3 research/n1/long_nll.py --delta $R/long_nll_${m}_$1_def.json $R/long_nll_${m}_$1_dt1f.json > $R/long_nll_${m}_$1_delta.log 2>&1
    echo "   delta $m $1: $(tail -1 $R/long_nll_${m}_$1_delta.log | cut -c1-200)" >> $LOG
  done
done
cd bench/baselines || exit 1
export VRAM_KILL_MB=3400
run() { for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || { echo "FAILED (rc $rc): $*"; st=1; }; return;; esac; done; }
for m in 1.5b 3b; do
  for n in 8192 16384 32000; do
    for v in def dt1f; do
      x=""; [ $v = dt1f ] && x=", \"CARTHAGE_DT1F\": \"1\""
      cd ../.. && stamp "wlong:$n $m $v" && cd bench/baselines
      run carthage-m0-q25-$m qwen2.5-$m wlong:$n n6_${v}_long$n "{\"env\": {\"CARTHAGE_ROPE_TABLE\": \"$M/qwen2.5-$m-m0.rope32768.bin\"$x}}" 3 >> $R/wlong.log
      echo "   $(tail -1 $R/wlong.log | cut -c1-200)" >> ../../$LOG
    done
  done
done
unset VRAM_KILL_MB
cd ../.. || exit 1
for m in 1.5b 3b; do
  step "gsm8k C $m default" gsm8k_${m}_def.log timeout 14400 $L python3 tools/gsm8k_eval.py run n6_${m}_def $M/qwen2.5-$m-m0.cbin C
  step "gsm8k C $m dt1f" gsm8k_${m}_dt1f.log env CARTHAGE_DT1F=1 timeout 14400 $L python3 tools/gsm8k_eval.py run n6_${m}_dt1f $M/qwen2.5-$m-m0.cbin C
  python3 tools/gsm8k_eval.py delta n6_${m}_def n6_${m}_dt1f C > $R/gsm8k_${m}_delta.log 2>&1
  echo "   $(tail -1 $R/gsm8k_${m}_delta.log | cut -c1-220)" >> $LOG
done
stamp "queue 13 done (rc $st)"; exit $st
