#!/bin/bash
# N1 queue 01 (2026-11-03): PA2 for G = 6 (Qwen2.5-1.5B, which fell back to PA1) - the gates PA2 passed when it became
# the default (tools/quality.py sets A / B vs PA1 on the same artifact, paired prefill A/B), plus: long-context NLL PA1
# vs PA2 at 16k, and "long context helps" at 32k (full prefix vs the last 4k, the same scored tokens) for 1.5B and 3B.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/n1/results/gpu_queue.log; R=research/n1/results; M=models/cbin
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | $(sha256sum build/carthage-native build/libcarthage_dense.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
L="python3 tools/measuring_lock.py run --"
B15=$M/qwen2.5-1.5b-m0.cbin; T15=models/hf/Qwen2.5-1.5B-Instruct; S15=$M/qwen2.5-1.5b-m0.rope32768.bin
B3=$M/qwen2.5-3b-m0.cbin; T3=models/hf/Qwen2.5-3B-Instruct; S3=$M/qwen2.5-3b-m0.rope32768.bin
stamp "quality A / B, 1.5B PA1 vs PA2"
for s in A B; do
  CARTHAGE_PA2=0 $L python3 tools/quality.py run n1_15b_pa1 $B15 $s > $R/q01_quality_pa1_$s.log 2>&1; echo "   pa1 $s rc=$?" >> $LOG
  CARTHAGE_PA2=1 $L python3 tools/quality.py run n1_15b_pa2 $B15 $s > $R/q01_quality_pa2_$s.log 2>&1; echo "   pa2 $s rc=$?" >> $LOG
  python3 tools/quality.py delta n1_15b_pa1 n1_15b_pa2 $s --samples 4000 > $R/q01_quality_delta_$s.log 2>&1; echo "   delta $s: $(tail -1 $R/q01_quality_delta_$s.log)" >> $LOG
done
stamp "paired prefill A/B, 1.5B PA1 vs PA2"
CARTHAGE_ROPE_TABLE=$S15 $L python3 tools/bench_prefill.py $B15 --variant pa1:CARTHAGE_PA2=0 --variant pa2:CARTHAGE_PA2=1 --lengths 128,512,2048,4096,8192,16384 --runs 5 --out $R/q01_prefill_ab.json > $R/q01_prefill_ab.log 2>&1; echo "   rc=$?" >> $LOG
stamp "long NLL 16k, 1.5B PA1 vs PA2"
for a in 0 1; do CARTHAGE_ROPE_TABLE=$S15 $L python3 research/n1/long_nll.py $R/q01_long16k_15b_pa$((a+1)).json $B15 $T15 16384 256 6 --env CARTHAGE_PA2=$a > $R/q01_long16k_15b_pa$((a+1)).log 2>&1; echo "   pa$((a+1)) rc=$?" >> $LOG; done
python3 research/n1/long_nll.py --delta $R/q01_long16k_15b_pa1.json $R/q01_long16k_15b_pa2.json > $R/q01_long16k_delta.log 2>&1
stamp "long context helps, 32k: full prefix vs the last 4k"
for m in 15 3; do
  eval b=\$B$m t=\$T$m sc=\$S$m
  CARTHAGE_ROPE_TABLE=$sc $L python3 research/n1/long_nll.py $R/q01_long32k_${m}_full.json $b $t 32768 256 4 > $R/q01_long32k_${m}_full.log 2>&1; echo "   $m full rc=$?" >> $LOG
  CARTHAGE_ROPE_TABLE=$sc $L python3 research/n1/long_nll.py $R/q01_long32k_${m}_4k.json $b $t 32768 256 4 --prefix 3840 > $R/q01_long32k_${m}_4k.log 2>&1; echo "   $m 4k rc=$?" >> $LOG
  python3 research/n1/long_nll.py --delta $R/q01_long32k_${m}_4k.json $R/q01_long32k_${m}_full.json > $R/q01_long32k_${m}_delta.log 2>&1
done
stamp "queue 01 done"
