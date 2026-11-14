#!/bin/bash
# G288: 7B prefill time A/B (one 4,096-id window, 4,080 rows prefilled = PA1 fp16 + qgemm2), before vs after, 5
# interleaved rounds; the before binary differs by G288 and G334's host buffer (byte-identical, load-time only).
cd "$(dirname "$0")/../../../.." || exit 1
R=research/n5/results/g288; F=models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin
E="CARTHAGE_LO_CACHE_MB=0 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10"
for i in 1 2 3 4 5; do
  o="before after"; [ $((i % 2)) = 0 ] && o="after before"
  for arm in $o; do
    B=build/carthage-bpts; [ $arm = before ] && B=build/probes/carthage-bpts.before-g334
    env $E $B ppllong $F $R/w4096.txt 4096 16 > $R/ab_${arm}_$i.jsonl 2> $R/ab_${arm}_$i.err || exit 1
    echo "$i $arm $(grep -o 'prefill [0-9.]* s' $R/ab_${arm}_$i.err) load $(cut -d' ' -f1 /proc/loadavg)"
  done
done
