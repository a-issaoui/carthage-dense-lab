#!/bin/bash
# G334: the 7B before (build/probes/carthage-bpts.before-g334) vs after on 8 task + 8 ppl512 windows; byte comparison.
set -u
cd "$(dirname "$0")/../../../.." || exit 1
R=research/n5/results/g334; F=models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin
E="CARTHAGE_LO_CACHE_MB=0 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10"
for arm in before after; do
  B=build/carthage-bpts; [ $arm = before ] && B=build/probes/carthage-bpts.before-g334
  for s in task8 ppl8; do
    /usr/bin/time -f "%e s wall, %M KB maxrss" env $E timeout 900 $B ppllong $F $R/$s.txt 512 256 > $R/${arm}_$s.jsonl 2> $R/${arm}_$s.err || exit 1
  done
done
for s in task8 ppl8; do cmp $R/before_$s.jsonl $R/after_$s.jsonl && echo "$s: identical"; done
