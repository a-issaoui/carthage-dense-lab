#!/bin/bash
# G334: load time before vs after, 1-window runs interleaved (B A A B ...), wall minus the window's own prefill + scoring.
cd "$(dirname "$0")/../../../.." || exit 1
R=research/n5/results/g334; F=models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin
E="CARTHAGE_LO_CACHE_MB=0 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10"
for arm in before after after before before after after before; do
  B=build/carthage-bpts; [ $arm = before ] && B=build/probes/carthage-bpts.before-g334
  s=$(date +%s.%N); env $E $B ppllong $F $R/one.txt 512 256 > /dev/null 2> $R/load_last.err; e=$(date +%s.%N)
  w=$(grep -o 'prefill [0-9.]* s, scoring [0-9.]* s' $R/load_last.err | awk '{print $2 + $5}')
  echo "$arm $(echo "$e - $s - $w" | bc) $(grep -o 'huge pages [0-9]*%' $R/load_last.err) load $(cut -d' ' -f1 /proc/loadavg)"
done
