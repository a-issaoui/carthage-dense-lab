#!/bin/bash
# G225 diagnosis (2026-11-11): the off path, old (pre-G221) vs new (0eb6149) vs var (new with the G221 members moved to
# the class end), K0..K3 (CARTHAGE_KMAX=3), 128 tokens, served env, 3 rotations, host quiet.
cd /home/anarchy/Dev/nvidia || exit 1
R=research/n5/results/q60/layout_ab
export CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10 CARTHAGE_KMAX=3 CARTHAGE_DRAFT_VOCAB_N=0
F=models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin; P=research/x5/results/l1_specplain_prompts
for r in 1 2 3; do
  case $r in 1) o="old new var";; 2) o="var old new";; 3) o="new var old";; esac
  for v in $o; do
    exe=build/carthage-bpts-g221$v; [ $v = new ] && exe=build/carthage-bpts
    echo "$(date +%T) $v r$r load $(cut -d' ' -f1 /proc/loadavg)" >> $R/stamps.txt
    python3 tools/measuring_lock.py run -- timeout 900 $exe bench $F $P 128 > $R/${v}_$r.log 2>&1
  done
done
echo "$(date +%T) done" >> $R/stamps.txt
