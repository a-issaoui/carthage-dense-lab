#!/bin/bash
# GATE #1 attribution: llscore (WikiText-2 32 x 128) with release r2's carthage-native vs the candidate, default env.
cd "$(dirname "$0")/../../../../.." || exit 1
R=research/n5/results/q68/attrib; I=data/wikitext2-test-32x128.llscore
for m in qwen3-0.6b-head-w4g256-v4wide13-gu128safe13 qwen3-0.6b-head-w4g256-v4wide13-gu128safe13-down6 qwen2.5-1.5b-m0 qwen2.5-3b-m0; do
  for b in r2 cand; do
    E=build/carthage-native; [ $b = r2 ] && E=releases/r2/carthage-native
    env -u CARTHAGE_LONG_MIN_POS timeout 900 $E llscore models/cbin/$m.cbin $I $R/${m}_$b.ll > $R/${m}_$b.out 2>&1 || echo "$m $b rc $?"
  done
done
