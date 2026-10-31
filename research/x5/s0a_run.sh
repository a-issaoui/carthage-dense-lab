#!/usr/bin/env bash
# X5 PLAN step 0a: stage 1 tunes llama.cpp's n-gram speculation on trace set A (1 timed pass); stage 2 (s0a_report.sh)
# reports the per-class best configurations and Carthage on held-out set B (3 timed passes).
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
R=research/x5/results/s0a
mkdir -p $R
lock() { for _ in $(seq 240); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?
  case "$o" in *"GPU BUSY"*) sleep 30;; *) echo "$o" | grep -v -E "^POWER|hwtune" | tail -40; return $rc;; esac; done; }
CFGS=(
  "none="
  "sim-def=--spec-type ngram-simple"
  "sim-n3m8=--spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 8"
  "sim-n4m16=--spec-type ngram-simple --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 16"
  "sim-n6m32=--spec-type ngram-simple --spec-ngram-simple-size-n 6 --spec-ngram-simple-size-m 32"
  "sim-n8m16=--spec-type ngram-simple --spec-ngram-simple-size-n 8 --spec-ngram-simple-size-m 16"
  "mapk-def=--spec-type ngram-map-k"
  "mapk-n4m16=--spec-type ngram-map-k --spec-ngram-map-k-size-n 4 --spec-ngram-map-k-size-m 16"
  "mapk-n6m32=--spec-type ngram-map-k --spec-ngram-map-k-size-n 6 --spec-ngram-map-k-size-m 32"
  "k4v-def=--spec-type ngram-map-k4v"
  "k4v-n4m16=--spec-type ngram-map-k4v --spec-ngram-map-k4v-size-n 4 --spec-ngram-map-k4v-size-m 16"
  "mod-def=--spec-type ngram-mod"
  "mod-m8x16=--spec-type ngram-mod --spec-ngram-mod-n-match 8 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 16"
  "mod-m16x32=--spec-type ngram-mod --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 32"
  "cache=--spec-type ngram-cache"
)
[ -s research/x5/results/b1_traces_q3b_B.json ] || lock python3 research/x5/b1_traces.py models/cbin/qwen2.5-3b-m0.cbin \
  models/hf/Qwen2.5-3B-Instruct research/x5/results/b1_traces_q3b_B.json B
for m in q15:1.5b q3b:3b; do
  t=${m%%:*}; s=${m##*:}
  A=research/x5/results/b1_traces_${t}.json
  grep -q '"engine": "carthage"' $R/tune_${t}.jsonl 2>/dev/null || lock python3 research/x5/s0a_bench.py carthage $A $R/tune_${t}.jsonl 1
  grep -q '"engine": "llamacpp"' $R/tune_${t}.jsonl 2>/dev/null || lock python3 research/x5/s0a_bench.py llamacpp $A $R/tune_${t}.jsonl 1 \
    /models/carthage-archive/gguf/qwen2.5-${s}-instruct-q4_k_m.gguf "${CFGS[@]}"
done
echo "stage 1 done"
