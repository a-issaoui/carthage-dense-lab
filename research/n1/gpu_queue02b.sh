#!/bin/bash
# N1 queue 02b (2026-11-03): queue 02's 16k / 32k rows, which collided with the 8k tags (bench/baselines/run.py keys
# results by workload type "wlong", not by its length: tags now carry the length). llama.cpp is also screened with flash
# attention OFF (the GTX 1650 has no tensor cores; queue 02 measured fa on, ub 512 / 2048 equal at 8k), and -ub 2048
# is dropped. 3 runs each, the 3,400 MiB cap.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/n1/results/gpu_queue.log; R=$PWD/research/n1/results; M=$PWD/models/cbin
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | $(sha256sum build/carthage-native build/libcarthage_dense.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
cd bench/baselines || exit 1
export VRAM_KILL_MB=3400
run() { for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || echo "FAILED (rc $rc): $*"; return;; esac; done; }
for m in 1.5b 3b; do
  cd ../.. && stamp "wlong:8192 $m, llama.cpp fa off" && cd bench/baselines
  run llamacpp-q4km-q25-$m qwen2.5-$m wlong:8192 n1_long8192_faoff '{"fa": "off"}' 3 >> $R/q02b_long.log
  for n in 16384 32000; do
    cd ../.. && stamp "wlong:$n $m" && cd bench/baselines
    run carthage-m0-q25-$m qwen2.5-$m wlong:$n n1_long$n "{\"env\": {\"CARTHAGE_ROPE_TABLE\": \"$M/qwen2.5-$m-m0.rope32768.bin\"}}" 3 >> $R/q02b_long.log
    run llamacpp-q4km-q25-$m qwen2.5-$m wlong:$n n1_long${n}_fa '{"fa": "on"}' 3 >> $R/q02b_long.log
    run llamacpp-q4km-q25-$m qwen2.5-$m wlong:$n n1_long${n}_faoff '{"fa": "off"}' 3 >> $R/q02b_long.log
  done
done
unset VRAM_KILL_MB
cd ../.. && stamp "queue 02b done"
