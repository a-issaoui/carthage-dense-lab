#!/bin/bash
# N1 queue 02 (2026-11-03): GSM8K PA1 vs PA2 on the 1.5B (sets A, B), then full native context, speed screen against
# llama.cpp. First the release gate r1 check of
# this build (bench/baselines/run.py times only a gated build, ROADMAP V1), then wlong:8192 / 16384 / 32000 (common.LONG,
# disjoint WikiText-2 passages; 128 greedy tokens) for Qwen2.5-1.5B and 3B: Carthage M0 with the 32,768-row sidecar vs
# llama.cpp Q4_K_M with flash attention on, -ub 512 and -ub 2048; 3 runs each, under the 3,400 MiB cap.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/n1/results/gpu_queue.log; R=$PWD/research/n1/results; M=$PWD/models/cbin
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | $(sha256sum build/carthage-native build/libcarthage_dense.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
stamp "long context helps, 32k: full prefix vs the last 4k (rerun of queue 01's: max_len = the window now)"
for m in 1.5b 3b; do
  for p in full 4k; do
    extra=""; [ $p = 4k ] && extra="--prefix 3840"
    CARTHAGE_ROPE_TABLE=$M/qwen2.5-$m-m0.rope32768.bin timeout 7200 python3 tools/measuring_lock.py run -- python3 research/n1/long_nll.py $R/q02_long32k_${m}_$p.json $M/qwen2.5-$m-m0.cbin models/hf/Qwen2.5-${m^^}-Instruct 32768 256 4 $extra > $R/q02_long32k_${m}_$p.log 2>&1; echo "   $m $p rc=$?" >> $LOG
  done
  python3 research/n1/long_nll.py --delta $R/q02_long32k_${m}_4k.json $R/q02_long32k_${m}_full.json > $R/q02_long32k_${m}_delta.log 2>&1; echo "   $m: $(cat $R/q02_long32k_${m}_delta.log | tr '\n' ' ')" >> $LOG
done
stamp "GSM8K A / B, 1.5B PA1 vs PA2 (the task half of the PA2 gate; the Qwen2 quality.py sets have no tasks)"
for s in A B; do
  CARTHAGE_PA2=0 timeout 7200 python3 tools/measuring_lock.py run -- python3 tools/gsm8k_eval.py run n1_15b_pa1 $M/qwen2.5-1.5b-m0.cbin $s > $R/q02_gsm8k_pa1_$s.log 2>&1; echo "   pa1 $s rc=$? $(tail -1 $R/q02_gsm8k_pa1_$s.log)" >> $LOG
  CARTHAGE_PA2=1 timeout 7200 python3 tools/measuring_lock.py run -- python3 tools/gsm8k_eval.py run n1_15b_pa2 $M/qwen2.5-1.5b-m0.cbin $s > $R/q02_gsm8k_pa2_$s.log 2>&1; echo "   pa2 $s rc=$? $(tail -1 $R/q02_gsm8k_pa2_$s.log)" >> $LOG
  python3 tools/gsm8k_eval.py delta n1_15b_pa1 n1_15b_pa2 $s > $R/q02_gsm8k_delta_$s.log 2>&1; echo "   delta $s: $(tail -1 $R/q02_gsm8k_delta_$s.log)" >> $LOG
done
stamp "release gate r1 check"
timeout 7200 python3 tools/measuring_lock.py run -- python3 tools/release_gate.py check r1 > $R/q02_release_gate.log 2>&1; echo "   rc=$? $(tail -1 $R/q02_release_gate.log)" >> $LOG
cd bench/baselines || exit 1
export VRAM_KILL_MB=3400
run() { for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || echo "FAILED (rc $rc): $*"; return;; esac; done; }
for m in 1.5b 3b; do
  for n in 8192 16384 32000; do
    cd ../.. && stamp "wlong:$n $m" && cd bench/baselines
    run carthage-m0-q25-$m qwen2.5-$m wlong:$n n1_long "{\"env\": {\"CARTHAGE_ROPE_TABLE\": \"$M/qwen2.5-$m-m0.rope32768.bin\"}}" 3 >> $R/q02_long.log
    run llamacpp-q4km-q25-$m qwen2.5-$m wlong:$n n1_long_fa '{"fa": "on"}' 3 >> $R/q02_long.log
    run llamacpp-q4km-q25-$m qwen2.5-$m wlong:$n n1_long_fa_ub2048 '{"fa": "on", "ub": 2048}' 3 >> $R/q02_long.log
  done
done
unset VRAM_KILL_MB
cd ../.. && stamp "queue 02 done"
