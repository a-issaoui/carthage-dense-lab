#!/bin/bash
# X5 serialized GPU queue 6 (2026-11-01 morning): after queue 5. Rebuild (7B server option fix, L-D2 draft); the served
# 7B test again; L-D2 exactness (specplain with the 2-plane draft); then quiet: the X-MK microbenchmark and the L-D2
# screen (+ confirmation A/B if a config screens in). No source edits while it runs.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
S=/tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad
stamp() {
  echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | $(sha256sum build/carthage-server build/carthage-bpts build/libcarthage_bpts.so 2>/dev/null | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG
  echo "   driver/gpu: $(nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg)" >> $LOG
}
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
until grep -q "queue 5 done" $LOG; do sleep 30; done
stamp "build"; make build/carthage-server build/carthage-bpts build/libcarthage_bpts.so > $R/q6_build.log 2>&1; echo "   rc=$? $(grep -ciE 'warning|error' $R/q6_build.log) warning/error lines" >> $LOG
stamp "served 7B test"; lock python3 -m pytest -q -p no:cacheprovider "tests/test_serve_gpu.py::test_native_server_7b_reuse_and_warm_keep_greedy_answers" "tests/test_serve_gpu.py::test_native_server_lookup_keeps_greedy_answers" > $R/q6_served7b.log 2>&1; echo "   rc=$? $(grep -E 'passed|failed' $R/q6_served7b.log | tail -1)" >> $LOG
for k in 3 5; do stamp "7B specplain, 2-plane draft, K$k"; CARTHAGE_DRAFT_PLANES=2 CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10 lock build/carthage-bpts specplain models/cbin/qwen2.5-7b-bpts-gptq-had.cbin $R/l1_specplain_prompts.json 128 $k > $R/q6_specplain_p2k$k.log 2>&1; echo "   $(tail -1 $R/q6_specplain_p2k$k.log)" >> $LOG; done
echo "X-MK microbenchmark" > $MARK; stamp "X-MK microbenchmark (o/down-sized chain; and q/k/v-sized)"
for shape in "1024 1024 56" "2048 2048 28"; do lock $S/mk_bench $shape >> $LOG 2>&1; done
echo "L-D2 screen" > $MARK; stamp "L-D2 screen (quiet): d0a, p2k3, p2k4, p2k5, d0b"
cfg() { echo "{\"K\": $1, \"env\": {\"CARTHAGE_DRAFT_PLANES\": $2, \"CARTHAGE_LO_CACHE_MB\": 240, \"CARTHAGE_DRAFT_TAU\": 0.4, \"OMP_WAIT_POLICY\": \"ACTIVE\", \"OMP_NUM_THREADS\": \"10\"}}"; }
run() { for i in $(seq 240); do o=$(cd bench/baselines && VRAM_KILL_MB=3400 python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "   $o" >> $LOG; return;; esac; done; }
run carthage-bpts-q25-7b qwen2.5-7b w1 ld2_d0a "$(cfg 3 3)" 3
run carthage-bpts-q25-7b qwen2.5-7b w1 ld2_p2k3 "$(cfg 3 2)" 3
run carthage-bpts-q25-7b qwen2.5-7b w1 ld2_p2k4 "$(cfg 4 2)" 3
run carthage-bpts-q25-7b qwen2.5-7b w1 ld2_p2k5 "$(cfg 5 2)" 3
run carthage-bpts-q25-7b qwen2.5-7b w1 ld2_d0b "$(cfg 3 3)" 3
python3 research/x5/ld2_screen.py > $R/ld2_screen.log 2>&1; cat $R/ld2_screen.log >> $LOG
best=$(tail -1 $R/ld2_screen.log)
if [ "$best" != "none" ] && [ -n "$best" ]; then
  k=${best#ld2_p2k}; stamp "L-D2 confirmation A/B: 2-plane K$k vs 3-plane K3 (orders c 0 0 c / 0 c c 0)"
  n=0; for order in "c 0 0 c" "0 c c 0"; do for x in $order; do n=$((n + 1))
    if [ "$x" = c ]; then run carthage-bpts-q25-7b qwen2.5-7b w1 "ld2ab_d2_b${n}" "$(cfg "$k" 2)" 3; else run carthage-bpts-q25-7b qwen2.5-7b w1 "ld2ab_d0_b${n}" "$(cfg 3 3)" 3; fi
  done; done
  python3 research/x5/lps_pipe_ab.py ld2ab > $R/ld2_ab.log 2>&1; grep -v "raw" $R/ld2_ab.log >> $LOG
fi
rm -f $MARK
stamp "queue 6 done"
