#!/bin/bash
# N1 queue 08 (2026-11-03): A1 step 1. Queue 06 measured O19 (one K / V load per KV head for all G heads) at 1.12-1.25x
# the default decode, but its per-position cost still scales with G (0.41 G vs 0.56 G of the single-read cost), so the
# G-proportional cost is not mainly DRAM re-reads. Hypothesis: per-(row, head) work (a 5-step warp-shuffle reduction and
# two exps per row per head) makes both kernels issue / latency bound.
# Prediction [calc] at 32k, 1.5B: DRAM throughput well below peak (< 50% of the ~170 GB/s seen by the weight GEMVs) for
# both decode_attention_as1_quant_kernel and o19_part_kernel; stalls dominated by shuffle / dependency waits, not memory.
# ncu replays each kernel: its durations are not timings; queue 06 gives the times.
cd "$(dirname "$0")/../.." || exit 1
R=research/n1/results/q08_ncu; mkdir -p $R; LOG=research/n1/results/gpu_queue.log
exec >> $R/queue.out 2>&1
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | $(sha256sum build/libcarthage_dense.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
M=models/cbin; P="python3 research/n1/decode_probe.py $M/qwen2.5-1.5b-m0.cbin $M/qwen2.5-1.5b-m0.rope32768.bin models/hf/Qwen2.5-1.5B-Instruct 32000 3"
S="--section SpeedOfLight --section MemoryWorkloadAnalysis --section WarpStateStats --section SchedulerStats --section ComputeWorkloadAnalysis --section Occupancy --section LaunchStats"
for kv in "as1:decode_attention_as1_quant_kernel:0" "o19:o19_part_kernel:1"; do
  IFS=: read -r tag kern o19 <<< "$kv"
  stamp "ncu decode attention $tag at 32k, 1.5B"
  CARTHAGE_O19=$o19 timeout 3600 python3 tools/measuring_lock.py run -- ncu --kernel-name-base demangled --kernel-name "regex:$kern" \
    --launch-count 28 $S --csv --page details $P > $R/ncu_$tag.csv 2> $R/ncu_$tag.err
  echo "   rc=$? $(grep -c "$kern" $R/ncu_$tag.csv) rows" >> $LOG
done
stamp "queue 08 done"
