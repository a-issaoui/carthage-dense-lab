#!/bin/bash
# N5 queue 59 (2026-11-10): G214 - what the 7B draft step spends inside its CUDA graph (on the served file since b05a732).
# G205's trace saw the draft graph only as a whole (490 launches, median 19.51 ms, no node rows), so this run traces nodes.
#  1. nsys --cuda-graph-trace=node, bench 32 tokens (the G205 protocol: K1..K3 groups), served config: per-kernel time,
#     launches and in-graph gaps per draft step.
#  2. ncu on kernels inside bpts.draft ranges (--graph-profiling node), SpeedOfLight + MemoryWorkloadAnalysis, the first
#     600 matching launches (~2 draft steps [estimate]): DRAM bytes and achieved bandwidth per kernel.
# Prediction [calc / estimate] per draft step (G214): wall 19.5 ms; 2,447 MB of high planes = 12.7 ms at 192 GB/s;
# kernel busy >= 18.5 ms with in-graph gaps <= 1 ms (~300 nodes x ~2 us [estimate]); the high-plane GEMVs carry
# >= 85% of the busy time at ~130-140 GB/s achieved [estimate]; DRAM bytes per step 2.45-2.6 GB (planes + head + KV).
# A miss > 15% on any of these is a model bug to explain before a lever is chosen.
# Accuracy-free profiling: no timed rows (the profilers set the clocks they need). After: the read-out (CPU).
# Invalidated by: a native source or build change (the stamps), the model.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q59; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
export CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10  # the served 7B config
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 59 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
F=$M/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin; P=research/x5/results/l1_specplain_prompts

preflight --models "qwen2.5-7b-bpts-gptq-had-ao-mse-gh"

step "nsys node draft" nsys_node.log $L timeout 1200 nsys profile --trace=cuda,nvtx --cuda-graph-trace=node \
  --sample=none --cpuctxsw=none --force-overwrite true -o "$R/k3_node" build/carthage-bpts bench "$F" "$P" 32
idle || busy

# push / pop ranges take a trailing slash; both the top-level and the nested form, so either nesting matches
step "ncu draft kernels" ncu_draft.log $L timeout 2400 ncu --nvtx --nvtx-include "bpts.draft/" \
  --nvtx-include "bpts.pass/bpts.draft/" --graph-profiling node --section SpeedOfLight \
  --section MemoryWorkloadAnalysis --launch-count 600 --force-overwrite -o "$R/draft" \
  build/carthage-bpts bench "$F" "$P" 16
idle || busy
stamp "queue 59 done (rc $st)"
