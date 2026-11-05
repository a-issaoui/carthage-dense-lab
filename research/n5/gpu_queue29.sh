#!/bin/bash
# N5 queue 29 (2026-11-06): research/n12-fusions. A18: the verifier's cost curve and the data for an offline speculation
# study, short by design (user 2026-11-06: long runs minimal; no suite here: this branch's single suite runs at its end,
# with TRW1's adoption). No engine source or build changed since r2 (the stamps; the kernels = r2's). Fail fast:
#  0. Preflight (queue_lib): the 1.5B / 3B / 0.5B draft pinned.
#  1. The S6 exactness contract on Qwen2.5 and the offline model's check: carthage-native lookup (adaptive K <= 8,
#     ngram 3, 256 tokens) over the 10 prompts (S6's five + five agent-like), both models: every lookup run identical to
#     plain greedy, and its tokens per pass / speedup (the offline simulation must match them within 15%).
#  2. T(M): vprof, M = 1..9 rows (a draft of K = M - 1 plus the current token), context 128, both models (and the 0.5B
#     draft at M = 1: its per-token cost).
#  3. The streams: plain greedy continuations of the 10 prompts, both models (tools/spec_streams.py streams).
#  4. The 0.5B draft's teacher-forced argmax on both streams (tools/spec_streams.py draft-tf).
#  5. tools/pred_check.py on q29.json.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q29; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 29 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
P=research/n5/a18/prompts_a18.json

preflight --models "qwen2.5-1.5b-m0 qwen2.5-3b-m0 qwen2.5-0.5b-rtn-w4g64" --kernels r2

# 1. exactness on Qwen2.5 and the measured lookup (the offline model's check)
for m in 1.5b 3b; do
  step "lookup $m: adaptive K <= 8, ngram 3, 256 tokens, 10 prompts (S6 on Qwen2.5)" lookup_$m.log \
    $L timeout "$(T "lookup $m" --default 900)" build/carthage-native lookup "$M/qwen2.5-$m-m0.cbin" $P -8 3 256
  idle || busy
done

# 2. the verifier's cost curve
for m in 1.5b 3b; do
  for r in 1 2 3 4 5 6 7 8 9; do
    step "vprof $m M=$r 128" vprof_${m}_m$r.log $L timeout "$(T "vprof" --default 300)" \
      build/carthage-native vprof "$M/qwen2.5-$m-m0.cbin" $r 50 same 128
  done
  idle || busy
done
step "vprof 0.5b draft M=1 128" vprof_0.5b_m1.log $L timeout "$(T "vprof" --default 300)" \
  build/carthage-native vprof "$M/qwen2.5-0.5b-rtn-w4g64.cbin" 1 50 same 128
idle || busy

# 3-4. the streams and the draft's teacher-forced predictions
for m in 1.5b 3b; do
  step "streams $m (10 prompts, 256 tokens)" streams_$m.log $L timeout "$(T "streams" --default 900)" \
    python3 tools/spec_streams.py streams "$M/qwen2.5-$m-m0.cbin" $P "$R/streams_$m.json" --max-new 256
  idle || busy
  step "draft-tf 0.5b on the $m streams" draft_tf_$m.log $L timeout "$(T "draft-tf" --default 1800)" \
    python3 tools/spec_streams.py draft-tf "$M/qwen2.5-0.5b-rtn-w4g64.cbin" $P "$R/streams_$m.json" "$R/draft_tf_$m.json"
  idle || busy
done

step "predicted vs measured: queue 29" pred_check_q29.log python3 tools/pred_check.py research/n5/predictions/q29.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q29.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 29 done (rc $st)"; exit $st
