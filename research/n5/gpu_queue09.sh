#!/bin/bash
# N5 queue 09 (2026-11-03): the small-fixes batch of research/n5/FIXES.md on the GPU.
# (1) The tests the batch changed or added: B1 / A11 / B4 / C3 natively (test_gemv_ref: TRI at the 0.6B / 1.5B / 3B
#     shapes); pytest: the sidecar list (B4), the draft model (C1, also past the stored rows), production config (B2),
#     the harness (E1), the dispatch kernels (Codex #2 / #3), lookup.
# (2) D1: the per-role restoration budget of qwen3-0.6b-r52d-v6d6k6h6 (each role restored to fp16 in cbin_sim).
# (3) Merge validation on the exact tree: the full suite, release gate r1 --sanitize (byte-identical tier), EC1 v1.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q09; mkdir -p $R; LOG=research/n5/results/gpu_queue.log
exec >> $R/queue.out 2>&1
L="python3 tools/measuring_lock.py run --"
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | $(sha256sum build/carthage-server build/libcarthage_bpts.so build/libcarthage_dense.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
stamp "test_gemv_ref"; timeout 1800 $L build/test_gemv_ref > $R/gemv_ref.log 2>&1; echo "   rc=$? $(grep TRI1 $R/gemv_ref.log | tr '\n' ' ')" >> $LOG
stamp "batch tests"
timeout 7200 $L python3 -m pytest -q -p no:cacheprovider tests/test_dense_rope_sidecar.py tests/test_dense_draft.py \
  tests/test_production_config.py tests/test_baselines_harness.py tests/test_dispatch_kernels.py tests/test_dense_lookup.py > $R/batch_tests.log 2>&1
echo "   rc=$? $(tail -1 $R/batch_tests.log)" >> $LOG
stamp "D1 restoration budget r52d-v6d6k6h6"
for r in none q k v o gate up down head embed; do
  fp=$([ $r = none ] && echo "" || echo "--fp $r")
  timeout 1800 $L python3 tools/cbin_sim.py ppl models/cbin/qwen3-0.6b-r52d-v6d6k6h6.cbin data/q1-wt2-256x256.llscore $fp > $R/d1_$r.json 2> $R/d1_$r.log
  echo "   $r rc=$? $(cat $R/d1_$r.json)" >> $LOG
done
stamp "full suite"; timeout 14400 $L python3 tools/run_suite.py $R/suite > $R/suite.log 2>&1; echo "   rc=$? $(tail -1 $R/suite.log)" >> $LOG
stamp "release gate r1 --sanitize"; timeout 7200 $L python3 tools/release_gate.py check r1 --sanitize > $R/release_gate.log 2>&1; echo "   rc=$? $(tail -1 $R/release_gate.log)" >> $LOG
stamp "EC1 v1 validator"; timeout 3600 python3 tools/ec1v1_validate.py > $R/ec1v1.log 2>&1; echo "   rc=$? $(tail -1 $R/ec1v1.log)" >> $LOG
stamp "queue 09 done"
