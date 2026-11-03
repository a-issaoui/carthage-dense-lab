#!/bin/bash
# N5 queue 10 (2026-11-03): merge validation of research/n6-fixes after queue 09.
# (1) The changes since queue 09: E7 (test_dispatch_kernels' transfer check), C2 (native/test_o18b_ref), E8 (the
#     server is stamped; EC1 refuses a stale one).
# (2) On the exact tree: the full suite, release gate r1 --sanitize (byte-identical tier: the engine changed only in
#     comments and the server's stamp), EC1 v1 (now through the E8 check).
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q10; mkdir -p $R; LOG=research/n5/results/gpu_queue.log
exec >> $R/queue.out 2>&1
L="python3 tools/measuring_lock.py run --"; st=0  # st: 1 if any step failed (the exit status; Codex batch 2 #3)
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | $(sha256sum build/carthage-server build/libcarthage_bpts.so build/libcarthage_dense.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
stamp "test_o18b_ref"; timeout 1800 $L build/test_o18b_ref > $R/o18b_ref.log 2>&1; r=$?; [ $r -eq 0 ] || st=1; echo "   rc=$r $(tail -1 $R/o18b_ref.log)" >> $LOG
stamp "test_dispatch_kernels"
timeout 3600 $L python3 -m pytest -q -p no:cacheprovider tests/test_dispatch_kernels.py > $R/dispatch_kernels.log 2>&1
r=$?; [ $r -eq 0 ] || st=1; echo "   rc=$r $(tail -1 $R/dispatch_kernels.log)" >> $LOG
stamp "full suite"; timeout 14400 $L python3 tools/run_suite.py $R/suite > $R/suite.log 2>&1; r=$?; [ $r -eq 0 ] || st=1; echo "   rc=$r $(tail -1 $R/suite.log)" >> $LOG
stamp "release gate r1 --sanitize"; timeout 7200 $L python3 tools/release_gate.py check r1 --sanitize > $R/release_gate.log 2>&1; r=$?; [ $r -eq 0 ] || st=1; echo "   rc=$r $(tail -1 $R/release_gate.log)" >> $LOG
stamp "EC1 v1 validator"; timeout 3600 python3 tools/ec1v1_validate.py > $R/ec1v1.log 2>&1; r=$?; [ $r -eq 0 ] || st=1; echo "   rc=$r $(tail -1 $R/ec1v1.log)" >> $LOG
stamp "queue 10 done (rc $st)"; exit $st
