#!/bin/bash
# N1 queue 04 (2026-11-03): merge validation on the exact committed tree, as for x5: the full suite, release gate r1
# with Compute Sanitizer, the EC1 v1 validator, the 2 opt-in VRAM-pressure tests.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/n1/results/gpu_queue.log; R=$PWD/research/n1/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | $(sha256sum build/carthage-server build/libcarthage_bpts.so build/libcarthage_dense.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
stamp "full suite"; timeout 14400 python3 tools/measuring_lock.py run -- python3 tools/run_suite.py $R/q04_suite > $R/q04_suite.log 2>&1; echo "   rc=$? $(tail -1 $R/q04_suite.log)" >> $LOG
stamp "release gate r1 --sanitize"; timeout 7200 python3 tools/measuring_lock.py run -- python3 tools/release_gate.py check r1 --sanitize > $R/q04_release_gate.log 2>&1; echo "   rc=$? $(tail -1 $R/q04_release_gate.log)" >> $LOG
stamp "EC1 v1 validator"; timeout 3600 python3 tools/ec1v1_validate.py > $R/q04_ec1v1.log 2>&1; echo "   rc=$? $(tail -1 $R/q04_ec1v1.log)" >> $LOG
stamp "opt-in pressure tests"; CARTHAGE_TEST_VRAM_PRESSURE=1 timeout 3600 python3 tools/measuring_lock.py run -- python3 -m pytest -q -p no:cacheprovider tests/test_serve_vram_pressure.py > $R/q04_pressure.log 2>&1; echo "   rc=$? $(tail -1 $R/q04_pressure.log)" >> $LOG
stamp "queue 04 done"
