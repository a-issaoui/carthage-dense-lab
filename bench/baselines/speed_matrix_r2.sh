#!/usr/bin/env bash
# Reruns after speed_matrix.sh (2026-10-28; reasons in speed_matrix.sh.note): w128 r2 for the three cells that ran
# beside CPU benchmarks, and the library cells, whose r1 rows were refused before timing (the library's source stamp
# no longer matched: native/sampling.h was being edited). Library cells here time the stamped build of master.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export VRAM_KILL_MB=3400
fail=0
run() { local o rc; for _ in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || { echo "FAILED (rc $rc): $*"; fail=1; }; return;; esac
  done; echo "$o"; echo "FAILED (GPU still busy): $*"; fail=1; }
tag=${1:-r2}
if [ "$tag" = r2 ]; then
  for e in carthage carthage-down6 carthage-c4a5; do
    run "$e" qwen3-0.6b w128 r2 '{}' 3
  done
  run carthage-c4a5-lib qwen3-0.6b w1 r2 '{}' 3
fi
for e in carthage-lib carthage-c4a5-lib carthage-all6h6-lib; do
  run "$e" qwen3-0.6b w1s "$tag" '{}' 3
done
echo "$tag done"
exit $fail
# r3 (appended 2026-10-28 after r2): the same library w1s rows on the build with the faster CPU sampler (native/sampling.h:
# sorted head, parallel exp terms; draw-identical, so the fixed-seed tokens must equal r2's). Run separately:
#   bash speed_matrix_r2.sh r3
