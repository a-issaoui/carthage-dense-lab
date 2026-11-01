#!/bin/bash
# X5 X-DET: the EC1 / H03 exactness suite in a loop on an otherwise idle GPU; any mismatch leaves a forensics record in
# research/x5/results/forensics/. One line per run in research/x5/results/xdet.log.
cd "$(dirname "$0")/../.." || exit 1
n=${1:-20}
for i in $(seq "$n"); do
  for t in $(seq 240); do
    o=$(python3 tools/measuring_lock.py run -- python3 -m pytest -q -p no:cacheprovider tests/test_ec1v1_reuse.py 2>&1); rc=$?
    case "$o" in *"GPU BUSY"*) sleep 30;; *) break;; esac
  done
  echo "$(date '+%F %T') run $i rc=$rc $(echo "$o" | grep -E 'passed|failed' | tail -1) $(echo "$o" | grep -o 'forensics: [^)]*' | head -3 | tr '\n' ' ')"
done
echo "xdet done"
