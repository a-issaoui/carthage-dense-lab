#!/bin/bash
# N33 queue b (2026-11-16, budget about 4 h 20 min: a 1-min dry run, a 6-min 30B probe, then the merge suite, ~4 h).
# Questions folded in:
#   G448 (a): the abort latency on the served 30B. A 20,000-token prompt dropped after 10 s; prediction [calc]: the
#     next request's first event within one group (1,536 rows / 192 tok/s = 8.0 s) + the writer's 1 s hang-up check,
#     so <= 9 s; the repeat of the prompt reuses whole groups: 1,536 or 3,072 rows (10-11 s at 192 tok/s = 1,920-2,112
#     rows: one group done, the second stopped at its end) [calc]. A miss over 15% is explained before G448 closes.
#   The merge gate: the full suite on the exact tree (tools/run_suite.py, its per-file budgets from G445).
# Decision rule: the probe's numbers are recorded either way (they do not gate the suite); the suite gates the merge.
# Run: python3 tools/measuring_lock.py run -- bash research/n5/gpu_queue_n33b.sh WORK (a fresh directory outside
#   the repo and not directly under /tmp: G383). Env: QB_OUT (results/n33/qb); a dry run: QB_DRY=1 (no 30B, no suite).
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QB_OUT:-research/n5/results/n33/qb}
mkdir -p "$R"
load() { cut -d' ' -f1-3 /proc/loadavg; }
echo "== start $(date +%T) git $(git rev-parse --short HEAD) load $(load)" | tee -a "$R/queue.log"
timeout --kill-after=30 300 python3 research/n5/results/n33/abort_probe.py "$W.dry" "$R/abort_dry.json" --engine fake \
    --tokens 6000 --drop-s 2 > "$R/abort_dry.log" 2>&1
r=$?
echo "== dry run rc $r $(date +%T) $(cat "$R/abort_dry.json" 2>/dev/null)" | tee -a "$R/queue.log"
[ "$r" = 0 ] || { echo "== dry run failed: stop" | tee -a "$R/queue.log"; exit 2; }
[ "${QB_DRY:-0}" = 1 ] && { echo "== QB_DRY: stop after the dry run" | tee -a "$R/queue.log"; exit 0; }
timeout --kill-after=30 1200 python3 research/n5/results/n33/abort_probe.py "$W.30b" "$R/abort_30b.json" \
    > "$R/abort_30b.log" 2>&1
r=$?
echo "== 30b probe rc $r $(date +%T) load $(load) $(cat "$R/abort_30b.json" 2>/dev/null)" | tee -a "$R/queue.log"
timeout --kill-after=60 21600 python3 tools/run_suite.py "$W.suite" > "$R/suite.log" 2>&1
rc=$?
echo "== suite rc $rc $(date +%T) load $(load)" | tee -a "$R/queue.log"
tail -1 "$R/suite.log" | tee -a "$R/queue.log"
cp "$W.suite/summary.json" "$R/suite_summary.json" 2>/dev/null
echo "== end $(date +%T)" | tee -a "$R/queue.log"
exit "$rc"
