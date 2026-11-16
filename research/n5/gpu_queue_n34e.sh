#!/bin/bash
# N34 queue e (2026-11-16, budget about 4 h 20 min: the merge suite alone; its time is the suite's own, G445).
# The merge gate of research/n34-qwen36-llamacpp: the full suite on the exact tree (tools/run_suite.py). The branch
# changed the E2E harness (llama.cpp build and arguments, the nohdr / nodesc variants), tests, queue scripts, docs and
# the register; no engine source. No other GPU question is ready to fold in (G470 and G475 need tools not written).
# Prediction [calc from queue n33b on the same engine]: 2,974 passed + this branch's new tests, 0 failed, about 4 h 20.
# Run: python3 tools/measuring_lock.py run -- bash research/n5/gpu_queue_n34e.sh WORK (a fresh directory outside the
#   repo and not directly under /tmp: G383). Env: QE34_OUT (results/n34/qe).
set -u
W=${1:?a fresh work directory outside the repo}
cd "$(dirname "$0")/../.." || exit 2
R=${QE34_OUT:-research/n5/results/n34/qe}
mkdir -p "$R"
load() { cut -d' ' -f1-3 /proc/loadavg; }
echo "== start $(date +%T) git $(git rev-parse --short HEAD) load $(load)" | tee -a "$R/queue.log"
timeout --kill-after=60 21600 python3 tools/run_suite.py "$W.suite" > "$R/suite.log" 2>&1
rc=$?
echo "== suite rc $rc $(date +%T) load $(load)" | tee -a "$R/queue.log"
tail -1 "$R/suite.log" | tee -a "$R/queue.log"
cp "$W.suite/summary.json" "$R/suite_summary.json" 2>/dev/null
echo "== end $(date +%T)" | tee -a "$R/queue.log"
exit "$rc"
