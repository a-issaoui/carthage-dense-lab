#!/bin/bash
# queue.sh : the combined experiment's GPU queue (prediction.md), cheap checks first. Each row waits for the lock
# itself; a row that exists is not run again. The held-out rows run once, after the three E2E-2 rows, with the
# configuration frozen at this commit (no tuning between them). The baseline held-out row is the stage 7
# configuration (variant run,short,terse; the breaker counting only) so the held-out gain has its own control.
# Environment: E2E1_SERVER = the reviewed server binary copied outside the tree.
set -u
cd "$(dirname "$0")/../../../../../.." || exit 2
T=research/n5/results/n37/combined/tools
L=research/n5/results/n37/combined/queue.log
mkdir -p research/n5/results/n37/combined
# G652: no stale waiting shells and no other harness on the host
[ "$(pgrep -fc 'until ! pgrep|e2e1.py run')" = 0 ] || { echo "== stale shells or another harness: stop" | tee -a "$L"; exit 5; }
for n in 1 2 3; do "$T/row.sh" e2e2_combined_r$n e2e2 || echo "== e2e2_combined_r$n did not finish clean" | tee -a "$L"; done
"$T/row.sh" heldout_combined heldout || echo "== heldout_combined did not finish clean" | tee -a "$L"
E2E1_SERVER_ARGS="--repeat-turn count" "$T/row.sh" heldout_baseline heldout run,short,terse \
  || echo "== heldout_baseline did not finish clean" | tee -a "$L"
echo "== queue end $(date +%F\ %T)" | tee -a "$L"
