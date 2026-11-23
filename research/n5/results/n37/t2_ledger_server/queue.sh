#!/bin/bash
# G790 stage 1 / G791: the server end gate and the server's own requirement list, full row (FINAL_SPEC 3.5).
# t1_gate.sh SERVER_BINARY ; 32 tasks, run 1 (the repeat only if run 1 >= 30), arm C: --ledger server, no rig list.
set -u
cd <repo-root> || exit 1
R=research/n5/results/n37/t2_ledger_server; E=research/n5/results/claude_backend/e2e1
mkdir -p $R; cp "$0" $R/queue.sh
T=
echo "== start $(date '+%F %T') git $(git rev-parse --short HEAD) server $(sha256sum "$1" | cut -c1-12) load $(cut -d' ' -f1-3 /proc/loadavg) models_free_gb $(df -BG --output=avail /models | tail -1 | tr -d ' G')" >> $R/queue.log
for n in ${RUNS:-1}; do
E2E1_SERVER=$1 E2E1_SERVER_ARGS="--stagnation-note on --repeat-turn-results same --ledger server --ledger-helper $PWD/tools/ledger_units.py" \
E2E1_KAT_CBIN=/models/carthage-archive/cbin-kat-dev/kat-dev-g64s.cbin E2E1_MAX_LEN_KAT=32768 \
python3 tools/measuring_lock.py run -- python3 $E/e2e1.py run --engine kat --suite e2e2 --thinking off \
  --variant run,short,terse,validator,selfcheck,lessons,free \
  --task-timeout 375 \
  --work /var/tmp/carthage-e2e/t2_ledger_server_$n --out $R/run$n.json > $R/run$n.log 2>&1
echo "== run $n rc $? $(date '+%F %T') load $(cut -d' ' -f1-3 /proc/loadavg)" >> $R/queue.log
grep "^e2e1:.*success" $R/run$n.log >> $R/queue.log
done
echo "== done $(date '+%F %T')" >> $R/queue.log
