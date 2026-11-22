#!/bin/bash
# G790 T2 repeat: the model writes its own requirement list for each of the 32 tasks (t1_ledger/gen3.py), then the full row.
# Rule (register row): 28 or more is a candidate; 26 or 27 no claim; 25 or fewer no gain. References 25, 26, 25.
set -u
cd <repo-root> || exit 2
R=research/n5/results/n37/t2_ledger2
T=
S=/var/tmp/carthage-bin/carthage-server-dddba0b6
export E2E1_SERVER=$S E2E1_SERVER_ARGS="--stagnation-note on --repeat-turn-results same"
export E2E1_KAT_CBIN=/models/carthage-archive/cbin-kat-dev/kat-dev-g64s.cbin E2E1_MAX_LEN_KAT=32768
while ! python3 tools/measuring_lock.py check > /dev/null 2>&1; do timeout 30 tail -f /dev/null; done
echo "== start $(date '+%F %T') git $(git rev-parse --short HEAD) load $(cut -d' ' -f1-3 /proc/loadavg)" >> $R/queue.log
python3 tools/measuring_lock.py run -- python3 research/n5/results/n37/t1_ledger/gen3.py $S $R/gen.json $R/notes > $R/gen.log 2>&1
rc=$?; echo "== gen rc $rc $(date '+%F %T')" >> $R/queue.log
[ $rc -eq 0 ] || exit 1
python3 tools/measuring_lock.py run -- python3 research/n5/results/claude_backend/e2e1/e2e1.py run --engine kat \
  --suite e2e2 --thinking off --variant run,short,terse,validator,selfcheck,lessons,free --task-notes $R/notes \
  --task-timeout 375 --work /var/tmp/carthage-e2e/t2_ledger2 --out $R/t2_ledger2.json > $R/t2_ledger2.log 2>&1
echo "== end rc $? $(date '+%F %T') load $(cut -d' ' -f1-3 /proc/loadavg)" >> $R/queue.log
grep "^e2e1:" $R/t2_ledger2.log >> $R/queue.log
