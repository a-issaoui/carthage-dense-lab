#!/bin/bash
# G790 T1: the model writes its own requirement list per task (gen3.py), then the 10 unstable tasks run with it.
# Rule (register row): 7 or more of 10 earns a full row; 5 or fewer cancels this form; 6 repeats once. Baseline 3, 4, 4;
# the outside lists gave 9.
set -u
cd <repo-root> || exit 2
R=research/n5/results/n37/t1_ledger
T=paginate,version,logstats,grep,winner,table,getpath,inventory,wordfreq,undo
S=/var/tmp/carthage-bin/carthage-server-dddba0b6
export E2E1_SERVER=$S E2E1_SERVER_ARGS="--stagnation-note on --repeat-turn-results same"
export E2E1_KAT_CBIN=/models/carthage-archive/cbin-kat-dev/kat-dev-g64s.cbin E2E1_MAX_LEN_KAT=32768
while ! python3 tools/measuring_lock.py check > /dev/null 2>&1; do timeout 30 tail -f /dev/null; done
echo "== start $(date '+%F %T') git $(git rev-parse --short HEAD) load $(cut -d' ' -f1-3 /proc/loadavg)" >> $R/queue.log
python3 tools/measuring_lock.py run -- python3 $R/gen3.py $S $R/gen.json $R/notes $T > $R/gen.log 2>&1
rc=$?; echo "== gen rc $rc $(date '+%F %T')" >> $R/queue.log
[ $rc -eq 0 ] || exit 1
python3 tools/measuring_lock.py run -- python3 research/n5/results/claude_backend/e2e1/e2e1.py run --engine kat \
  --suite e2e2 --thinking off --variant run,short,terse,validator,selfcheck,lessons,free --task-notes $R/notes \
  --task-timeout 375 --tasks $T --work /var/tmp/carthage-e2e/t1_ledger --out $R/t1_ledger.json > $R/t1_ledger.log 2>&1
echo "== end rc $? $(date '+%F %T') load $(cut -d' ' -f1-3 /proc/loadavg)" >> $R/queue.log
grep "^e2e1:" $R/t1_ledger.log >> $R/queue.log
