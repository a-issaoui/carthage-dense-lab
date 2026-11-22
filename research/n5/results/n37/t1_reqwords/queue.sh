#!/bin/bash
cd <repo-root> || exit 1
R=research/n5/results/n37/t1_reqwords; E=research/n5/results/claude_backend/e2e1
echo "== start $(date '+%F %T') git $(git rev-parse --short HEAD) load $(cut -d' ' -f1-3 /proc/loadavg)" >> $R/queue.log
for n in 1 2 3; do
E2E1_SERVER=/var/tmp/carthage-bin/carthage-server-dddba0b6 E2E1_SERVER_ARGS="--stagnation-note on --repeat-turn-results same" \
E2E1_KAT_CBIN=/models/carthage-archive/cbin-kat-dev/kat-dev-g64s.cbin E2E1_MAX_LEN_KAT=32768 \
python3 tools/measuring_lock.py run -- python3 $E/e2e1.py run --engine kat --suite e2e2 --thinking off \
  --variant run,short,terse,validator,selfcheck,lessons,free --task-notes $R/notes \
  --tasks movefn --task-timeout 375 \
  --work /var/tmp/carthage-e2e/t1_reqwords_$n --out $R/run$n.json > $R/run$n.log 2>&1
echo "== run $n rc $? $(date '+%F %T')" >> $R/queue.log
grep "^e2e1:.*success" $R/run$n.log >> $R/queue.log
done
