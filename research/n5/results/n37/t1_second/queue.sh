#!/bin/bash
# The second-session probe (prediction.md beside this file). Waits for the measuring lock, then one run of 19 tasks.
set -u
cd <repo-root> || exit 2
D=<scratch>
export E2E1_SERVER=<scratch>/carthage-server-dddba0b6 E2E1_SERVER_ARGS="--stagnation-note on --repeat-turn-results same"
export E2E1_KAT_CBIN=/models/carthage-archive/cbin-kat-dev/kat-dev-g64s.cbin E2E1_MAX_LEN_KAT=32768
while ! python3 tools/measuring_lock.py check > /dev/null 2>&1; do timeout 30 tail -f /dev/null; done
echo "== start $(date '+%F %T') load $(cut -d' ' -f1-3 /proc/loadavg)" >> $D/res/queue.log
python3 tools/measuring_lock.py run -- python3 $D/run2.py $D/fire_g64s.json <work>/gptq/g64s_w32 -- run --engine kat \
  --suite e2e2 --thinking off --variant run,short,terse,validator,selfcheck,lessons,free --task-timeout 375 \
  --work <work>/second_g64s --out $D/res/second_g64s.json > $D/res/second_g64s.log 2>&1
echo "== end rc $? $(date '+%F %T') load $(cut -d' ' -f1-3 /proc/loadavg)" >> $D/res/queue.log
grep "^e2e1:" $D/res/second_g64s.log >> $D/res/queue.log
