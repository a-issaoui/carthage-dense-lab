#!/bin/bash
# Preflight (two development tasks with --ledger server), then the held-out row once with the server's own list in the
# turn's first user message (G802-G804 configuration). Only counts are written from the held-out row.
cd <repo-root> || exit 1
R=research/n5/results/n37/heldout_list0; E=research/n5/results/claude_backend/e2e1
S=/var/tmp/carthage-bin/carthage-server-list0-ec5525b4
mkdir -p $R
export E2E1_SERVER=$S E2E1_SERVER_ARGS="--stagnation-note on --repeat-turn-results same --ledger server --ledger-helper $PWD/tools/ledger_units.py"
export E2E1_KAT_CBIN=/models/carthage-archive/cbin-kat-dev/kat-dev-g64s.cbin E2E1_MAX_LEN_KAT=32768
V=run,short,terse,validator,selfcheck,lessons,free
stamp() { echo "== $* $(date '+%F %T') git $(git rev-parse --short HEAD) server $(sha256sum $S | cut -c1-12) load $(cut -d' ' -f1-3 /proc/loadavg) models_free_gb $(df -BG --output=avail /models | tail -1 | tr -d ' G')" >> $R/queue.log; }
[ "$(df -BG --output=avail /models | tail -1 | tr -d ' G')" -ge 20 ] || { stamp "free disk under 20 GB: stop"; exit 3; }
stamp "preflight start"
python3 tools/measuring_lock.py run -- python3 $E/e2e1.py run --engine kat --suite e2e2 --thinking off --variant $V \
  --tasks binsearch,intervals --task-timeout 375 --work /var/tmp/carthage-e2e/heldout_list0_pre --out $R/preflight.json > $R/preflight.log 2>&1
stamp "preflight rc $?"
grep "^e2e1:.*success" $R/preflight.log >> $R/queue.log
P=$(grep -c "ledger list placed in message" /var/tmp/carthage-e2e/heldout_list0_pre/server.err)
echo "== preflight lists placed $P" >> $R/queue.log
[ "$P" -ge 2 ] || { stamp "preflight failed: the held-out row is not started"; exit 1; }
stamp "heldout start"
python3 tools/measuring_lock.py run -- python3 $E/e2e1.py run --engine kat --suite heldout --thinking off --variant $V \
  --task-timeout 375 --work /var/tmp/carthage-e2e/heldout_list0 --out $R/heldout_list0.json > $R/heldout_list0.log 2>&1
stamp "heldout end rc $?"
echo "== passed $(grep -c '^e2e1:.*success True' $R/heldout_list0.log) of $(grep -c '^e2e1:.*success' $R/heldout_list0.log) timeouts $(grep -c '^e2e1:.*success False (timeout)' $R/heldout_list0.log) lists placed $(grep -c 'ledger list placed in message' /var/tmp/carthage-e2e/heldout_list0/server.err) not placed $(grep -c 'ledger list not placed' /var/tmp/carthage-e2e/heldout_list0/server.err)" >> $R/queue.log
