#!/bin/bash
# Preflight (two development tasks through run --self-list), then the held-out row once with the rig's own lists.
cd <repo-root> || exit 1
R=research/n5/results/n37/heldout_units; E=research/n5/results/claude_backend/e2e1
export E2E1_SERVER=/var/tmp/carthage-bin/carthage-server-dddba0b6 E2E1_SERVER_ARGS="--stagnation-note on --repeat-turn-results same"
export E2E1_KAT_CBIN=/models/carthage-archive/cbin-kat-dev/kat-dev-g64s.cbin E2E1_MAX_LEN_KAT=32768
V=run,short,terse,validator,selfcheck,lessons,free
stamp() { echo "== $* $(date '+%F %T') git $(git rev-parse --short HEAD) load $(cut -d' ' -f1-3 /proc/loadavg) models_free_gb $(df -BG --output=avail /models | tail -1 | tr -d ' G')" >> $R/queue.log; }
[ "$(df -BG --output=avail /models | tail -1 | tr -d ' G')" -ge 20 ] || { stamp "free disk under 20 GB: stop"; exit 3; }
stamp "preflight start"
python3 tools/measuring_lock.py run -- python3 $E/e2e1.py run --engine kat --suite e2e2 --thinking off --variant $V --self-list \
  --tasks binsearch,intervals --task-timeout 375 --work /var/tmp/carthage-e2e/heldout_units_pre --out $R/preflight.json > $R/preflight.log 2>&1
stamp "preflight rc $?"
grep "^e2e1:.*success" $R/preflight.log >> $R/queue.log
python3 -I -c '
import json, sys
d = json.load(open(sys.argv[1])); s = d["self_list"]
print("== preflight lists", s, [t["self_list"]["calls"] for t in d["tasks"]])
sys.exit(0 if s == {"on": True, "used": 2, "skipped": 0} else 1)' $R/preflight.json >> $R/queue.log 2>&1 || { stamp "preflight failed: the held-out row is not started"; exit 1; }
stamp "heldout start"
python3 tools/measuring_lock.py run -- python3 $E/e2e1.py run --engine kat --suite heldout --thinking off --variant $V --self-list \
  --task-timeout 375 --work /var/tmp/carthage-e2e/heldout_units --out $R/heldout_units.json > $R/heldout_units.log 2>&1
stamp "heldout end rc $?"
grep -c "^e2e1:.*success True" $R/heldout_units.log >> $R/queue.log
