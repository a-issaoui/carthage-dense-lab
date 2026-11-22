#!/bin/bash
# G793: the languages' baseline rows on the current rig (box G777, client end G778), no gate, no lists.
# lang_base.sh BATCH... ; a batch is NAME=task,task,...  Results: research/n5/results/n37/lang_base
set -u
cd <repo-root> || exit 2
export ROW_DIR=research/n5/results/n37/lang_base
mkdir -p "$ROW_DIR"
export E2E1_SERVER=/var/tmp/carthage-bin/carthage-server-dddba0b6
export E2E1_SERVER_ARGS="--stagnation-note on --repeat-turn-results same"
export E2E1_KAT_CBIN=/models/carthage-archive/cbin-kat-dev/kat-dev-g64s.cbin E2E1_MAX_LEN_KAT=32768
R=research/n5/results/n37/combined/tools/row.sh
V=run,build,short,terse,validator,selfcheck,lessons,free
cp "$0" "$ROW_DIR/queue.sh"
for b in "$@"; do
    n=${b%%=*}; export ROW_TASKS=${b#*=}
    echo "$(date '+%F %T') start $n git $(git rev-parse --short HEAD) load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$ROW_DIR/queue.log"
    "$R" "$n" devset2 $V || echo "$(date '+%F %T') $n rc=$?" >> "$ROW_DIR/queue.log"
    [ -f "$ROW_DIR/$n.json" ] && python3 research/n5/results/n37/devset2_ref/readout.py "/var/tmp/carthage-e2e/lang_base" "$ROW_DIR/$n.json" >> "$ROW_DIR/queue.log" 2>&1
done
echo "$(date '+%F %T') done load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$ROW_DIR/queue.log"
