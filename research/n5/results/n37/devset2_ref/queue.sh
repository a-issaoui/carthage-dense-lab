#!/bin/bash
# The devset2 reference row in batches (prediction.md beside this file): queue.sh SERVER_BINARY BATCH...
# A batch is NAME=task,task,...; it starts only if tasks x 435 s from now ends before STOP_AT (HH:MM today, optional).
set -u
cd "$(dirname "$0")/../../../../.." || exit 2
export E2E1_SERVER=$1 ROW_DIR=research/n5/results/n37/devset2_ref; shift
export E2E1_SERVER_ARGS="--stagnation-note on --repeat-turn-results same"
export E2E1_KAT_CBIN=/models/carthage-archive/cbin-kat-dev/kat-dev-g64s.cbin E2E1_MAX_LEN_KAT=32768
R=research/n5/results/n37/combined/tools/row.sh
V=run,build,short,terse,validator,selfcheck,lessons,free
for b in "$@"; do
    n=${b%%=*}; export ROW_TASKS=${b#*=}
    k=$(echo "$ROW_TASKS" | tr ',' '\n' | wc -l)
    if [ -n "${STOP_AT:-}" ] && [ $(( $(date +%s) + k * 435 )) -gt "$(date -d "$STOP_AT" +%s)" ]; then
        echo "$(date '+%F %T') $n not started: its worst case passes $STOP_AT" >> "$ROW_DIR/queue.log"; continue
    fi
    echo "$(date '+%F %T') start $n load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$ROW_DIR/queue.log"
    "$R" $n devset2 $V || echo "$(date '+%F %T') $n rc=$?" >> "$ROW_DIR/queue.log"
done
echo "$(date '+%F %T') done load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$ROW_DIR/queue.log"
