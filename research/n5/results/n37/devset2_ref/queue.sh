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
    # the batch's line; a batch whose timeouts are mostly a tool waiting is an instrument failure and ends the queue
    # (N5 G775: 13 JavaScript tasks ran before anyone read the first)
    out=$([ -f "$ROW_DIR/$n.json" ] && python3 "$ROW_DIR/readout.py" "/var/tmp/carthage-e2e/$(basename "$ROW_DIR")" "$ROW_DIR/$n.json" 2>&1 | tee -a "$ROW_DIR/queue.log")
    if grep -q "^  INSTRUMENT" <<<"$out"; then
        echo "$(date '+%F %T') stopped after $n: instrument failure" >> "$ROW_DIR/queue.log"; exit 3
    fi
done
echo "$(date '+%F %T') done load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$ROW_DIR/queue.log"
