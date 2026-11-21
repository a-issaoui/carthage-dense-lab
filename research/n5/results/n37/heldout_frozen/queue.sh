#!/bin/bash
# The held-out row on the frozen configuration, once. usage queue.sh SERVER_BINARY (prediction: prediction.md)
set -u
cd "$(dirname "$0")/../../../../.." || exit 2
export E2E1_SERVER=$1 ROW_DIR=research/n5/results/n37/heldout_frozen E2E1_SERVER_ARGS=""
echo "$(date '+%F %T') start heldout_frozen load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$ROW_DIR/queue.log"
research/n5/results/n37/combined/tools/row.sh heldout_frozen heldout run,short,terse,validator,selfcheck,lessons,free \
    || echo "$(date '+%F %T') heldout_frozen rc=$?" >> "$ROW_DIR/queue.log"
echo "$(date '+%F %T') done load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$ROW_DIR/queue.log"
