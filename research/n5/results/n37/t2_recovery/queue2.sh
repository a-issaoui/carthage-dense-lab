#!/bin/bash
# Second row of the t2_rec configuration (same binary dce3c56f, same flags). usage queue2.sh SERVER_BINARY (prediction: prediction2.md)
set -u
cd "$(dirname "$0")/../../../../.." || exit 2
export E2E1_SERVER=$1 ROW_DIR=research/n5/results/n37/t2_recovery E2E1_SERVER_ARGS="--stagnation-note on"
echo "$(date '+%F %T') start t2_rec2 load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$ROW_DIR/queue.log"
research/n5/results/n37/combined/tools/row.sh t2_rec2 e2e2 run,short,terse,validator,selfcheck,lessons,free \
    || echo "$(date '+%F %T') t2_rec2 rc=$?" >> "$ROW_DIR/queue.log"
echo "$(date '+%F %T') done load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$ROW_DIR/queue.log"
