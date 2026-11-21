#!/bin/bash
# T2 of G706 + G707 + G719: one full row. usage queue.sh SERVER_BINARY (prediction: prediction.md beside this file)
set -u
cd "$(dirname "$0")/../../../../.." || exit 2
export E2E1_SERVER=$1 ROW_DIR=research/n5/results/n37/t2_recovery E2E1_SERVER_ARGS="--stagnation-note on"
echo "$(date '+%F %T') start t2_rec load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$ROW_DIR/queue.log"
research/n5/results/n37/combined/tools/row.sh t2_rec e2e2 run,short,terse,validator,selfcheck,lessons,free \
    || echo "$(date '+%F %T') t2_rec rc=$?" >> "$ROW_DIR/queue.log"
echo "$(date '+%F %T') done load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$ROW_DIR/queue.log"
