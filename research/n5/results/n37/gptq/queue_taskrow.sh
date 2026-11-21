#!/bin/bash
# The task row of the group-64 file at the 32,768 window: usage queue_taskrow.sh SERVER_BINARY [NAME]
# (prediction and rule: prediction_taskrow.md beside this file)
set -u
cd "$(dirname "$0")/../../../../.." || exit 2
export E2E1_SERVER=$1 ROW_DIR=research/n5/results/n37/gptq E2E1_SERVER_ARGS="--stagnation-note on"
export E2E1_KAT_CBIN=/models/carthage-archive/cbin-kat-dev/kat-dev-g64s.cbin E2E1_MAX_LEN_KAT=32768
N=${2:-g64s_w32}
echo "$(date '+%F %T') start $N load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$ROW_DIR/queue.log"
research/n5/results/n37/combined/tools/row.sh "$N" e2e2 run,short,terse,validator,selfcheck,lessons,free \
    || echo "$(date '+%F %T') $N rc=$?" >> "$ROW_DIR/queue.log"
echo "$(date '+%F %T') done load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$ROW_DIR/queue.log"
