#!/bin/bash
# T1 of G731 and G740 (3) against t2_rec / t2_rec2: usage queue.sh SERVER_BINARY (prediction: prediction.md beside this file)
set -u
cd "$(dirname "$0")/../../../../.." || exit 2
export E2E1_SERVER=$1 ROW_DIR=research/n5/results/n37/t1_g731_order
export E2E1_SERVER_ARGS="--stagnation-note on --repeat-turn-edited remind --tool-result-order call"
export E2E1_KAT_CBIN=/models/carthage-archive/cbin-kat-dev/kat-dev-g64s.cbin E2E1_MAX_LEN_KAT=32768  # the final model configuration (G742, G626 a)
export ROW_TASKS=undo,ringbuffer,weekdays,slugify,movefn,extract,base,defaults,grep,template
R=research/n5/results/n37/combined/tools/row.sh
V=run,short,terse,validator,selfcheck,lessons,free
for n in ro_a ro_b; do
    echo "$(date '+%F %T') start $n load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$ROW_DIR/queue.log"
    "$R" $n e2e2 $V || echo "$(date '+%F %T') $n rc=$?" >> "$ROW_DIR/queue.log"
done
echo "$(date '+%F %T') done load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$ROW_DIR/queue.log"
