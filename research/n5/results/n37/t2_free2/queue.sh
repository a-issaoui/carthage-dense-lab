#!/bin/bash
# T2 of the batch: usage queue.sh SERVER_BINARY   (prediction: research/n5/results/n37/t2_free2/prediction.md)
set -u
cd "$(dirname "$0")/../../../../.." || exit 2
export E2E1_SERVER=$1 ROW_DIR=research/n5/results/n37/t2_free2
R=research/n5/results/n37/combined/tools/row.sh
V=run,short,terse,selfcheck,lessons,free
"$R" t2_free2 e2e2 $V || exit 1
ROW_TASKS=template "$R" template_r1 e2e2 $V || exit 1
ROW_TASKS=template "$R" template_r2 e2e2 $V
