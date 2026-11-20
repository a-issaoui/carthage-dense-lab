#!/bin/bash
# T2, one change against t2_free (the server binary): usage queue.sh SERVER_BINARY
# (prediction: research/n5/results/n37/t2_free3/prediction.md)
set -u
cd "$(dirname "$0")/../../../../.." || exit 2
export E2E1_SERVER=$1 ROW_DIR=research/n5/results/n37/t2_free3
R=research/n5/results/n37/combined/tools/row.sh
V=run,short,terse,validator,selfcheck,lessons,free
"$R" t2_free3 e2e2 $V
