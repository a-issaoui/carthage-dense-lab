#!/bin/bash
# T1 of the batch: usage queue.sh SERVER_BINARY   (prediction: research/n5/results/n37/t1_batch/prediction.md)
set -u
cd "$(dirname "$0")/../../../../../.." || exit 2
export E2E1_SERVER=$1 ROW_DIR=research/n5/results/n37/t1_batch
R=research/n5/results/n37/combined/tools/row.sh
G=weekdays,template,slugify,median,csvreport,ringbuffer,base
# cheap first: the six tasks no row has passed, with four guards
ROW_TASKS=paginate,inventory,wordfreq,winner,version,logstats,slugify,median,csvreport,ringbuffer \
  "$R" b_clauses e2e2 run,short,terse,validator,clauses,lessons,free || exit 1
ROW_TASKS=$G "$R" b_srv1 e2e2 run,short,terse,validator,selfcheck,lessons,free || exit 1
ROW_TASKS=$G "$R" b_srv2 e2e2 run,short,terse,validator,selfcheck,lessons,free || exit 1
ROW_TASKS=slugify,median,csvreport,ringbuffer,template,roman,flatten "$R" b_noval e2e2 run,short,terse,selfcheck,lessons,free
