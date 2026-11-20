#!/bin/bash
# T1 for G640: usage queue.sh SERVER_BINARY   (prediction: research/n5/results/n37/t1_g640/prediction.md)
set -u
cd "$(dirname "$0")/../../../../../.." || exit 2
export E2E1_SERVER=$1 ROW_DIR=research/n5/results/n37/t1_g640
V=run,short,terse,validator,selfcheck,lessons,free
R=research/n5/results/n37/combined/tools/row.sh
ROW_TASKS=weekdays,template,slugify,median,csvreport,ringbuffer,base "$R" g640_a e2e2 "$V" || exit 1
ROW_TASKS=weekdays "$R" g640_b e2e2 "$V"
