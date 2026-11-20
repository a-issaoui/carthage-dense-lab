#!/bin/bash
# T1 for G695 (b): usage queue.sh SERVER_BINARY   (prediction: research/n5/results/n37/t1_g695/prediction.md)
set -u
cd "$(dirname "$0")/../../../../../.." || exit 2
export E2E1_SERVER=$1 ROW_DIR=research/n5/results/n37/t1_g695
V=run,short,terse,validator,selfcheck,lessons
R=research/n5/results/n37/combined/tools/row.sh
# cheap first: the two arms on the three tasks the end rule cut short (same binary, same order, one flag apart)
E2E1_SERVER_ARGS="--repeat-turn-unedited end" ROW_TASKS=roman,flatten,winner "$R" g695_end e2e2 "$V" || exit 1
ROW_TASKS=roman,flatten,winner "$R" g695_remind e2e2 "$V" || exit 1
# the free condition in g640_a's task order: g640_a (server e3a78754) is the same-order reference (G694)
ROW_TASKS=weekdays,template,slugify,median,csvreport,ringbuffer,base "$R" g695_a e2e2 "$V,free"
