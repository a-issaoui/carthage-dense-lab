#!/bin/bash
# G742 offline steps (CPU only; run under tools/measuring_lock.py so no row's CPU experts are disturbed):
# usage queue.sh [dry]   (prediction: prediction.md beside this file)
set -u
cd "$(dirname "$0")/../../../../.." || exit 2
T=research/n5/results/n37/format/tools
D=research/n5/results/n37/gptq
V=/var/tmp/kat_gptq
IMP=/var/tmp/kat_format/imp_full.pt
export CUDA_VISIBLE_DEVICES= Q35_THREADS=8
mkdir -p $V
st() { echo "$(date '+%F %T') $* load $(cut -d' ' -f1-3 /proc/loadavg) avail_gib $(free -g | awk '/Mem:/{print $7}')" >> $V/queue.log; }
if [ "${1:-}" = dry ]; then
    st dry start
    nice -n 19 python3 $T/calib.py $V/calib_dry.pt --gram $V/gram_dry --seqs 2 --len 512 --layers 4 --threads 8 > $V/calib_dry.log 2>&1 || { st calib dry failed; exit 1; }
    nice -n 19 python3 $T/evalfit.py $V/evaldry3 $IMP $D/rows_gptq3.json --gram $V/gram_dry --dry > $V/evaldry3.log 2>&1 || { st evalfit dry failed; exit 1; }
    st dry done
    exit 0
fi
st start
[ -f $V/calib.pt ] && [ -f $V/gram/head.pt ] || nice -n 19 python3 $T/calib.py $V/calib.pt --gram $V/gram --seqs 16 --len 4096 --threads 8 > $V/calib.log 2>&1 || { st calib failed; exit 1; }
st calib done
nice -n 19 python3 $T/evalfit.py $V/evalfit3 $IMP $D/rows_gptq3.json --gram $V/gram > $V/evalfit3.log 2>&1 || { st evalfit failed; exit 1; }
st evalfit done
