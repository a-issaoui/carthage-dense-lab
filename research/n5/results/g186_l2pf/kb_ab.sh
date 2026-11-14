#!/bin/bash
# G186 probe: interleaved decodeprof, CARTHAGE_L2PF=KB arms (0 = off); median ms/token per arm over 3 reps
cd /home/anarchy/Dev/nvidia; M=$PWD/models/cbin; model=$1; pos=$2; shift 2
declare -A r
for rep in 1 2 3; do for kb in "$@"; do
  v=$(CARTHAGE_L2PF=$kb timeout 900 build/carthage-native decodeprof $M/$model.cbin $pos 128 2>/dev/null | grep -o '"ms_per_token": [0-9.]*' | grep -o '[0-9.]*$')
  r[$kb]="${r[$kb]} $v"
done; done
for kb in "$@"; do python3 -c "import statistics as s,sys;a=[float(x) for x in sys.argv[2].split()];print('$model $pos L2PF',sys.argv[1],'median %.4f'%s.median(a),a)" $kb "${r[$kb]}"; done
