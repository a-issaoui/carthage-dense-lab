#!/bin/bash
# G190 probe: vprof T(M) per arm "binary:CARTHAGE_GEMV", 3 interleaved reps, median ms (arms: ref:def = today's dispatch)
cd /home/anarchy/Dev/nvidia; M=$PWD/models/cbin; S=research/n5/results/g190_m8; model=$1; rows=$2; shift 2
declare -A r
for rep in 1 2 3; do for arm in "$@"; do b=${arm%%:*}; g=${arm##*:}
  if [ "$g" = def ]; then v=$(env -u CARTHAGE_GEMV $S/$b-native vprof $M/$model.cbin $rows 50 same 128 2>/dev/null | tail -1)
  else v=$(CARTHAGE_GEMV=$g $S/$b-native vprof $M/$model.cbin $rows 50 same 128 2>/dev/null | tail -1); fi
  r[$arm]="${r[$arm]} $(echo "$v" | grep -o '"ms": [0-9.]*' | grep -o '[0-9.]*$')"
done; done
for arm in "$@"; do python3 -c "import statistics as s,sys;a=[float(x) for x in sys.argv[2].split()];print('$model M=$rows',sys.argv[1],'median %.3f'%s.median(a),a)" $arm "${r[$arm]}"; done
