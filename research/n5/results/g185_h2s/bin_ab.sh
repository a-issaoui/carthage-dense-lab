#!/bin/bash
# interleaved decodeprof, reference vs candidate binary; prints the median ms/token per arm and the ratio
cd /home/anarchy/Dev/nvidia; M=$PWD/models/cbin; S=$1; shift
for spec in "$@"; do set -- $spec
  r=(); c=()
  for rep in 1 2 3; do
    for arm in ref cand; do
      exe=$S/ref-native; [ $arm = cand ] && exe=build/carthage-native
      v=$(CARTHAGE_ROPE_TABLE=$M/qwen2.5-$1-m0.rope32768.bin CARTHAGE_MAX_LEN=$(($2 + 96)) timeout 900 $exe decodeprof $M/qwen2.5-$1-m0.cbin $2 64 2>/dev/null | grep -o '"ms_per_token": [0-9.]*' | grep -o '[0-9.]*$')
      [ $arm = ref ] && r+=($v) || c+=($v)
    done
  done
  python3 -c "import statistics as s,sys;a=[float(x) for x in sys.argv[1].split()];b=[float(x) for x in sys.argv[2].split()];print('$1 $2 ref %.4f cand %.4f ratio %.4f  ref %s cand %s'%(s.median(a),s.median(b),s.median(b)/s.median(a),a,b))" "${r[*]}" "${c[*]}"
done
