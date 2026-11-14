#!/bin/bash
# G191: interleaved decodeprof, the kernel table on (default) vs CARTHAGE_KTUNE=off, median ms/token of 5
cd /home/anarchy/Dev/nvidia; M=$PWD/models/cbin
for model in "$@"; do a=(); b=()
  for rep in 1 2 3 4 5; do
    a+=($(env -u CARTHAGE_KTUNE build/carthage-native decodeprof $M/$model.cbin 128 64 2>/dev/null | grep -o '"ms_per_token": [0-9.]*' | grep -o '[0-9.]*$'))
    b+=($(CARTHAGE_KTUNE=off build/carthage-native decodeprof $M/$model.cbin 128 64 2>/dev/null | grep -o '"ms_per_token": [0-9.]*' | grep -o '[0-9.]*$'))
  done
  python3 -c "import statistics as s,sys;a=[float(x) for x in sys.argv[1].split()];b=[float(x) for x in sys.argv[2].split()];print('$model table %.4f off %.4f ratio %.4f  table %s off %s'%(s.median(a),s.median(b),s.median(a)/s.median(b),a,b))" "${a[*]}" "${b[*]}"
done
