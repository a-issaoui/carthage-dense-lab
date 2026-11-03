#!/usr/bin/env bash
# X5 S5a: Nsight Compute on the verify-pass GEMV kernels (Qwen2.5-1.5B M0, context 512): R = 1 / 4 / 8 / 16 rows,
# speed of light, scheduler, warp-state and occupancy sections, 30 launches each, so the kernel decision rests on
# measured issue utilisation and stall reasons.
cd "$(dirname "$0")/../.." || exit 1
R=research/x5/results/s5
mkdir -p $R
lock() { for _ in $(seq 240); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?
  case "$o" in *"GPU BUSY"*) sleep 30;; *) echo "$o" | grep -v -E "^POWER|hwtune" | tail -5; return $rc;; esac; done; }
: # (inner script pre-written)
false && cat > $R/ncu.sh <<'IN'
cd "$(dirname "$0")/../../../.."
for R in 1 4 8 16; do
  ncu --kernel-name regex:qgemv2 --launch-skip 200 --launch-count 30 --section SpeedOfLight --section SchedulerStats \
      --section WarpStateStats --section Occupancy --section LaunchStats --csv --page details \
      build/x5_verify_cost models/cbin/qwen2.5-1.5b-m0.cbin 512 3 $R > research/x5/results/s5/ncu_R$R.csv 2> research/x5/results/s5/ncu_R$R.err
done
IN
lock bash $R/ncu.sh
echo "ncu done"
