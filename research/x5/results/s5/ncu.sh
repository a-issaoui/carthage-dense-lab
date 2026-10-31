cd "$(dirname "$0")/../../../.."
for R in 1 4 8 16; do
  ncu --kernel-name-base demangled --kernel-name "regex:qgemv2.*\(int\)4, \(int\)$R," --launch-skip 40 --launch-count 30 --section SpeedOfLight \
      --section SchedulerStats --section WarpStateStats --section Occupancy --section LaunchStats --csv --page details \
      build/x5_verify_cost models/cbin/qwen2.5-1.5b-m0.cbin 512 3 $R > research/x5/results/s5/ncu_R$R.csv 2> research/x5/results/s5/ncu_R$R.err
done
