cd "$(dirname "$0")/../../../.."
for kv in 0 1; do for R in 1 8 16; do for c in 512 2048; do
  o=research/x5/results/s5/q15_kv${kv}_R${R}_c${c}
  CARTHAGE_KV8V=$kv nsys profile -o $o --force-overwrite true -t cuda --cuda-graph-trace=node \
    build/x5_verify_cost models/cbin/qwen2.5-1.5b-m0.cbin $c 40 $R > $o.out 2>&1
  nsys stats -r cuda_gpu_kern_sum -f csv -o $o $o.nsys-rep > /dev/null 2>&1
  rm -f $o.sqlite
done; done; done
