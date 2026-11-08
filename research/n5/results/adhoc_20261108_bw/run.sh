set -e
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv,noheader -lms 50 > /tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/bw/clocks.csv &
SMI=$!
for r in 1 2 3; do while read -r name specs; do
  L=8; [ "$name" = k2048w8 ] && L=6
  echo "$name $r $(date +%T.%N | cut -c1-12) load $(cut -d' ' -f1 /proc/loadavg)" >> /tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/bw/stamps.txt
  /tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/bw/../e88/g169_const stages "$specs" $L > /tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/bw/${name}_$r.log
done < /tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/bw/sweep.txt; done
kill $SMI
