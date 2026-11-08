set -e
for r in 1 2 3; do
  /tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/bw/../e88/g169_const stages 896x11008,1024x11008,1344x11008,1792x11008,2048x11008,2688x11008,3072x11008,3584x11008,4096x11008,5376x11008,7168x11008 6 > /tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/bw/tail_$r.log
done
