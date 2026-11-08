set -e
for r in 1 2 3; do while read -r name specs layers; do
  /tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/a20/g139_body stages "$specs" "$layers" > /tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/a20/${name}_$r.log
done < /tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/a20/specs.txt; done
