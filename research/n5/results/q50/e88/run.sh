set -e
cd /home/anarchy/Dev/nvidia
python3 tools/g139_summary.py specs > /tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/e88/specs.txt
for r in 1 2 3; do for arm in const rand; do while read -r name specs layers; do
  echo "$arm $name $r $(cat /proc/loadavg | cut -d' ' -f1)"; /tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/e88/g169_$arm stages "$specs" "$layers" > /tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/e88/${arm}_${name}_$r.log
done < /tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/e88/specs.txt; done; done
