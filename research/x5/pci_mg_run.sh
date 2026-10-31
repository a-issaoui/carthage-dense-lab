#!/usr/bin/env bash
# CPU screen (PCI / MG-FAS), started once the GPU benchmarks whose timing is CPU-sensitive are done (bon is a quality run).
cd "$(dirname "$0")/../.." || exit 1
until pgrep -f "bon_gsm8k.py run" > /dev/null; do sleep 60; done
R=research/x5/results
nice -n 19 python3 research/x5/pci_mg_screen.py $R/b1_traces_q15.json $R/b1_traces_q15_B.json $R/pci_mg_q15.json 24 640 4 2>&1 | grep -v -i warn
echo "pci_mg done"
