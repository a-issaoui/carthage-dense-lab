"""N35 stage 6 P1: copies, syncs, launches and bytes per state_save / state_load [measured, nsys] on the tiny model,
against [calc]. The measurement is tests/test_q35_snapshots.py traced_block (the test asserts it); this writes it.

    PYTHONPATH=.:tests python3 tools/measuring_lock.py run -- python3 research/n5/results/n35/s6p1/state_block_nsys.py OUT
"""
import json
import sys
import tempfile
from pathlib import Path

import q35_dn
from test_q35_snapshots import traced_block

out = Path(sys.argv[1])
d = Path(tempfile.mkdtemp(dir=out))
m = traced_block(q35_dn.build(d), d)
print(json.dumps({k: m[k] for k in ("per_save", "per_load", "calc_tiny")}, indent=1))
(out / "state_block_nsys.json").write_text(json.dumps(m, indent=1) + "\n")
