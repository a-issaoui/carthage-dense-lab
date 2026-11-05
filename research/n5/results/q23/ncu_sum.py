"""Queue 23's ncu summary, rerun offline on the saved reports (N5 E39): the queue's inline copy had its own unit map,
which lacked ncu's 'us' and crashed; this one uses tools/launch_histogram.SCALE (one implementation) and refuses an
unknown unit. Writes research/n5/results/q23/ncu_<tag>.json with the keys predictions/q23.json reads."""
import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools"))
from launch_histogram import SCALE, _num  # noqa: E402

WANT = {"gpu__time_duration.sum": ("us", 1e6), "dram__bytes_read.sum": ("dram_read_kb", 1e-3),
        "sm__warps_active.avg.pct_of_peak_sustained_active": ("occupancy_pct", 1.0)}
for tag in sys.argv[1:]:
    out = collections.defaultdict(dict)
    for r in csv.DictReader(open(ROOT / f"profiles/q23/ncu_{tag}.details.csv")):
        name = r["Kernel Name"]
        k = "dt1" if "decode_tiled_quant_kernel" in name else "kv1" if "kv1_quant" in name else None
        if not k or r["Metric Name"] not in WANT:
            continue
        u = r["Metric Unit"].strip()
        u = next((x for x in SCALE if x.lower() == u.lower()), None) if u not in SCALE else u
        if u is None:
            sys.exit(f"{tag}: ncu unit not understood: {r['Metric Unit']!r}")
        key, to = WANT[r["Metric Name"]]
        out[k][key] = round(_num(r["Average"]) * SCALE[u] * to, 3)
        out[k]["calls"] = int(r["Invocations"])
        out[k]["grid"] = r["Grid Size"]
    if not out:
        sys.exit(f"{tag}: no attention kernel in the report")
    json.dump(out, open(ROOT / f"research/n5/results/q23/ncu_{tag}.json", "w"), indent=1)
    for k, v in out.items():
        print(f"ncu {tag} {k}: " + ", ".join(f"{a} {b}" for a, b in sorted(v.items())))
