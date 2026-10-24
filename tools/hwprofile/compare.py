"""Compare a calibration store with the laptop's frozen legacy constants (FOUND_ISSUES M2 pipeline check): every numeric
leaf both sides have, as a relative difference. The laptop re-derives its own constants with
`python3 -m hwprofile.calibrate run --as-new-machine DIR`; a pipeline that reproduces them within the measurement
spread is the evidence that a new machine's run produces ITS constants and not garbage.

  python3 -m hwprofile.compare DIR        table per constant file, worst leaves first
"""
import json
import math
import sys
from pathlib import Path


def leaves(d, pre=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from leaves(v, f"{pre}.{k}" if pre else str(k))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from leaves(v, f"{pre}[{i}]")
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        yield pre, float(d)


def compare(frozen, new):
    """[(leaf, frozen, new, rel)] for the numeric leaves present on both sides; leaves only on one side are listed with
    rel = None (a schema difference is a pipeline bug, not a measurement difference)."""
    a, b = dict(leaves(frozen)), dict(leaves(new))
    out = []
    for k in sorted(set(a) | set(b)):
        if k in a and k in b:
            x, y = a[k], b[k]
            rel = 0.0 if x == y else (abs(y - x) / abs(x) if x else math.inf)
            out.append((k, x, y, rel))
        else:
            out.append((k, a.get(k), b.get(k), None))
    return out


def main(store):
    import hwfacts
    rows = []
    for rec_path in sorted(Path(store).glob("*/*.json")):
        rec = json.loads(rec_path.read_text())
        blk = (hwfacts.profile().data.get("legacy") or {}).get(rec["stem"])
        if blk is None:
            print(f"{rec['stem']}: no frozen counterpart")
            continue
        for k, x, y, rel in compare(json.loads(blk["text"]), rec["data"]):
            rows.append((rec["stem"], k, x, y, rel))
    for stem, k, x, y, rel in sorted(rows, key=lambda r: -1 if r[4] is None else -r[4]):
        print(f"{stem:28s} {k[:60]:60s} {x!s:>14.14} {y!s:>14.14} {'MISSING' if rel is None else f'{100 * rel:7.2f}%'}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main(sys.argv[1])
