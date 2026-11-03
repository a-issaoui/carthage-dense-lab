"""N5-Q validation: the recipe predictor (tools/quality_model.py) against cbin_sim measurements, every artifact of
research/n5/results/quality/ (errors_NAME.json + ppl_NAME.json), and the flip model's predicted vs measured greedy
agreement (flips_NAME.json). Measured cost = 1000 log(ppl artifact / ppl reference), the reference being every weight
type restored to fp16 with int8 activations kept (ppl__ref.json), so it is the weights' share of the gap.
  python3 research/n5/quality_validate.py [DIR]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import quality_model as qm  # noqa: E402


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main(d):
    d = Path(d)
    fit = json.loads((d / "fit.json").read_text())
    s = fit["s_millinats_per_unit_e"]
    ref = json.loads((d / "ppl__ref.json").read_text())["sim_ppl"]
    rows = []
    for ep in sorted(d.glob("errors_*.json")):
        name = ep.stem[len("errors_"):]
        pp = d / f"ppl_{name}.json"
        if not pp.exists():
            continue
        e = json.loads(ep.read_text())
        pred = sum(s[r] * v for r, v in qm.role_sums(e["e"]).items())
        meas = 1000 * math.log(json.loads(pp.read_text())["sim_ppl"] / ref)
        fl = d / f"flips_{name}.json"
        f = json.loads(fl.read_text()) if fl.exists() else {}
        rows.append((name, pred, meas, f.get("predicted_agreement"), f.get("measured_agreement"),
                     e["cbin"] == fit["fitted_on"]))
    print(f"{'artifact':52} {'pred':>7} {'meas':>7} {'err %':>6}  {'agree pred':>10} {'meas':>6}")
    for n, p, m, ap, am, fitted in rows:
        a = f"{ap:10.4f} {am:6.4f}" if ap is not None else ""
        print(f"{n:52} {p:7.2f} {m:7.2f} {100 * (p - m) / m:+6.1f}  {a}{'   (fitted on)' if fitted else ''}")
    out = [(p, m) for _, p, m, *_, fitted in rows if not fitted]
    if len(out) >= 3:
        p, m = np.array(out).T
        print(f"out of sample: {len(out)} artifacts, median |error| {np.median(np.abs(p - m) / m) * 100:.1f}%, "
              f"Spearman {spearman(p, m):.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "research/n5/results/quality")
