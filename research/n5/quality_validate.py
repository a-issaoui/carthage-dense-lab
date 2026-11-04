"""N5-Q validation: the recipe predictor (tools/quality_model.py) against cbin_sim measurements, every artifact of
research/n5/results/quality/ (errors_NAME.json + ppl_NAME.json), and the flip model's predicted vs measured greedy
agreement (flips_NAME.json). Measured cost = 1000 log(ppl artifact / ppl reference), the reference being every weight
type restored to fp16 with int8 activations kept, so it is the weights' share of the gap. The reference matches the
artifact's rotation: ppl__ref.json (Hadamard), ppl__ref_nohad.json (none; queue 07). Relative errors are summarised over
measured costs >= FLOOR mnats only (near 0 they are meaningless); absolute errors over all.
N5 D3: the flip model's spread s (flips_NAME.json gap_noise_sd) predicted from level 1's cost, s = k pred^b, fitted on
the rotated artifacts with a predicted cost >= FLOOR, out of sample by leave-one-out.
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


FLOOR = 5.0


def spearman(a, b):
    """Rank correlation with average ranks for ties."""
    from scipy.stats import rankdata
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def spread_law(pred, s):
    """s = k pred^b by least squares in log-log: (k, b, leave-one-out relative errors of s)."""
    x, y = np.log(np.asarray(pred, float)), np.log(np.asarray(s, float))
    loo = []
    for i in range(len(x)):
        m = np.arange(len(x)) != i
        b, a = np.polyfit(x[m], y[m], 1)
        loo.append(math.exp(a + b * x[i] - y[i]) - 1)
    b, a = np.polyfit(x, y, 1)
    return math.exp(a), b, np.array(loo)


def main(d):
    d = Path(d)
    fit = json.loads((d / "fit.json").read_text())
    s = fit["s_millinats_per_unit_e"]
    refs = {h: json.loads(f.read_text())["sim_ppl"]
            for h, f in ((True, d / "ppl__ref.json"), (False, d / "ppl__ref_nohad.json")) if f.exists()}
    rows = []
    for ep in sorted(d.glob("errors_*.json")):
        name = ep.stem[len("errors_"):]
        pp = d / f"ppl_{name}.json"
        if not pp.exists():
            continue
        e = json.loads(ep.read_text())
        if e["hadamard"] not in refs:
            print(f"{name}: no {'rotated' if e['hadamard'] else 'unrotated'} reference, skipped")
            continue
        ref = refs[e["hadamard"]]
        pred = sum(s[r] * v for r, v in qm.role_sums(e["e"]).items())
        meas = 1000 * math.log(json.loads(pp.read_text())["sim_ppl"] / ref)
        fl = d / f"flips_{name}.json"
        f = json.loads(fl.read_text()) if fl.exists() else {}
        rows.append((name, pred, meas, f.get("predicted_agreement"), f.get("measured_agreement"),
                     e["cbin"] == fit["fitted_on"], f.get("gap_noise_sd"), e["hadamard"]))
    print(f"{'artifact':52} {'pred':>7} {'meas':>7} {'err %':>6} {'abs':>6}  {'agree pred':>10} {'meas':>6}")
    for n, p, m, ap, am, fitted, *_ in rows:
        a = f"{ap:10.4f} {am:6.4f}" if ap is not None else ""
        rel = f"{100 * (p - m) / m:+6.1f}" if m >= FLOOR else f"{'-':>6}"  # near 0 a percentage is meaningless
        print(f"{n:52} {p:7.2f} {m:7.2f} {rel} {p - m:+6.2f}  {a}{'   (fitted on)' if fitted else ''}")
    out = [(p, m) for _, p, m, _, _, fitted, *_ in rows if not fitted]
    if len(out) >= 3:
        p, m = np.array(out).T
        big = m >= FLOOR
        line = (f"out of sample: {len(out)} artifacts, Spearman {spearman(p, m):.3f}, median |error| "
                f"{np.median(np.abs(p - m)):.2f} mnats")
        if big.any():
            r = np.abs(p - m)[big] / m[big]
            line += (f"; {big.sum()} with a measured cost >= {FLOOR:g} mnats: median |error| {np.median(r) * 100:.1f}%, "
                     f"max {np.max(r) * 100:.1f}%")
        print(line)
    sp = [(p, s) for _, p, _, _, _, _, s, had in rows if s is not None and had and p >= FLOOR]
    if len(sp) >= 3:  # D3
        k, b, loo = spread_law([p for p, _ in sp], [s for _, s in sp])
        print(f"flip spread: s = {k:.4f} pred^{b:.3f} over {len(sp)} rotated artifacts with pred >= {FLOOR:g} mnats; "
              f"leave-one-out median |error| {np.median(np.abs(loo)) * 100:.1f}%, max {np.max(np.abs(loo)) * 100:.1f}%")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "research/n5/results/quality")
