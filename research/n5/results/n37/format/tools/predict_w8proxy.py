"""Predicted KL / delta-NLL against bf16 for a width set, from S2's single-class rows (fit tasks) and the proxy's
error-energy ratios. Model [calc]: KL(set) = F + c (sum_c E_c rho_c)^alpha, E_c = (KL_c - F)^(1/alpha) the class's
energy at min-max W4 g128 (its S2 row; the head, which moves no routing, without F), rho_c the energy ratio of the
candidate's quantiser for that class (proxy.json; W8: the measured W8 row where S2 has one). alpha, F fitted to S2/S3's
sets A-D on the fit split (README of this study); c makes set B exact on fit; held-out = fit x the B ratio.

    python3 predict.py PROXY.json ROWS.json
"""
import json
import sys

ALPHA, F = 0.65, 0.0015
PROXY_W8 = True  # variant (ii): W8 energies from the proxy ratio, not the noisy W8 rows
S2_W4 = {"experts": .00789, "dn_out": .00875, "dn_qkv": .00851, "dn_z": .00691, "o": .00536, "shared": .00533,
         "q_gate": .00401, "q": .00345, "k": .00318, "v": .00883, "head": .00118}
S2_W8 = {"dn_out": .00285, "dn_qkv": .00160, "dn_z": .00221, "q_gate": .00192, "k": .00186, "shared": .00183,
         "v": .00202, "embed": .00174}
FIT_MEASURED = {"A": .02623, "B": .02173, "C": .02267, "D": .01985}
HELD = {"A": .03007, "B": .02750, "C": .02603, "D": .02204}
DNLL_PER_KL = (0.44, 0.72)  # S3 held-out sets A-D, mean of tasks delta-NLL / KL: the range [measured]


def energy(cls: str, spec: list, proxy: dict) -> float:
    bits, group = spec[0], spec[1]
    search = len(spec) > 2 and spec[2] == "s"
    if cls == "embed":
        return max(S2_W8["embed"] - F, 0) ** (1 / ALPHA) if bits == 8 else float("nan")
    base = S2_W4[cls] if cls == "head" else max(S2_W4[cls] - F, 0)
    e0 = base ** (1 / ALPHA)
    if bits == 8:
        if cls in S2_W8 and not PROXY_W8:
            return max(S2_W8[cls] - F, 0) ** (1 / ALPHA)
        key = "w8"
    else:
        key = ("s" if search else "mm") + str(group)
    pc = {"q": "q_proj", "q_gate": "q_proj"}.get(cls, cls)
    if pc == "experts":
        parts = [proxy[f"experts_{m}"] for m in ("gate", "up", "down")]
        w = [p["eps"]["mm128"] for p in parts]
        rho = sum(wi * p["ratio_to_mm128"][key] for wi, p in zip(w, parts, strict=True)) / sum(w)
    else:
        rho = proxy[pc]["ratio_to_mm128"][key]
    return e0 * rho


def kl(widths: dict, proxy: dict) -> float:
    return sum(energy(c, w, proxy) for c, w in widths.items())


def main() -> int:
    proxy = json.load(open(sys.argv[1]))["classes"]
    rows = json.load(open(sys.argv[2]))
    W4, W8 = [4, 128], [8, 128]
    base = {c: W4 for c in S2_W4} | {"embed": W8, "v": W8}
    sets = {"A": {**base, "v": W4}, "B": base, "C": {**base, "experts": [4, 64]},
            "D": {**base, "experts": [4, 64], "dn_qkv": W8, "q_gate": W8}}
    raw = {n: F + kl(w, proxy) ** ALPHA for n, w in sets.items()}
    c = (FIT_MEASURED["B"] - F) / (raw["B"] - F)
    held = HELD["B"] / FIT_MEASURED["B"]

    def pred(w: dict) -> float:
        return F + c * kl(w, proxy) ** ALPHA
    print("calibration on fit (c = %.3f):" % c)
    for n, w in sets.items():
        p = pred(w)
        print(f"  {n}: predicted {p:.5f} measured {FIT_MEASURED[n]:.5f} miss {100 * (p / FIT_MEASURED[n] - 1):+.1f}%  "
              f"held-out pred {p * held:.5f} measured {HELD[n]:.5f}")
    out = {}
    for n, r in rows.items():
        w = {**base, **r}
        p = pred(w)
        out[n] = {"kl_fit": p, "kl_held": p * held, "dnll_held": [p * held * DNLL_PER_KL[0], p * held * DNLL_PER_KL[1]]}
        print(f"{n:10s} KL fit {p:.5f}  held-out {p * held:.5f}  delta-NLL held-out {p * held * DNLL_PER_KL[0]:.4f}..{p * held * DNLL_PER_KL[1]:.4f}")
    json.dump({"label": "calc", "alpha": ALPHA, "F": F, "c": c, "held_over_fit": held, "rows": out},
              open(sys.argv[2].replace(".json", "_predicted_w8proxy.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
