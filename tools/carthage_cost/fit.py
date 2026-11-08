"""Fit on some captures, predict the others. D19's milestone is one-row decode: captures with more rows per pass are
joined (data.py) but held for D20's M > 1 stage, and reported as out of scope here, never silently dropped."""
import json
import statistics as st
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from carthage_cost import data, terms

LEVELS = ("kernel", "regime", "base")  # the small-kernel fit's keys, most specific first
STARTS = 3  # Nelder-Mead restarts: the start and two scaled copies (the loss has flat valleys between t0 and BW)


def gemv_rows(caps):
    return [(l, terms.gemv_features(c, l)) for c in caps for l in c["launches"] if l["algo"] == "gemv"]


def fit_gemv(caps, form):
    f, x0 = terms.GEMV[form]
    rows = gemv_rows(caps)
    if not rows:  # Codex n22 r1 #1: nothing to fit is the caller's error, not the start point returned as a fit
        raise ValueError("fit_gemv: no GEMV launch to fit")
    x = {k: np.array([r[k] for _, r in rows], dtype=float) for k in rows[0][1]}  # every launch priced at once
    us = np.array([l["us"] for l, _ in rows])
    loss = lambda p: float(np.sum(((f(x, p) - us) / us) ** 2)) if min(p) > 0 else 1e9  # noqa: E731
    runs = [minimize(loss, [v * (0.8 + 0.2 * k) for v in x0], method="Nelder-Mead",
                     options={"maxiter": 40000, "xatol": 1e-9, "fatol": 1e-13}) for k in range(STARTS)]
    return [float(v) for v in min(runs, key=lambda r: r.fun).x]


def fit_small(caps):
    """(a, c) of t = a + c x n per instantiation; the fallbacks: the kernel in the same context class (short / long
    rows run other code paths: O19's split parts), then the kernel. A key with one distinct n (one context, one shape)
    cannot separate a fixed cost from a slope: an attention key takes the slope of its first more general level that
    has one and fits only its own fixed cost, a = mean(t - c x n) (D20, queue 46: n is the attended work, the same
    algorithm's per element; the 1.5B at 896 held out by cbin -3.5% -> -0.2%); every other key keeps c = 0 (its n is
    the model width, and another instantiation's slope moved add_rms_norm_quant_ilv 31 classes past 4%)."""
    pts: dict = {}
    up: dict = {}  # key -> its more general keys, most specific first
    for c in caps:
        for l in c["launches"]:
            if l["algo"] != "gemv":
                keys = [(level, l[level]) for level in LEVELS]
                for i, k in enumerate(keys):
                    pts.setdefault(k, []).append((terms.size(l, c), l["us"]))
                    up.setdefault(k, keys[i + 1:] if l["algo"] == "attention" else [])
    slope = {k: float(np.polyfit([x for x, _ in v], [y for _, y in v], 1)[0]) for k, v in pts.items()
             if len({x for x, _ in v}) >= 2}
    out = {}
    for k, v in pts.items():
        c1 = slope.get(k, next((slope[g] for g in up[k] if g in slope), 0.0))
        out[k] = (float(st.mean(y - c1 * x for x, y in v)) if k not in slope else
                  float(np.polyfit([x for x, _ in v], [y for _, y in v], 1)[1]), c1)
    return out


def fit(caps, form):
    return {"form": form, "gemv": fit_gemv(caps, form), "small": fit_small(caps),
            "gap": sum(c["gap"] for c in caps) / sum(len(c["launches"]) for c in caps)}


def predict(cap, f):
    """[(launch, predicted us or None, level)] and the token's predicted span (None where a launch is unpredicted)."""
    g, _ = terms.GEMV[f["form"]]
    out = []
    for l in cap["launches"]:
        if l["algo"] == "gemv":
            out.append((l, g(terms.gemv_features(cap, l), f["gemv"]), "gemv"))
            continue
        for level in LEVELS:
            if (level, l[level]) in f["small"]:
                a, c1 = f["small"][(level, l[level])]
                out.append((l, a + c1 * terms.size(l, cap), level))
                break
        else:
            out.append((l, None, None))
    return out


def validate(caps, hold="shape", form="d19blk"):
    """Each capture predicted from the captures of every OTHER model (hold cbin) or every other shape (hold shape: the
    quantisation variants of a shape leave together). Returns per capture: token error, per-class errors, coverage."""
    m1 = [c for c in caps if c["rows_m"] == 1]
    report = {"form": form, "hold": hold, "out_of_scope": sorted(c["capture"] for c in caps if c["rows_m"] != 1),
              "captures": {}}
    for held in m1:
        train = [c for c in m1 if c[{"cbin": "model", "shape": "shape"}[hold]] != held[{"cbin": "model", "shape": "shape"}[hold]]]
        f = fit(train, form)
        pr = predict(held, f)
        unk = [l for l, t, _ in pr if t is None]
        unk_us = sum(l["us"] for l in unk)
        tot = sum(t for _, t, _ in pr if t is not None) + f["gap"] * len(held["launches"])
        classes: dict = {}
        for l, t, level in pr:
            if t is not None:
                k = (l["kernel"], l["op"] if l["algo"] == "gemv" else "")
                e = classes.setdefault(k, {"us": 0.0, "pred": 0.0, "n": 0, "level": level, "spread": []})
                e["us"] += l["us"]
                e["pred"] += t
                e["n"] += 1
                e["spread"].append(l["spread"])
        report["captures"][held["capture"]] = {  # the error over what was predicted, never diluted by measured
            #                                     time the model did not predict (Codex cc r1 #1); coverage beside it
            "token_us": held["span"], "token_pred_us": tot, "unpredicted_us": unk_us,
            "token_error": tot / (held["span"] - unk_us) - 1, "coverage": 1 - unk_us / held["span"],
            "classes": {f"{k[0]} {k[1]}".strip(): {"n": v["n"], "us": v["us"] / v["n"], "error": v["pred"] / v["us"] - 1,
                                                  "level": v["level"], "spread": st.median(v["spread"])}
                        for k, v in classes.items()},
            "constants": {"gemv": f["gemv"], "gap": f["gap"]}}
    return report


def predict_specs(f, specs):
    """Each spec (a capture still to run: captures.json's fields + tokens, its plan written by plans.py) predicted by
    the fitted model f (the CLI fits it on every one-row capture). decodeprof's median position is taken at no excluded token (data.positions: the table's E61
    rule may drop early ones, a shift of a few positions). A launch the fit cannot predict leaves the token None, never
    guessed: the spec's unpredicted kernels are listed instead."""
    out = {}
    for s in specs:
        plan = json.loads(Path(f"{data.prefix(s)}.plan.json").read_text())
        held = data.planned(s, plan, s["context"] + (s["tokens"] - 1) / 2)
        pr = predict(held, f)
        unk = sorted({l["kernel"] for l, t, _ in pr if t is None})
        tok = None if unk else sum(t for _, t, _ in pr) + f["gap"] * len(held["launches"])
        out[s["capture"]] = {"token_us": tok, "unpredicted": unk, "positions": held["positions"],
                             "levels": dict(sorted({lv: sum(1 for _, t, x in pr if x == lv) for _, _, lv in pr}.items(),
                                                   key=lambda kv: str(kv[0])))}
    return {"form": f["form"], "constants": {"gemv": f["gemv"], "gap": f["gap"]}, "specs": out}


def validate_rows(caps, form="d19blk"):
    """D20's M > 1 stage: each multi-row capture predicted from the multi-row captures of every other shape, on its own
    constants (the one-row model untouched: one fit shared with M = 1 cost the one-row worst 66%, FIXES D20) and the
    per-launch gap of its own class (graph replay up to GRAPH_MAX_ROWS rows, eager host launches above: E76)."""
    mm = [c for c in caps if c["rows_m"] > 1]
    report = {"form": form, "stage": "rows", "captures": {}}
    for held in mm:
        train = [c for c in mm if c["shape"] != held["shape"]]
        f = fit(train, form)
        same = [c for c in train if c["graph"] == held["graph"]] or train
        gap = sum(c["gap"] for c in same) / sum(len(c["launches"]) for c in same)
        pr = predict(held, f)
        unk = sum(l["us"] for l, t, _ in pr if t is None)
        tot = sum(t for _, t, _ in pr if t is not None) + gap * len(held["launches"])
        report["captures"][held["capture"]] = {"rows": held["rows_m"], "token_us": held["span"], "token_pred_us": tot,
                                               "token_error": tot / (held["span"] - unk) - 1,
                                               "coverage": 1 - unk / held["span"]}
    return report
