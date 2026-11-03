#!/usr/bin/env python3
"""N5-Q: the quality half of the Carthage model (research/n5/QUALITY.md). Predicts, before measuring:
  power    how precisely a paired gate (GSM8K, any per-item 0 / 1 score) can measure a difference: with n items and a
           discordance rate p_d (share of items the two arms score differently), the paired mean difference has
           standard error sqrt((p_d - delta^2) / n); 95% CI half-width 1.96 SE; minimum detectable effect at 80% power
           (two-sided 5%) (1.96 + 0.84) sqrt(p_d / n). Validated against the measured bootstrap CIs of existing runs.
  recipe   the perplexity cost of an artifact's quantization from its weights alone (Qwen3 dense, the cbin_sim
           models): every linear's relative output-error energy on calibration activations,
               e = tr(dW H dW^T) / tr(W H W^T),  H = X^T X of the linear's input (unrotated basis),
           the embedding's token-frequency-weighted relative row error, and dNLL ~ sum over roles of s_role x E_role
           (E_role = the sum of the role's e over layers); s_role fitted from one artifact's Q1 restoration budget
           (reports/quality/q1/runs.jsonl), tested out of sample on the other artifacts (cbin_sim ppl).
  flips    greedy agreement between an artifact and the fp16 reference, predicted from the reference's top-2 logit
           margins m and the spread s of the perturbation of the top-2 gap: P(flip) = Phi(-m / s) per token; the
           prediction is compared with the measured agreement on the same tokens (cbin_sim, teacher forced).
Calculations, labelled as such; the gates still decide.

  python3 tools/quality_model.py power TAG_A TAG_B SET [SET ...]   # GSM8K result files reports/quality/suite/gsm8k_*
  python3 tools/quality_model.py power --pd 0.12 --n 200           # the design question: how many items
  python3 tools/measuring_lock.py run -- python3 tools/quality_model.py calib OUT.pt [--windows 32]   # GPU
  python3 tools/measuring_lock.py run -- python3 tools/quality_model.py errors CBIN CALIB.pt OUT.json  # GPU
  python3 tools/quality_model.py fit ERRORS.json OUT_FIT.json      # the artifact of reports/quality/q1/runs.jsonl
  python3 tools/quality_model.py predict FIT.json ERRORS.json [...] # predicted dNLL (millinats / token) per artifact
  python3 tools/measuring_lock.py run -- python3 tools/quality_model.py flips CBIN ITEMS OUT.json [--items 64]  # GPU
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "reports/quality/suite"
Q1 = ROOT / "reports/quality/q1/runs.jsonl"
CALIB_TEXT = ROOT / "data/carthage-source-eval.raw"  # disjoint from the WikiText-2 items the budget is scored on
Z95, Z80 = 1.959964, 0.841621
ROLES = ("q", "k", "v", "o", "gate", "up", "down", "head", "embed")
SITE = {"q": "attn_in", "k": "attn_in", "v": "attn_in", "o": "o_in", "gate": "mlp_in", "up": "mlp_in", "down": "down_in"}


def paired(a: dict, b: dict) -> np.ndarray:
    """Per-item B - A differences in {-1, 0, 1} on the same items."""
    if a.get("items_sha256") != b.get("items_sha256"):
        raise SystemExit("runs were made on different item files")
    x = {r["i"]: float(r["correct"]) for r in a["results"]}
    y = {r["i"]: float(r["correct"]) for r in b["results"]}
    if sorted(x) != sorted(y):
        raise SystemExit("item sets differ")
    return np.array([y[k] - x[k] for k in sorted(x)])


def design(pd_: float, n: int, delta: float = 0.0) -> dict:
    """Analytic precision of a paired 0 / 1 gate (points = percent of items)."""
    se = math.sqrt(max(pd_ - delta * delta, 0.0) / n)
    return {"n": n, "p_d": pd_, "se_pts": 100 * se, "ci95_half_pts": 100 * Z95 * se,
            "mde80_pts": 100 * (Z95 + Z80) * math.sqrt(pd_ / n)}


def bootstrap_ci(d: np.ndarray, reps: int = 10000, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    boots = np.sort([d[rng.integers(0, len(d), len(d))].mean() for _ in range(reps)])
    return 100 * boots[int(0.025 * reps)], 100 * boots[int(0.975 * reps)]


def power_runs(ta: str, tb: str, sets: list) -> list:
    out, pooled = [], []
    for s in sets:
        d = paired(json.loads((SUITE / f"gsm8k_{ta}_{s}.json").read_text()),
                   json.loads((SUITE / f"gsm8k_{tb}_{s}.json").read_text()))
        pooled.append(d)
        out.append((s, d))
    if len(sets) > 1:
        out.append(("+".join(sets), np.concatenate(pooled)))
    rows = []
    for name, d in out:
        pd_, delta = float(np.mean(d != 0)), float(d.mean())
        m = design(pd_, len(d), delta)
        lo, hi = bootstrap_ci(d)
        rows.append({"set": name, "delta_pts": 100 * delta, **m, "bootstrap_ci95": [lo, hi],
                     "bootstrap_half_pts": (hi - lo) / 2})
    return rows


def rel_error(dw, w, h) -> float:
    """tr(dW H dW^T) / tr(W H W^T): the share of the linear's output energy on the calibration inputs that its weight
    error adds (dW, W [N, K]; H [K, K] = X^T X)."""
    num = den = 0.0
    for i in range(0, dw.shape[0], 8192):  # row chunks: the 151,936-row head would not fit the GPU at once
        num += float(((dw[i:i + 8192] @ h) * dw[i:i + 8192]).sum())
        den += float(((w[i:i + 8192] @ h) * w[i:i + 8192]).sum())
    return num / den


def calib(out, windows=32, length=512, device="cuda"):
    """H per input site of every layer and of the head (unrotated basis, fp32 activations of the fp16 reference), and
    token counts for the embedding, on `windows` windows of the source corpus."""
    import torch
    sys.path.insert(0, str(ROOT / "tools"))
    import cbin_sim as cs
    from runtime.native_tokenizer import NativeTokenizer
    cb = cs.Cbin(next(iter(sorted((ROOT / "models/cbin").glob("qwen3-0.6b-*.cbin")))))  # dims only: every type is fp
    model, head, _ = cs.build(cb, fp=tuple(x for x in cs.TYPES if x != "aq"), device=device)
    for lin in model.modules():  # the reference without rotation or activation quantization: H in the HF basis
        if isinstance(lin, cs.SimLinear):
            lin.rotate, lin.aq = False, False
            lin.w = cs.hadamard_rotate(lin.w.float()).half() if cb.h["config"].get("hadamard") else lin.w
    ids = NativeTokenizer(str(cs.HF)).encode(CALIB_TEXT.read_text(encoding="utf-8"), add_special_tokens=False)
    rows = [ids[i:i + length] for i in range(0, len(ids) - length + 1, length)][:windows]
    H, counts = {}, torch.zeros(head.shape[0], dtype=torch.float64)

    def hook(name):
        def f(_m, inp, _out):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            g = (x.t() @ x).double().cpu()
            H[name] = H[name] + g if name in H else g
        return f
    hs = []
    for i, layer in enumerate(model.model.layers):
        for role, site in SITE.items():
            if role in ("q", "o", "gate", "down"):  # one hook per distinct input
                path = cs.PROJ[role].split(".")
                hs.append(getattr(getattr(layer, path[0]), path[1]).register_forward_hook(hook(f"{i}.{site}")))
    with torch.no_grad():
        hn = torch.zeros(head.shape[1], head.shape[1], dtype=torch.float64)
        for r in rows:
            t = torch.tensor([r], device=device)
            last = model.model(t).last_hidden_state[0].float()
            hn += (last.t() @ last).double().cpu()
            counts += torch.bincount(t[0].cpu(), minlength=head.shape[0]).double()
    for h in hs:
        h.remove()
    H["head_in"] = hn
    torch.save({"H": {k: v.float() for k, v in H.items()}, "counts": counts, "windows": len(rows), "length": length,
                "text": str(CALIB_TEXT.relative_to(ROOT))}, out)
    print(f"{out}: {len(H)} sites, {len(rows)} x {length} tokens")


def errors(cbin, calib_path, out, device="cuda"):
    """e for every linear of `cbin` and the embedding's weighted error, against the HF fp16 weights."""
    import torch
    sys.path.insert(0, str(ROOT / "tools"))
    import cbin_sim as cs
    from transformers import AutoModelForCausalLM
    C = torch.load(calib_path)
    cb = cs.Cbin(cbin)
    rot = bool(cb.h["config"].get("hadamard"))
    ref = AutoModelForCausalLM.from_pretrained(cs.HF, dtype=torch.float32).eval()
    res = {"cbin": Path(cbin).name, "hadamard": rot, "e": {}}
    for i, layer in enumerate(ref.model.layers):
        for role, path in cs.PROJ.items():
            m = layer
            for p in path.split("."):
                m = getattr(m, p)
            w = m.weight.data.half().float().to(device)  # the fp16 source the converter quantized
            q = cb.weight(f"layers.{i}.{role}").float().to(device)
            if rot:  # the block Hadamard is its own inverse: the file's W R back to the HF basis
                q = cs.hadamard_rotate(q)
            h = C["H"][f"{i}.{SITE[role]}"].to(device)
            res["e"][f"{i}.{role}"] = rel_error(q - w, w, h)
            del w, q, h
    emb = ref.model.embed_tokens.weight.data.half().float()  # tied: the reference head is the embedding
    head = cb.weight("lm_head").float()
    h = C["H"]["head_in"].to(device)
    num = den = 0.0
    for i in range(0, emb.shape[0], 8192):
        we, wh = emb[i:i + 8192].to(device), head[i:i + 8192].to(device)
        num += float((((wh - we) @ h) * (wh - we)).sum())
        den += float(((we @ h) * we).sum())
    res["e"]["head"] = num / den
    table = cb.weight("embed" if "embed" in cb.h["linears"] else "lm_head").float()
    c = C["counts"].float()
    num = (((table - emb) ** 2).sum(1) * c).sum()
    res["e"]["embed"] = float(num / ((emb ** 2).sum(1) * c).sum())
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"{out}: {len(res['e'])} terms")


def role_sums(e: dict) -> dict:
    out = dict.fromkeys(ROLES, 0.0)
    for k, v in e.items():
        out[k.split(".")[-1]] += v
    return out


def budget(model_name: str) -> dict:
    """millinats / token each role costs in the Q1 budget of `model_name`: log(ppl artifact / ppl with that role
    restored), from reports/quality/q1/runs.jsonl."""
    rows = [json.loads(x) for x in Q1.read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r["model"] == model_name and r.get("layers") is None]
    base = next(r["sim_ppl"] for r in rows if r["fp"] == [])
    out = {}
    for r in rows:
        if len(r["fp"]) == 1 and r["fp"][0] in ROLES:
            out[r["fp"][0]] = 1000 * math.log(base / r["sim_ppl"])
        elif len(r["fp"]) == 1 and r["fp"][0] == "aq":
            out["aq"] = 1000 * math.log(base / r["sim_ppl"])
    return out


def fit(errors_path, out):
    e = json.loads(Path(errors_path).read_text())
    E, B = role_sums(e["e"]), budget(e["cbin"])
    missing = [r for r in ROLES if r not in B]
    if missing:
        raise SystemExit(f"{e['cbin']}: the Q1 budget lacks single restorations of {missing}")
    s = {r: B[r] / E[r] for r in ROLES}
    Path(out).write_text(json.dumps({"fitted_on": e["cbin"], "s_millinats_per_unit_e": s, "E": E, "budget": B,
                                     "aq_millinats": B.get("aq")}, indent=1) + "\n")
    for r in ROLES:
        print(f"{r:>5}: E {E[r]:.5f}  budget {B[r]:6.2f} mnats  s {s[r]:9.1f}")


def predict(fit_path, paths):
    f = json.loads(Path(fit_path).read_text())
    s = f["s_millinats_per_unit_e"]
    for p in paths:
        e = json.loads(Path(p).read_text())
        E = role_sums(e["e"])
        print(json.dumps({"cbin": e["cbin"], "pred_weight_mnats": sum(s[r] * E[r] for r in ROLES),
                          "by_role": {r: s[r] * E[r] for r in ROLES}}))


def flip_prediction(margin, dgap):
    """Predicted and measured greedy agreement. margin: the reference's top-1 minus top-2 logit per token (>= 0);
    dgap: the candidate's change of that gap (candidate top-1-of-ref minus candidate top-2-of-ref, minus margin).
    Measured agreement is computed by the caller (argmax equality); here the model: s = std(dgap), P(flip) =
    Phi(-margin / s), averaged."""
    import torch
    s = float(dgap.std())
    if s == 0.0:
        return 1.0, s
    p = 0.5 * torch.erfc((margin / s) / math.sqrt(2.0))
    return float(1.0 - p.mean()), s


def flips(cbin, items_path, out, n_items=64, device="cuda"):
    import torch
    sys.path.insert(0, str(ROOT / "tools"))
    import cbin_sim as cs
    cb = cs.Cbin(cbin)
    items = cs.read_items(Path(items_path).read_text())[:n_items]
    keep = {}  # the reference's top-2 (index, value) per token, then the candidate at those two indices + its argmax
    for name, fp in (("ref", tuple(x for x in cs.TYPES if x != "aq")), ("cand", ())):
        model, head, aq = cs.build(cb, fp, device=device)
        parts = []
        with torch.no_grad():
            for j, (ctx, cont) in enumerate(items):
                ids = torch.tensor([ctx + cont[:-1]], device=device)
                h = model.model(ids).last_hidden_state[0, len(ctx) - 1:].float()
                if aq:
                    h = cs.act_q(h)
                lg = h @ head.float().t()
                if name == "ref":
                    t = lg.topk(2, dim=1)
                    parts.append((t.indices.cpu(), t.values.cpu()))
                else:
                    i = keep["ref"][j][0].to(device)
                    parts.append((lg.gather(1, i).cpu(), lg.argmax(1).cpu()))
        keep[name] = parts
        del model, head
        torch.cuda.empty_cache()
    idx = torch.cat([x[0] for x in keep["ref"]])
    val = torch.cat([x[1] for x in keep["ref"]])
    at = torch.cat([x[0] for x in keep["cand"]])
    am = torch.cat([x[1] for x in keep["cand"]])
    i1, margin = idx[:, 0], val[:, 0] - val[:, 1]
    gap_c = at[:, 0] - at[:, 1]
    pred, sd = flip_prediction(margin, gap_c - margin)
    meas = float((am == i1).float().mean())
    res = {"cbin": Path(cbin).name, "tokens": int(idx.shape[0]), "gap_noise_sd": sd, "predicted_agreement": pred,
           "measured_agreement": meas, "median_margin": float(margin.median())}
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pw = sub.add_parser("power")
    pw.add_argument("tags", nargs="*")
    pw.add_argument("--pd", type=float)
    pw.add_argument("--n", type=int)
    c = sub.add_parser("calib")
    c.add_argument("out")
    c.add_argument("--windows", type=int, default=32)
    er = sub.add_parser("errors")
    er.add_argument("cbin")
    er.add_argument("calib")
    er.add_argument("out")
    ft = sub.add_parser("fit")
    ft.add_argument("errors")
    ft.add_argument("out")
    pr = sub.add_parser("predict")
    pr.add_argument("fit")
    pr.add_argument("errors", nargs="+")
    fl = sub.add_parser("flips")
    fl.add_argument("cbin")
    fl.add_argument("items")
    fl.add_argument("out")
    fl.add_argument("--items", dest="n_items", type=int, default=64)
    a = p.parse_args()
    if a.cmd == "flips":
        return flips(a.cbin, a.items, a.out, a.n_items)
    if a.cmd == "calib":
        return calib(a.out, a.windows)
    if a.cmd == "errors":
        return errors(a.cbin, a.calib, a.out)
    if a.cmd == "fit":
        return fit(a.errors, a.out)
    if a.cmd == "predict":
        return predict(a.fit, a.errors)
    if a.cmd == "power":
        if a.pd is not None:
            if not a.n or not 0 < a.pd <= 1:
                raise SystemExit("--pd in (0, 1] and --n > 0")
            print(json.dumps(design(a.pd, a.n)))
            return
        if len(a.tags) < 3:
            raise SystemExit("power TAG_A TAG_B SET [SET ...]")
        for r in power_runs(a.tags[0], a.tags[1], a.tags[2:]):
            print(f"{r['set']:>5}: n {r['n']}, discordant {r['p_d']:.3f}, delta {r['delta_pts']:+.1f} pts; "
                  f"CI half-width analytic {r['ci95_half_pts']:.2f} vs bootstrap {r['bootstrap_half_pts']:.2f} pts; "
                  f"MDE80 {r['mde80_pts']:.1f} pts")


if __name__ == "__main__":
    sys.exit(main())
