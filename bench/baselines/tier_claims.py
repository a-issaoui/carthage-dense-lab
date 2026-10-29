"""Tier claims against llama.cpp (docs/GATES.md section 3 and its 2026-10-27 / 2026-10-28 amendments) -> reports/baselines/tier_claims.json

  python3 bench/baselines/tier_claims.py

Perplexity: paired bootstrap over the 40 chunks of Δ mean NLL (Carthage − llama.cpp), from reports/baselines/ppl/;
"at or below" when the upper 95% CI is ≤ +0.005 nats. llama.cpp's per-chunk NLL is its own unclipped running estimate
("chunk_nll", GATES amendment 2026-10-27b); the clipped per-token values ("nll") give ppl_dnll_clipped, reported only. GSM8K: paired item bootstrap (gsm8k.score); the rule (lower
95% CI of Δ ≥ −3.0 points) is decided on set D (runs tagged d1) alone. Set C (runs tagged r1) is reported as
descriptive and never pooled. Both bootstraps use 10,000 resamples, seed 0.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import gsm8k  # noqa: E402

OUT = ROOT / "reports/baselines"
RUNS = OUT / "runs"
PAIRS = [("carthage", "llamacpp-q4km"), ("carthage-down6", "llamacpp-q4km"), ("carthage-all5h6", "llamacpp-q5km"),
         ("carthage-v6d6k6h6", "llamacpp-q5km"), ("carthage-all6h6", "llamacpp-q5km"), ("carthage-all6h6", "llamacpp-q8_0"),
         ("carthage-c4a5", "llamacpp-q4km")]
# pairs preregistered after set D was first used (amendment 2026-10-28): the held-out text is a condition, not a tie-break
HELD_REQUIRED = {("carthage-c4a5", "llamacpp-q4km")}
# ROADMAP M0 (amendment 2026-10-28b): one pair per Qwen2.5 model, held-out text required; each pair's harness model cell
MODEL_OF = {(f"carthage-{r}-q25-{m}", f"llamacpp-q4km-q25-{m}"): f"qwen2.5-{m}" for r in ("m0", "m0h8")
            for m in ("1.5b", "3b")}  # M0b (amendment 2026-10-28c): the tied W8 head
PAIRS += list(MODEL_OF)
HELD_REQUIRED |= set(MODEL_OF)
# the second candidate on the same cells is decided at 97.5% (Bonferroni over two; amendment 2026-10-28d)
TAIL = {(f"carthage-m0h8-q25-{m}", f"llamacpp-q4km-q25-{m}"): 0.0125 for m in ("1.5b", "3b")}
PPL_MAX, GSM_MIN, N_BOOT = 0.005, -3.0, 10000
HELD = "ppl_wt2val"  # the held-out text of amendment 2026-10-27b


def cells(model):  # each directory's harness cell (its text and reference)
    return {"ppl": model, HELD: model + "-wt2val"}


def chunk_nll(engine, clipped=False, ppl="ppl", model="qwen3-0.6b"):
    """Mean NLL per chunk (same 40 chunks): llama.cpp's unclipped running estimates, or with clipped=True its per-token
    KL-base values (they run low by every target below the 16-nat window); Carthage stores exact chunk log-probs."""
    d = json.loads((OUT / ppl / f"{engine}.json").read_text())
    want = cells(model)[ppl]
    if d.get("cell") != want or not d.get("validated"):  # tokens checked against that cell's reference chunks
        raise SystemExit(f"{ppl}/{engine}.json: cell {d.get('cell')!r} (want {want!r}), validated "
                         f"{d.get('validated')}")
    if "nll" in d:
        if clipped:
            return np.array(d["nll"]).reshape(40, -1).mean(1)
        if len(d.get("chunk_nll", ())) != 40:
            raise SystemExit(f"{engine}: no unclipped chunk_nll (rescore with score_llamacpp.py)")
        return np.array(d["chunk_nll"])
    if len(d["chunk_logprob"]) != 40 or d["scored"] % 40:
        raise SystemExit(f"{engine}: expected 40 equal chunks")
    return -np.array(d["chunk_logprob"]) / (d["scored"] // 40)


def ppl_delta(carthage, llama, clipped=False, ppl="ppl", model="qwen3-0.6b", tail=0.025):
    x = chunk_nll(carthage, ppl=ppl, model=model) - chunk_nll(llama, clipped, ppl, model)
    rng = np.random.default_rng(0)
    boots = np.sort([x[rng.integers(0, len(x), len(x))].mean() for _ in range(N_BOOT)])
    return float(x.mean()), [float(boots[int(tail * N_BOOT)]), float(boots[int((1 - tail) * N_BOOT)])]


def gsm_delta(carthage, llama, s, tag, model="qwen3-0.6b", tail=0.025):
    """Unrounded Δ and CI (the gate is applied to these; only the printed table rounds). The prompt id files are shared:
    Qwen2.5's tokenizer encodes every set C / D prompt to the same ids as Qwen3's (checked by tests)."""
    rows = gsm8k.score([RUNS / e / model / "gsm8k" / tag for e in (llama, carthage)], s=s, tail=tail)
    pinned = gsm8k.items(s)[1]
    if any(r["items_sha256"] != pinned for r in rows):  # gsm8k.results checks this too; the claim must not rely on it
        raise SystemExit(f"{carthage} vs {llama}: a run was not scored on the pinned set {s}")
    return rows[1]["delta_pts"], rows[1]["ci"], rows[1]["n"]


def claim(c, l, ppl, gsm_d, gsm_c, ppl_clipped, held=None, held_required=False):
    """status: claimed / not claimed. A pair that passes only with the unclipped NLL (amendment 2026-10-27b) is decided
    by the preregistered held-out text (WikiText-2 validation, `held` = its unclipped Δ and CI): provisional until that
    has run, then claimed only if it passes there too. With held_required (amendment 2026-10-28) every pass needs it."""
    (dnll, ci), (dd, dci, n), (dc, cci, _), (dk, kci) = ppl, gsm_d, gsm_c, ppl_clipped
    met, clipped_met = ci[1] <= PPL_MAX and dci[0] >= GSM_MIN, kci[1] <= PPL_MAX
    if not met:
        status = "not claimed"
    elif clipped_met and not held_required:
        status = "claimed"
    elif held is None:
        status = "provisional"
    else:
        status = "claimed" if held[1][1] <= PPL_MAX else "not claimed (held-out miss)"
    r = {"carthage": c, "llama": l, "ppl_dnll": dnll, "ppl_ci": ci, "ppl_pass": ci[1] <= PPL_MAX,
         "ppl_dnll_clipped": dk, "ppl_ci_clipped": kci, "ppl_pass_clipped": clipped_met,
         "gsm_set": "D", "gsm_n": n, "gsm_dpts": dd, "gsm_ci": dci, "gsm_pass": dci[0] >= GSM_MIN,
         "gsm_c_dpts": dc, "gsm_c_ci": cci, "status": status}
    if held is not None:  # descriptive for every pair; decisive only for the provisional case above
        r.update(heldout_dnll=held[0], heldout_ci=held[1], heldout_pass=held[1][1] <= PPL_MAX)
    return r


def main():
    claims = []
    for c, l in PAIRS:
        m = MODEL_OF.get((c, l), "qwen3-0.6b")
        need = [OUT / d / f"{e}.json" for d in ("ppl", HELD) for e in (c, l)]
        need += [RUNS / e / m / "gsm8k" / t / "run.json" for e in (c, l) for t in ("d1", "r1")]
        if (c, l) in MODEL_OF and not all(f.exists() for f in need):
            claims.append({"carthage": c, "llama": l, "model": m, "status": "pending (not run)"})
            continue
        have = [(OUT / HELD / f"{e}.json").exists() for e in (c, l)]
        if any(have) and not all(have):
            raise SystemExit(f"{HELD}: {c} and {l} must both be scored (an interrupted run?)")
        t = TAIL.get((c, l), 0.025)
        held = ppl_delta(c, l, ppl=HELD, model=m, tail=t) if all(have) else None
        r = claim(c, l, ppl_delta(c, l, model=m, tail=t), gsm_delta(c, l, "D", "d1", m, t), gsm_delta(c, l, "C", "r1", m, t),
                  ppl_delta(c, l, clipped=True, model=m, tail=t), held, (c, l) in HELD_REQUIRED)
        r["model"], r["ci_level"] = m, 1 - 2 * t
        claims.append(r)
    (OUT / "tier_claims.json").write_text(json.dumps(claims, indent=1) + "\n")
    for r in claims:
        if "ppl_dnll" not in r:
            print(f"{r['carthage']:18} vs {r['llama']:14} {r['status']}")
            continue
        print(f"{r['carthage']:18} vs {r['llama']:14} ppl {r['ppl_dnll']:+.4f} {r['ppl_pass']!s:5}  "
              f"D {r['gsm_dpts']:+.1f} [{r['gsm_ci'][0]:+.1f}, {r['gsm_ci'][1]:+.1f}] {r['gsm_pass']!s:5}  "
              f"{r['status']}")


if __name__ == "__main__":
    main()
