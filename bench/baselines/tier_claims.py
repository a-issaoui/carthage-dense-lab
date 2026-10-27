"""Tier claims against llama.cpp (docs/GATES.md section 3 and its 2026-10-27 amendment) -> reports/baselines/tier_claims.json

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
         ("carthage-v6d6k6h6", "llamacpp-q5km"), ("carthage-all6h6", "llamacpp-q5km"), ("carthage-all6h6", "llamacpp-q8_0")]
PPL_MAX, GSM_MIN, N_BOOT = 0.005, -3.0, 10000


def chunk_nll(engine, clipped=False):
    """Mean NLL per chunk (same 40 chunks): llama.cpp's unclipped running estimates, or with clipped=True its per-token
    KL-base values (they run low by every target below the 16-nat window); Carthage stores exact chunk log-probs."""
    d = json.loads((OUT / "ppl" / f"{engine}.json").read_text())
    if "nll" in d:
        if clipped:
            return np.array(d["nll"]).reshape(40, -1).mean(1)
        if len(d.get("chunk_nll", ())) != 40:
            raise SystemExit(f"{engine}: no unclipped chunk_nll (rescore with score_llamacpp.py)")
        return np.array(d["chunk_nll"])
    if len(d["chunk_logprob"]) != 40 or d["scored"] % 40:
        raise SystemExit(f"{engine}: expected 40 equal chunks")
    return -np.array(d["chunk_logprob"]) / (d["scored"] // 40)


def ppl_delta(carthage, llama, clipped=False):
    x = chunk_nll(carthage) - chunk_nll(llama, clipped)
    rng = np.random.default_rng(0)
    boots = np.sort([x[rng.integers(0, len(x), len(x))].mean() for _ in range(N_BOOT)])
    return float(x.mean()), [float(boots[int(0.025 * N_BOOT)]), float(boots[int(0.975 * N_BOOT)])]


def gsm_delta(carthage, llama, s, tag):
    """Unrounded Δ and CI (the gate is applied to these; only the printed table rounds)."""
    rows = gsm8k.score([RUNS / e / "qwen3-0.6b/gsm8k" / tag for e in (llama, carthage)], s=s)
    pinned = gsm8k.items(s)[1]
    if any(r["items_sha256"] != pinned for r in rows):  # gsm8k.results checks this too; the claim must not rely on it
        raise SystemExit(f"{carthage} vs {llama}: a run was not scored on the pinned set {s}")
    return rows[1]["delta_pts"], rows[1]["ci95"], rows[1]["n"]


def claim(c, l, ppl, gsm_d, gsm_c, ppl_clipped):
    """status: claimed / provisional (passes only with the unclipped NLL: amendment 2026-10-27b, pending the held-out
    WikiText-2 validation check) / not claimed."""
    (dnll, ci), (dd, dci, n), (dc, cci, _), (dk, kci) = ppl, gsm_d, gsm_c, ppl_clipped
    met = ci[1] <= PPL_MAX and dci[0] >= GSM_MIN
    return {"carthage": c, "llama": l, "ppl_dnll": dnll, "ppl_ci": ci, "ppl_pass": ci[1] <= PPL_MAX,
            "ppl_dnll_clipped": dk, "ppl_ci_clipped": kci, "ppl_pass_clipped": kci[1] <= PPL_MAX,
            "gsm_set": "D", "gsm_n": n, "gsm_dpts": dd, "gsm_ci": dci, "gsm_pass": dci[0] >= GSM_MIN,
            "gsm_c_dpts": dc, "gsm_c_ci": cci,
            "status": "not claimed" if not met else "claimed" if kci[1] <= PPL_MAX else "provisional"}


def main():
    claims = []
    for c, l in PAIRS:
        claims.append(claim(c, l, ppl_delta(c, l), gsm_delta(c, l, "D", "d1"), gsm_delta(c, l, "C", "r1"),
                            ppl_delta(c, l, clipped=True)))
    (OUT / "tier_claims.json").write_text(json.dumps(claims, indent=1) + "\n")
    for r in claims:
        print(f"{r['carthage']:18} vs {r['llama']:14} ppl {r['ppl_dnll']:+.4f} {r['ppl_pass']!s:5}  "
              f"D {r['gsm_dpts']:+.1f} [{r['gsm_ci'][0]:+.1f}, {r['gsm_ci'][1]:+.1f}] {r['gsm_pass']!s:5}  "
              f"{r['status']}")


if __name__ == "__main__":
    main()
