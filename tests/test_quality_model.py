"""N5-Q: tools/quality_model.py's math, on CPU. The gate-power formula against a bootstrap and a closed form; the
relative output-error energy against its definition, chunked or not; the Q1 budget read from
reports/quality/q1/runs.jsonl (the numbers of reports/quality/Q1_ERROR_BUDGET.md); a fit that reproduces its budget;
the flip model's limits."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import quality_model as qm  # noqa: E402

ART = "qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin"


def test_design_closed_form_and_bootstrap():
    m = qm.design(0.2, 100)
    assert math.isclose(m["se_pts"], 100 * math.sqrt(0.2 / 100))
    assert math.isclose(m["mde80_pts"], 100 * (qm.Z95 + qm.Z80) * math.sqrt(0.002))
    rng = np.random.default_rng(1)  # 2,000 items, 20% discordant, no true effect
    d = np.zeros(2000)
    hit = rng.choice(2000, 400, replace=False)
    d[hit] = rng.choice([-1.0, 1.0], 400)
    lo, hi = qm.bootstrap_ci(d, reps=4000)
    analytic = qm.design(float(np.mean(d != 0)), len(d), float(d.mean()))["ci95_half_pts"]
    assert abs((hi - lo) / 2 - analytic) / analytic < 0.08


def test_rel_error_matches_definition_and_chunking():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(300, 64, generator=g, dtype=torch.float64)
    h = x.t() @ x
    w = torch.randn(20000, 64, generator=g, dtype=torch.float64)  # > one 8,192-row chunk
    dw = 0.01 * torch.randn(20000, 64, generator=g, dtype=torch.float64)
    want = float(((x @ dw.t()) ** 2).sum() / ((x @ w.t()) ** 2).sum())  # ||X dW^T||^2 / ||X W^T||^2
    assert math.isclose(qm.rel_error(dw, w, h), want, rel_tol=1e-9)


def test_budget_reads_the_q1_record():
    b = qm.budget(ART)
    assert set(qm.ROLES) <= set(b)
    assert abs(b["head"] - 11.35) < 0.01 and abs(b["down"] - 10.58) < 0.01 and abs(b["embed"] - 0.31) < 0.01


def test_fit_reproduces_its_budget_and_predict_sums(tmp_path, capsys):
    e = {"cbin": ART, "e": {f"{i}.{r}": 0.001 * (i + 1) for i in range(3) for r in qm.ROLES if r not in ("head", "embed")}}
    e["e"].update(head=0.01, embed=0.002)
    ep, fp = tmp_path / "e.json", tmp_path / "f.json"
    ep.write_text(json.dumps(e))
    qm.fit(ep, fp)
    capsys.readouterr()
    qm.predict(fp, [ep])
    pred = json.loads(capsys.readouterr().out)
    b = qm.budget(ART)
    assert math.isclose(pred["pred_weight_mnats"], sum(b[r] for r in qm.ROLES), rel_tol=1e-9)


def test_flip_prediction_limits():
    margin = torch.tensor([0.0, 1.0, 5.0, 100.0])
    agree, s = qm.flip_prediction(margin, torch.zeros(4))
    assert agree == 1.0 and s == 0.0
    agree, _ = qm.flip_prediction(torch.zeros(10000), torch.randn(10000))
    assert abs(agree - 0.5) < 0.01  # zero margin: a coin flip
    agree, _ = qm.flip_prediction(torch.full((100,), 1e3), torch.randn(100))
    assert agree > 0.999


def _validate():
    import importlib.util
    spec = importlib.util.spec_from_file_location("quality_validate", ROOT / "research/n5/quality_validate.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_spearman_averages_tied_ranks():  # Codex N5 P2: double argsort ranked ties apart (1.0, not 0.866)
    assert math.isclose(_validate().spearman([1, 1, 2], [1, 2, 3]), math.sqrt(3) / 2)


def test_validation_with_costs_at_or_below_the_floor(tmp_path, capsys):
    # Codex N5 P1: a measured cost of exactly 0 divided by zero, and no cost >= the floor crashed the summary
    ref = 20.0
    (tmp_path / "fit.json").write_text(json.dumps({"fitted_on": "fit.cbin", "s_millinats_per_unit_e": dict.fromkeys(qm.ROLES, 10.0)}))
    (tmp_path / "ppl__ref.json").write_text(json.dumps({"sim_ppl": ref}))
    for i, cost in enumerate((0.0, 1.0, 2.0)):
        (tmp_path / f"errors_a{i}.json").write_text(json.dumps({"cbin": f"a{i}.cbin", "hadamard": True,
                                                                "e": {"0.q": 0.01 * (i + 1)}}))
        (tmp_path / f"ppl_a{i}.json").write_text(json.dumps({"sim_ppl": ref * math.exp(cost / 1000)}))
    _validate().main(tmp_path)
    out = capsys.readouterr().out
    assert "out of sample: 3 artifacts" in out and ">= 5 mnats" not in out


def test_spread_law_recovers_a_power_law():  # N5 D3
    pred = np.array([5.0, 10.0, 20.0, 40.0, 80.0])
    k, b, loo = _validate().spread_law(pred, 0.08 * pred ** 0.55)
    assert math.isclose(k, 0.08, rel_tol=1e-9) and math.isclose(b, 0.55, rel_tol=1e-9) and np.abs(loo).max() < 1e-9
