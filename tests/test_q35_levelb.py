"""N35 P11, N5 G544: level B's five-task row with the native engine's logits
(research/n5/results/n35/p11/q35_levelb_native.py). What is cheap to hold without the real file:

  the schedule   the `tfdump` commands of a sequence: every output token of the five tasks is predicted by exactly one
                 written row, the row after the token before it, and the commands feed every token once, in order
  the driver     `build/carthage-native tfdump` on the tiny model of tests/q35_dn.py: the rows it writes for both
                 schedules are the kernel reference's bytes (tests/q35_model_ref.py fed the same passes) - GPU
  the oracle     the layer-by-layer loop over several sequences gives FloatOracle.forward's logits, resumed or not
  the scorer     equal logits score zero, a known shift scores its closed form, the gate is the t-interval's bound
  the record     the committed q35_levelb_native.json agrees with itself and with the tasks (skipped until the run on
                 the real file has written it)

Fails, not skips, without the native build or the extensions. GPU: run under the measuring lock."""
import importlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, List

import numpy as np
import pytest
import torch

import q35_dn
from q35_model_ref import ModelRef
from q35_tiny import Cbin, file_oracle
from test_native_q35_tiny import EXE, MAX_LEN, environment

ROOT = Path(__file__).resolve().parents[1]
P11 = ROOT / "research/n5/results/n35/p11"
sys.path.insert(0, str(P11))
L: Any = importlib.import_module("q35_levelb_native")

RECORD = P11 / "q35_levelb_native.json"
# G529's row (research/n5/results/n35/precision/q35_precision_real_full.json): the output tokens of each task
OUTPUT_TOKENS = {"movefn": 1185, "roman": 968, "undo": 3539, "unique": 286, "weekdays": 1788}
# a conversation in small: a prefix, three turns (5, 1 and 4 output tokens), a closing prompt piece
PART = [0] * 6 + [1] * 4 + [2] * 5 + [1] * 3 + [2] + [1] * 2 + [2] * 4 + [1] * 2
IDS = [(5 + 37 * i) % q35_dn.TINY.vocab for i in range(len(PART))]


@pytest.fixture(scope="module")
def model(tmp_path_factory) -> Path:
    return q35_dn.build(tmp_path_factory.mktemp("q35levelb"))


# ---- the schedule ----------------------------------------------------------------------------------------------------
def fed(cmds) -> List[int]:
    return [p for _, a, b in cmds for p in range(a, b)]


def test_the_small_conversation():
    cmds, rows = L.schedule(PART, "serve")
    assert cmds == [("P", 0, 10), ("S", 10, 14), ("P", 14, 18), ("P", 18, 21), ("S", 21, 24)]
    assert rows == [9, 10, 11, 12, 13, 17, 20, 21, 22, 23]
    assert [r + 1 for r in rows] == [p for p, c in enumerate(PART) if c == L.OUTPUT]
    assert L.schedule(PART, "rows") == ([("S", 0, len(PART) - 1)], list(range(len(PART) - 1)))
    assert L.command_lines(IDS, cmds)[:2] == ["R", "P " + " ".join(map(str, IDS[:10]))]
    with pytest.raises(AssertionError):
        L.schedule([2, 2, 1], "serve")  # an output token with nothing before it has no row
    with pytest.raises(AssertionError):
        L.schedule(PART, "prefill")


def test_every_output_token_of_the_five_tasks_has_one_row():
    tasks = L.load_tasks()
    assert tuple(tasks) == L.TASKS
    for name, t in tasks.items():
        cmds, rows = L.schedule(t["part"], "serve")
        out = [p for p, c in enumerate(t["part"]) if c == L.OUTPUT]
        assert [r + 1 for r in rows] == out and len(out) == OUTPUT_TOKENS[name]
        f = fed(cmds)
        assert f == list(range(len(f))) and rows[-1] == f[-1]  # every token once, in order, nothing after the last row
        assert len(rows) == sum(1 if c == "P" else b - a for c, a, b in cmds)
        assert all(t["part"][a] == L.OUTPUT for c, a, b in cmds if c == "S")
        # a prompt piece carries the turn's last output token, then prompt tokens only
        assert all(set(t["part"][a + (a > 0):b]) <= {L.PREFIX, L.PROMPT} for c, a, b in cmds if c == "P")
        lines = L.command_lines(t["ids"], cmds)
        assert sum(len(ln.split()) - 1 for ln in lines[1:]) == len(f)
        _, every = L.schedule(t["part"], "rows")
        assert every == list(range(len(t["ids"]) - 1))
    assert sum(OUTPUT_TOKENS.values()) == 7766


# ---- the driver ------------------------------------------------------------------------------------------------------
def tfdump(model: Path, out: Path, lines: List[str], chunk: int = 512) -> np.ndarray:
    assert EXE.is_file(), "native build missing (make native)"
    p = subprocess.run([str(EXE), "tfdump", str(model), str(out), str(MAX_LEN), str(chunk)],
                       input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=120, env=environment())
    assert p.returncode == 0, p.stdout[-1000:] + p.stderr[-2000:]
    got = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
    assert len(got) == sum(ln[0] in "PS" for ln in lines)
    rows = np.fromfile(out, np.float32).reshape(-1, q35_dn.TINY.vocab)
    assert rows.shape[0] == sum(g["rows"] for g in got)
    return rows


def reference(ref: ModelRef, cmds, chunk: int = 512) -> np.ndarray:
    """The same passes on the kernel reference: a P piece cut at the absolute multiples of the chunk, the head on its
    last row; an S token one row. fp16 logits as the fp32 the engine copies out."""
    ref.reset()
    rows = []
    for c, a, b in cmds:
        if c == "S":
            rows += [ref.forward([t])[0] for t in IDS[a:b]]
            continue
        cuts = [a, *[p for p in range(a + 1, b) if p % chunk == 0], b]
        last = [ref.forward(IDS[s:e], last_only=True) for s, e in zip(cuts[:-1], cuts[1:], strict=True)][-1]
        rows.append(last[0])
    return torch.stack(rows).float().numpy()


def test_the_driver_writes_the_reference_rows_in_both_schedules(model, tmp_path):
    ref = ModelRef(model, MAX_LEN)
    serve, rows = L.schedule(PART, "serve")[0], L.schedule(PART, "rows")[0]
    got = tfdump(model, tmp_path / "a.f32", L.command_lines(IDS, serve) + L.command_lines(IDS, rows))
    want = np.concatenate([reference(ref, serve), reference(ref, rows)])
    assert got.shape == want.shape == (10 + len(PART) - 1, q35_dn.TINY.vocab)
    assert got.tobytes() == want.tobytes()
    # the two schedules are different arithmetic (a 10-row pass against its rows one at a time is a different
    # sum order only above 16 rows, N5 G540; here the pieces are short and the rows are equal or close)
    assert np.abs(got[:10] - got[10:][L.schedule(PART, "serve")[1]]).max() <= 0.05 * np.abs(got).max()
    # a chunk of 4: the pieces are cut at the absolute multiples of 4, a continued piece included
    got4 = tfdump(model, tmp_path / "b.f32", L.command_lines(IDS, serve), chunk=4)
    assert got4.tobytes() == reference(ref, serve, chunk=4).tobytes()


def test_the_driver_refuses_what_it_cannot_run(model, tmp_path):
    def run(line: str, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([str(EXE), "tfdump", str(model), str(tmp_path / "c.f32"), *(args or (str(MAX_LEN),))],
                              input=line + "\n", capture_output=True, text=True, timeout=120, env=environment())
    assert run("X 1 2").returncode != 0
    assert run("P").returncode != 0
    assert run("S " + " ".join(["1"] * (MAX_LEN + 1))).returncode != 0
    assert run("P 1 2", str(MAX_LEN), "0").returncode != 0


# ---- the oracle ------------------------------------------------------------------------------------------------------
def test_the_layer_by_layer_oracle_is_the_forward_pass(model, tmp_path):
    torch.set_num_threads(1)
    eng = file_oracle(str(model.parent / "ckpt"), Cbin(model), max_len=MAX_LEN)
    seqs = {"a": IDS, "b": IDS[::-1][:11], "c": [3]}
    with torch.no_grad():
        want = {n: eng.forward(ids).clone() for n, ids in seqs.items()}
    state = tmp_path / "state.npz"
    seen: List[int] = []
    hid = L.oracle_hidden(eng, seqs, state, lambda li, s: seen.append(li))
    assert seen == list(range(eng.n_layers)) and int(np.load(state)["__layer__"]) == eng.n_layers - 1
    with torch.no_grad():
        for n in seqs:
            got = L.oracle_head(eng, hid[n])
            assert got.shape == want[n].shape and torch.equal(got, want[n]), n
            # any rows of it: the product over fewer rows is another BLAS sum order, fp32's last bits
            assert torch.allclose(L.oracle_head(eng, hid[n][2:5]), want[n][2:5], rtol=1e-5, atol=1e-5)
    # resumed: the first layer alone, then the rest from the stream on disk
    part = tmp_path / "part.npz"
    layers, eng.n_layers = eng.n_layers, 1
    L.oracle_hidden(eng, seqs, part)
    eng.n_layers = layers
    seen.clear()
    again = L.oracle_hidden(eng, seqs, part, lambda li, s: seen.append(li))
    assert seen == list(range(1, layers)) and all(torch.equal(again[n], hid[n]) for n in seqs)
    with pytest.raises(AssertionError):
        L.oracle_hidden(eng, {"a": IDS[:5]}, part)  # another sequence's stream is not resumed
    # N5 G593 (b): nor one of the same names and lengths with other ids, nor another model file's
    with pytest.raises(AssertionError, match="other ids or another model file"):
        L.oracle_hidden(eng, {**seqs, "a": IDS[::-1]}, part)
    size = model.stat().st_size
    L.oracle_hidden(eng, seqs, tmp_path / "sized.npz", model_bytes=size)
    with pytest.raises(AssertionError, match="other ids or another model file"):
        L.oracle_hidden(eng, seqs, tmp_path / "sized.npz", model_bytes=size + 1)
    assert all(torch.equal(v, hid[n]) for n, v in L.oracle_hidden(eng, seqs, tmp_path / "sized.npz", model_bytes=size).items())


# ---- the scorer ------------------------------------------------------------------------------------------------------
def test_the_scorer():
    g = torch.Generator().manual_seed(7)
    ref = torch.randn(40, 96, generator=g) * 3
    gold = torch.randint(0, 96, (40,), generator=g)
    same = L.score_rows(ref, ref.clone(), gold)
    assert np.all(same["nll"] == same["nll_ref"]) and np.all(same["kl"] == 0) and not same["changed"].any()
    lp = torch.log_softmax(ref.double(), -1)
    assert np.allclose(same["nll_ref"], -lp[torch.arange(40), gold].numpy())
    assert np.allclose(same["entropy"], -(lp.exp() * lp).sum(-1).numpy())
    top = ref.double().sort(-1, descending=True).values
    assert np.allclose(same["margin"], (top[:, 0] - top[:, 1]).numpy())
    # the gold logit lowered by 1: its probability p becomes p / (p + (1 - p) e), the NLL rises by log(1 - p + p / e) + 1
    low = ref.clone()
    low[torch.arange(40), gold] -= 1.0
    s = L.score_rows(ref, low, gold)
    p = np.exp(-s["nll_ref"])
    assert np.allclose(s["nll"] - s["nll_ref"], 1.0 + np.log(1 - p + p / math.e), atol=1e-5)
    assert (s["kl"] > 0).all() and (s["nll"] > s["nll_ref"]).all()
    assert np.array_equal(s["gold_is_top1_ref"], (ref.argmax(-1) == gold).numpy())
    assert np.array_equal(s["changed"], (ref.argmax(-1) != low.argmax(-1)).numpy())
    assert np.array_equal(s["top1"], low.argmax(-1).numpy())


def test_top1_equality_between_modes_compares_the_token_ids():
    """N5 G593 (c): two schedules whose top-1 is never the gold token and differs on one row of four. The gold token
    keeps its place the same way on every row; the top-1 is equal on three."""
    ref = torch.zeros(4, 8)
    ref[:, 0] = 1.0
    serve, rows = ref.clone(), ref.clone()
    serve[:, 1] = 2.0
    rows[:3, 1] = 2.0
    rows[3, 2] = 2.0
    gold = torch.full((4,), 5)
    pos = np.arange(4)
    m = L.mode_effect({**L.score_rows(ref, serve, gold), "pos": pos}, {**L.score_rows(ref, rows, gold), "pos": pos})
    assert m["n"] == 4 and m["top1_equal_between_modes"] == 0.75 and m["gold_is_top1_equal_between_modes"] == 1.0
    same = L.mode_effect({**L.score_rows(ref, serve, gold), "pos": pos}, {**L.score_rows(ref, serve, gold), "pos": pos})
    assert same["top1_equal_between_modes"] == 1.0 and same["serve_minus_rows"] == 0.0


def tokens(delta: np.ndarray) -> dict:
    n = delta.size
    return {"nll_ref": np.ones(n), "nll": 1.0 + delta, "kl": np.abs(delta), "changed": np.zeros(n, bool),
            "margin": np.linspace(0.1, 9.0, n), "entropy": np.linspace(0.0, 3.0, n)}


def test_the_gate_is_the_upper_bound_over_the_task_means():
    names = ["a", "b", "c", "d", "e"]
    task = np.repeat(np.arange(5), [10, 20, 30, 40, 100])
    means = np.array([0.01, 0.02, 0.03, 0.02, 0.02])
    s = L.summarise(tokens(means[task]), task, names)
    half = 2.7764 * means.std(ddof=1) / math.sqrt(5)
    assert s["n"] == 200 and math.isclose(s["pooled"], means[task].mean())
    assert math.isclose(s["mean_of_tasks"], 0.02) and math.isclose(s["ci95_t"][1], 0.02 + half, rel_tol=1e-4)
    assert s["gate_passes"] and s["tasks"]["c"] == {"n": 30, "delta_nll": pytest.approx(0.03), "kl": pytest.approx(0.03),
                                                    "top1_agreement": 1.0, "ref_nll": 1.0}
    # one task far out: the pooled mean is under the limit, the bound is not
    wide = np.array([0.0, 0.0, 0.0, 0.0, 0.09])
    s = L.summarise(tokens(wide[task]), task, names)
    assert s["pooled"] < L.GATE_NATS < s["ci95_t"][1] and not s["gate_passes"]
    one = L.summarise(tokens(np.full(10, 0.01)), np.zeros(10, int), ["a"])
    assert "gate_passes" not in one and one["n"] == 10
    c = L.classes(tokens(means[task]))
    assert sum(b["n"] for b in c["by_oracle_margin"]) == 200 == sum(b["n"] for b in c["by_oracle_entropy"])
    assert math.isclose(sum(b["share_of_delta_nll"] for b in c["by_oracle_margin"]), 1.0)
    # N5 G593 (m): the open last bin has no upper edge, and the record is strict JSON
    assert c["by_oracle_margin"][-1]["from"] == 8.0 and c["by_oracle_margin"][-1]["to"] is None
    assert c["by_oracle_entropy"][-1]["to"] is None and c["by_oracle_margin"][0]["to"] == 0.5
    assert json.loads(L.dumps(c)) == c
    with pytest.raises(ValueError):
        L.dumps({"to": float("inf")})


# ---- the record ------------------------------------------------------------------------------------------------------
def test_the_record_agrees_with_itself():
    if not RECORD.exists():
        pytest.skip("the run on the real file has not written the record")
    def strict(name: str) -> float:
        raise ValueError(f"{name} is not JSON")
    d = json.loads(RECORD.read_text(), parse_constant=strict)  # N5 G593 (m): no Infinity, no NaN
    assert "/home/" not in RECORD.read_text() and "/var/tmp" not in RECORD.read_text()
    for bins in (d["serve"]["output_classes"], d["rows"]["output_classes"]):
        assert bins["by_oracle_margin"][-1]["to"] is None and bins["by_oracle_margin"][-1]["from"] == 8.0
    o = d["serve"]["output"]
    assert {n: t["n"] for n, t in o["tasks"].items()} == OUTPUT_TOKENS and o["n"] == 7766
    assert math.isclose(o["pooled"], sum(t["n"] * t["delta_nll"] for t in o["tasks"].values()) / o["n"], abs_tol=1e-9)
    assert math.isclose(o["mean_of_tasks"], sum(t["delta_nll"] for t in o["tasks"].values()) / 5, abs_tol=1e-9)
    assert o["gate_nats"] == L.GATE_NATS == 0.05 and o["gate_passes"] == (o["ci95_t"][1] <= 0.05)
    v = d["verdict"]
    assert v["gate_passes"] == o["gate_passes"] and v["upper_bound"] == o["ci95_t"][1]
    assert v["prediction_held"] == (v["gate_passes"] and abs(o["pooled"] - d["prediction"]["output_delta_nll_pooled"])
                                    <= 0.15 * 0.05)
    assert d["prediction"] == L.PREDICTION
    assert [(r["task"], r["mode"]) for r in d["runs"]] == [*[(n, "serve") for n in L.TASKS], ("unique", "rows")]
    w = d["rows"]
    assert w["output"]["n"] == OUTPUT_TOKENS["unique"] and w["prefix"]["n"] == 1237
    m = d["mode_effect"]["unique"]
    assert m["n"] == 286 and math.isclose(m["serve_delta_nll"], o["tasks"]["unique"]["delta_nll"], abs_tol=1e-12)
    assert math.isclose(m["serve_minus_rows"], m["serve_delta_nll"] - m["rows_delta_nll"], abs_tol=1e-9)
    # N5 G593 (c): this run's figure is the gold token's place, kept under that name; its logits were scratch, so
    # the token-id equality `score` now writes is not in this record
    assert m["gold_is_top1_equal_between_modes"] == 284 / 286 and "top1_equal_between_modes" not in m
