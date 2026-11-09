"""G191: tools/ktune.py's shape selection, decision rule and table merge, and the committed table's format (CPU only)."""
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import ktune  # noqa: E402


def _cbin(tmp_path, linears, sha: str | int = "a" * 64):
    blob = json.dumps({"format": 1, "linears": linears, "blob_sha256": sha}).encode()
    p = tmp_path / "m.cbin"
    p.write_bytes(b"CBIN0001" + struct.pack("<Q", len(blob)) + blob)
    return p


def test_shapes_are_every_linear_but_the_head_deduplicated(tmp_path):
    lin = {f"layers.{i}.{r}": {"bits": 4, "n": n, "k": k, "group": 64} for i in range(2)
           for r, n, k in (("q", 1536, 1536), ("o", 1536, 1536), ("down", 1536, 8960), ("gate", 8960, 1536))}
    lin["lm_head"] = {"bits": 4, "n": 151936, "k": 1536, "group": 64}
    assert ktune.shapes(ktune.cbin_header(_cbin(tmp_path, lin))) == [(4, 1536, 1536, 64), (4, 1536, 8960, 64),
                                                                     (4, 8960, 1536, 64)]


def test_a_shape_the_head_has_is_not_tuned(tmp_path):  # Codex G191 r2 #4
    lin = {"layers.0.o": {"bits": 4, "n": 1536, "k": 1536, "group": 64},
           "layers.0.down": {"bits": 4, "n": 1536, "k": 8960, "group": 64},
           "lm_head": {"bits": 4, "n": 1536, "k": 1536, "group": 64}}
    assert ktune.shapes(ktune.cbin_header(_cbin(tmp_path, lin))) == [(4, 1536, 8960, 64)]


def test_decision_needs_a_gain_above_twice_the_noise():
    assert ktune.decide([10.0, 10.1, 10.0], [9.5, 9.6, 9.5])["ks4"]          # gain 0.5 > 2 x 0.1
    assert not ktune.decide([10.0, 10.3, 10.0], [9.8, 9.9, 9.8])["ks4"]      # gain 0.2 < 2 x 0.3
    assert not ktune.decide([10.0, 10.0, 10.0], [10.1, 10.1, 10.1])["ks4"]   # slower


def test_equal_arms_never_choose_ks4():
    assert not ktune.decide([10.0, 10.0, 10.0], [10.0, 10.0, 10.0])["ks4"]
    assert not ktune.decide([10.0, 10.3, 10.0], [9.8, 9.9, 9.8])["ks4"]


def _row(model, ks4, **kw):
    r = {"gpu": "G", "cc": 75, "sms": 14, "bits": 4, "n": 1536, "k": 1536, "group": 64, "ks": 4 if ks4 else 8,
         "evidence": {model: {"ks4": ks4}}}
    return {**r, **kw}


def test_merge_keeps_every_models_verdict():  # Codex G191 #4 / r4 #1
    t = ktune.merge({}, [_row("a", True)])
    assert [r["ks"] for r in t["rows"]] == [4]
    t = ktune.merge(t, [_row("b", False)])          # another model rejects: KS 8
    assert [r["ks"] for r in t["rows"]] == [8]
    t = ktune.merge(t, [_row("a", True)])           # a's re-run cannot resurrect it while b's rejection stands
    assert [r["ks"] for r in t["rows"]] == [8] and set(t["rows"][0]["evidence"]) == {"a", "b"}
    t = ktune.merge(t, [_row("b", True)])           # b re-measured as a win: KS 4
    assert [r["ks"] for r in t["rows"]] == [4]
    t = ktune.merge(t, [_row("a", True, gpu="H")])  # another GPU model: its own row (Codex G191 r4 #2)
    assert len(t["rows"]) == 2


def test_a_model_without_a_canonical_checksum_is_refused(tmp_path):  # Codex G191 r6 #3
    import pytest
    lin = {"layers.0.o": {"bits": 4, "n": 1536, "k": 1536, "group": 64}}
    for bad in ("x" * 64, "A" * 64, 7):  # a missing / empty one is computed from the file instead
        (tmp_path / str(len(str(bad)))).mkdir(exist_ok=True)
        with pytest.raises(SystemExit):
            ktune.tune([_cbin(tmp_path / str(len(str(bad))), lin, bad)], 2, ("G", 75, 14), lambda m, f: 1.0)


def test_reps_below_two_is_refused():  # Codex G191 #7
    import pytest
    with pytest.raises(SystemExit):
        ktune.main(["x.cbin", "--reps", "1"])


def test_tune_alternates_the_arms(tmp_path):  # Codex G191 r3 #1 / #2
    m = _cbin(tmp_path, {"layers.0.o": {"bits": 4, "n": 1536, "k": 1536, "group": 64}})
    calls = []

    def run(model, force):
        calls.append(force[0])
        return 9.0 if force.startswith("4") else 10.0
    rows = ktune.tune([m], 3, ("G", 75, 14), run)
    assert calls == ["8", "4", "4", "8", "8", "4"]
    assert [(r["ks"], r["gpu"], list(r["evidence"])) for r in rows] == [(4, "G", ["a" * 64])]


def test_evidence_is_keyed_by_content_not_file_name(tmp_path):  # Codex G191 r5 #3
    lin = {"layers.0.o": {"bits": 4, "n": 1536, "k": 1536, "group": 64}}
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    ma, mb = _cbin(tmp_path / "a", lin, "a" * 64), _cbin(tmp_path / "b", lin, "b" * 64)  # same file name, two models
    rows = ktune.tune([ma, mb], 2, ("G", 75, 14), lambda m, f: (9.0 if m == ma else 11.0) if f[0] == "4" else 10.0)
    assert [r["ks"] for r in ktune.merge({}, rows)["rows"]] == [8]


def test_committed_table_is_well_formed():
    t = json.loads((ROOT / "native/ktune.json").read_text())
    assert t["version"] == 1
    for r in t["rows"]:
        assert {"gpu", "cc", "sms", "bits", "n", "k", "group", "ks", "evidence"} <= set(r) and r["ks"] in (4, 8)
        assert r["ks"] == (4 if all(e["ks4"] for e in r["evidence"].values()) else 8)
