"""tools/convert_q35.py with GPTQ classes (N5 G742): a width spec's "gptq" method and --gram, on test_q35_convert's
tiny checkpoint with synthetic Grams.

CPU only. The stored codes are read back by `Cbin` and dequantised by runtime.qlinear.dequantize_weight (what the
kernel computes with); the expected weights are kat_gptq.gptq_qdq's, the function evalfit.py scores, on the whole
source matrix (q_proj before its split, as evalfit runs it)."""
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest
import torch

from q35_tiny import PRE, Cbin
from runtime.qlinear import dequantize_weight
from test_q35_convert import MAX_LEN, TYPES, q_rows, write_checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import convert_q35 as cq  # noqa: E402

# every one of the eight classes, both widths, both groups, each method letter and a damping suffix
ROW = {"dn_qkv": [8, 128, "ga"], "dn_z": [4, 64, "gam"], "dn_out": [4, 128, "gm"], "q": [4, 64, "gam:0.1"],
       "q_gate": [4, 64, "gam:0.1"], "k": [4, 64, "gam"], "o": [4, 64, "g"], "shared": [4, 64, "gam"]}
# stored name -> (class, source suffix, the q_proj half or None)
DN = {"dn_qkv": ("dn_qkv", "linear_attn.in_proj_qkv.weight", None),
      "dn_z": ("dn_z", "linear_attn.in_proj_z.weight", None),
      "dn_out": ("dn_out", "linear_attn.out_proj.weight", None)}
ATT = {"q": ("q", "self_attn.q_proj.weight", False), "q_gate": ("q_gate", "self_attn.q_proj.weight", True),
       "k": ("k", "self_attn.k_proj.weight", None), "o": ("o", "self_attn.o_proj.weight", None)}
SH = {f"sh_{m}": ("shared", f"mlp.shared_expert.{m}_proj.weight", None) for m in ("gate", "up", "down")}


@pytest.fixture(scope="module", autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("q35g") / "ckpt"
    return d, write_checkpoint(d)


@pytest.fixture(scope="module")
def gram(tiny, tmp_path_factory):
    """calib.py --gram's directory for the tiny checkpoint: X^T X of correlated inputs per Gram key."""
    G = cq.kat_gptq()
    d = tmp_path_factory.mktemp("gram")
    g = torch.Generator().manual_seed(7)
    for li in range(len(TYPES)):
        grams, n = {}, {}
        # keyed by the canonical name (model.layers.L...), as calib.py writes them
        for name in sorted({G.gram_key(f"model.layers.{li}.{suffix}") for _, suffix, _ in stored(li).values()}):
            k = tiny[1][PRE + name.removeprefix("model.")].shape[1]
            X = torch.randn(600, 16, generator=g) @ torch.randn(16, k, generator=g)
            X += 0.3 * torch.randn(600, k, generator=g)
            grams[name], n[name] = X.t() @ X, 600
        torch.save({"gram": grams, "n": n}, d / f"layer_{li}.pt")
    return d


def stored(li: int) -> dict:
    return {**(DN if TYPES[li] == "linear_attention" else ATT), **SH}


def test_no_plan_is_the_same_bytes(tiny, tmp_path):
    """Without a GPTQ class nothing changes: the default file, and the same widths stated as a plan row."""
    a, b = tmp_path / "a.cbin", tmp_path / "b.cbin"
    cq.convert(str(tiny[0]), str(a), max_len=MAX_LEN, threads=2)
    row = {c: [d["bits"], d["group"]] for c, d in cq.DEFAULT_WIDTHS.items()}
    cq.convert(str(tiny[0]), str(b), max_len=MAX_LEN, threads=2, widths=cq.plan_widths(row))
    assert a.read_bytes() == b.read_bytes()
    h = Cbin(a).header
    assert "gram" not in h["quant"] and all("gptq" not in d for d in h["quant"]["classes"].values())


def test_stored_codes_dequantise_to_the_scored_weights(tiny, gram, tmp_path):
    G = cq.kat_gptq()
    out, base = tmp_path / "g.cbin", tmp_path / "base.cbin"
    cq.convert(str(tiny[0]), str(out), max_len=MAX_LEN, threads=2, widths=cq.plan_widths(ROW), gram=str(gram))
    cq.convert(str(tiny[0]), str(base), max_len=MAX_LEN, threads=2)
    c, c0 = Cbin(out), Cbin(base)
    grams = G.Grams(str(gram))
    checked = 0
    for li in range(len(TYPES)):
        for name, (cls, suffix, half) in stored(li).items():
            bits, group, method = ROW[cls]
            full, s = f"model.layers.{li}.{suffix}", f"layers.{li}.{name}"
            W = tiny[1][f"{PRE}layers.{li}.{suffix}"]
            want = G.gptq_qdq(W, grams.get(full, W.shape[1]), bits, group, method, name=full)
            if half is not None:
                want = want[q_rows(half)]
            lin = c.linears[s]
            assert (lin["bits"], lin["group"], lin["has_offsets"]) == (bits, group, bits == 4)
            got = dequantize_weight(c.get(s + ".qweight"), c.get(s + ".scales"),
                                    c.get(s + ".offsets") if bits == 4 else None, bits, group).t()
            assert torch.equal(got, want), s  # bit-exact (the G216 round-trip rule)
            assert not torch.equal(c.get(s + ".qweight"), c0.get(s + ".qweight")) or group != c0.linears[s]["group"]
            checked += 1
    assert checked == 2 * 3 + 4 + 3 * 3  # two DeltaNet layers, one attention layer, the shared expert of each
    # the classes outside the plan are today's bytes
    planned, same = set(DN) | set(ATT) | set(SH), 0
    for n, t in c0.header["tensors"].items():
        if re.sub(r"^layers\.\d+\.", "", n).split(".")[0] not in planned:
            assert c.header["tensors"][n]["sha256"] == t["sha256"], n
            same += 1
    assert same > 20


def test_header_states_how_the_file_was_made(tiny, gram, tmp_path):
    out = tmp_path / "g.cbin"
    cq.convert(str(tiny[0]), str(out), max_len=MAX_LEN, threads=2, widths=cq.plan_widths(ROW), gram=str(gram))
    q = Cbin(out).header["quant"]
    for cls, (bits, group, method) in ROW.items():
        assert q["classes"][cls] == {"bits": bits, "group": group, "symmetric": bits == 8, "gptq": method}
    assert "gptq" not in q["classes"]["v"] and "gptq" not in q["classes"]["head"]
    files = {f"layer_{li}.pt": hashlib.sha256((gram / f"layer_{li}.pt").read_bytes()).hexdigest()
             for li in range(len(TYPES))}
    assert q["gram"]["files"] == files
    assert q["gram"]["sha256"] == hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    # another Gram is another identity, and other codes
    other = tmp_path / "gram2"
    other.mkdir()
    for li in range(len(TYPES)):
        d = torch.load(gram / f"layer_{li}.pt", weights_only=True)
        ramp = {k: torch.arange(v.shape[0], dtype=torch.float32) * float(v.diagonal().mean())
                for k, v in d["gram"].items()}
        torch.save({"gram": {k: v + torch.diag(ramp[k]) for k, v in d["gram"].items()}, "n": d["n"]},
                   other / f"layer_{li}.pt")
    out2 = tmp_path / "g2.cbin"
    cq.convert(str(tiny[0]), str(out2), max_len=MAX_LEN, threads=2, widths=cq.plan_widths(ROW), gram=str(other))
    h2 = Cbin(out2).header
    assert h2["quant"]["gram"]["sha256"] != q["gram"]["sha256"] and h2["blob_sha256"] != Cbin(out).header["blob_sha256"]


def test_plan_row_format():
    assert cq.plan_widths({"k": [4, 64, "gam:0.1"], "dn_qkv": [8, 128], "o": [4, 128, "s"]}) == {
        "k": {"bits": 4, "group": 64, "gptq": "gam:0.1"}, "dn_qkv": {"bits": 8, "group": 128},
        "o": {"bits": 4, "group": 128, "search": True}}
    for bad in ({"k": [4]}, {"k": [4, 64, "gam", 1]}, {"k": [4, 64, "x"]}, {"k": "gam"}, {"k": [4, 64, 3]}):
        with pytest.raises(ValueError):
            cq.plan_widths(bad)


@pytest.mark.parametrize("bad", [
    {"k": [4, 64, "gx"]},            # an unknown method letter
    {"k": [4, 64, "gam:2"]},         # damping outside (0, 1]
    {"dn_qkv": [8, 128, "gm"]},      # W8 is symmetric: no MSE range
    {"nope": [4, 64, "gam"]},        # an unknown class
    {"experts": [4, 64, "gam"]},     # classes evalfit does not score with GPTQ
    {"head": [4, 128, "g"]},
    {"embed": [8, 128, "g"]},
])
def test_unknown_method_or_class_is_refused(tiny, gram, tmp_path, bad):
    with pytest.raises(ValueError):
        cq.convert(str(tiny[0]), str(tmp_path / "bad.cbin"), max_len=MAX_LEN, widths=cq.plan_widths(bad),
                   gram=str(gram))
    assert not list(tmp_path.glob("bad.cbin*"))


def test_gram_and_gptq_come_together(tiny, gram, tmp_path):
    for widths, grams in ((cq.plan_widths({"k": [4, 64, "gam"]}), None),            # GPTQ without Grams
                          (None, str(gram)),                                        # Grams nothing would read
                          ({"k": {"gptq": "g", "search": True}}, str(gram)),        # two methods on one class
                          (cq.plan_widths({"o": [4, 64, "g"]}), str(tmp_path))):    # a layer's file is missing
        with pytest.raises(ValueError):
            cq.convert(str(tiny[0]), str(tmp_path / "bad.cbin"), max_len=MAX_LEN, widths=widths, gram=grams)
    assert not list(tmp_path.glob("bad.cbin*"))


def test_cli_takes_a_row_of_the_experiment_file(tiny, gram, tmp_path, monkeypatch):
    plan = tmp_path / "rows.json"
    plan.write_text(json.dumps({"r1": ROW, "r2": {"k": [4, 64]}}))
    out = tmp_path / "cli.cbin"
    monkeypatch.setattr(sys, "argv", ["convert_q35.py", str(tiny[0]), str(out), "--max-len", str(MAX_LEN), "--threads",
                                      "2", "--quant-plan", str(plan), "r1", "--gram", str(gram)])
    cq.main()
    ref = tmp_path / "ref.cbin"
    cq.convert(str(tiny[0]), str(ref), max_len=MAX_LEN, threads=2, widths=cq.plan_widths(ROW), gram=str(gram))
    assert out.read_bytes() == ref.read_bytes()
    monkeypatch.setattr(sys, "argv", ["convert_q35.py", str(tiny[0]), str(out), "--quant-plan", str(plan), "nope"])
    with pytest.raises(SystemExit):
        cq.main()
