"""tools/patch_w8_cbin.py and the symmetric W8 GPTQ of scripts/gptq_v2.py (CPU only)."""
import json
import struct
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "scripts"))
import cbin_checksum  # noqa: E402
import gptq_v2  # noqa: E402
import patch_w8_cbin as pw  # noqa: E402
from runtime.qlinear import hadamard_rotate, pack_w8, quantize_weight  # noqa: E402

GOLDEN = ROOT / "tests/golden/v1/qwen3-tiny.cbin"
W8 = ("layers.0.v", "layers.1.v")  # the golden's W8 g64 linears (no rotation)


def blob(path, name):
    h, start = pw.header_of(path)
    t = h["tensors"][name]
    with open(path, "rb") as f:
        f.seek(start + t["offset"])
        return f.read(t["nbytes"])


def codes_of(path, name):
    """[K, N] int8 codes from a W8 qweight (the inverse of pack_w8)."""
    h, _ = pw.header_of(path)
    L = h["linears"][name]
    w = torch.frombuffer(bytearray(blob(path, name + ".qweight")), dtype=torch.int8)
    return w.view(L["k"] // 4, L["n"], 4).permute(0, 2, 1).reshape(L["k"], L["n"]).contiguous()


def gptq_file(tmp_path, entries, meta=None):
    out = {}
    for name, (codes, scales) in entries.items():
        src = f"model.layers.{name.split('.')[1]}.self_attn.v_proj"
        out[src + ".qcodes"], out[src + ".scales"] = codes, scales
    p = tmp_path / "g.safetensors"
    save_file(out, str(p), metadata={"bits": "8", "group": "64", "hadamard": "0", **(meta or {})})
    return p


def scales_of(path, name):
    return torch.frombuffer(bytearray(blob(path, name + ".scales")), dtype=torch.float16).view(-1, 64).clone()


def run(argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["patch_w8_cbin.py", *map(str, argv)])
    pw.main()


def test_pack_inverse_and_identity_patch(tmp_path, monkeypatch):
    for n in W8:
        assert torch.equal(pack_w8(codes_of(GOLDEN, n)).view(torch.uint8).flatten(),
                           torch.frombuffer(bytearray(blob(GOLDEN, n + ".qweight")), dtype=torch.uint8))
    g = gptq_file(tmp_path, {n: (codes_of(GOLDEN, n), scales_of(GOLDEN, n)) for n in W8})
    out = tmp_path / "o.cbin"
    run([GOLDEN, g, out, "--only", ",".join(W8)], monkeypatch)
    h, _ = pw.header_of(out)
    assert cbin_checksum.verify(out) and h["gptq_w8"]["linears"] == list(W8)
    for name in pw.header_of(GOLDEN)[0]["tensors"]:  # same codes: every tensor byte-identical
        assert blob(out, name) == blob(GOLDEN, name), name


def test_only_the_named_tensors_change(tmp_path, monkeypatch):
    c = codes_of(GOLDEN, W8[0]).clone()
    c[0, 0] = -c[0, 0] if c[0, 0] else 1
    g = gptq_file(tmp_path, {W8[0]: (c, scales_of(GOLDEN, W8[0]))})
    out = tmp_path / "o.cbin"
    run([GOLDEN, g, out, "--only", W8[0]], monkeypatch)
    changed = [n for n in pw.header_of(GOLDEN)[0]["tensors"] if blob(out, n) != blob(GOLDEN, n)]
    assert changed == [W8[0] + ".qweight"]
    assert torch.equal(codes_of(out, W8[0]), c)


def test_refusals(tmp_path, monkeypatch):
    ok = {n: (codes_of(GOLDEN, n), scales_of(GOLDEN, n)) for n in W8}
    out = tmp_path / "o.cbin"
    with pytest.raises(SystemExit, match="not the GPTQ file's symmetric W8"):  # every layer linear: the W4 ones too
        run([GOLDEN, gptq_file(tmp_path, ok), out], monkeypatch)
    with pytest.raises(SystemExit, match="Hadamard"):
        run([GOLDEN, gptq_file(tmp_path, ok, {"hadamard": "64"}), out, "--only", W8[0]], monkeypatch)
    with pytest.raises(SystemExit, match="not the GPTQ file's symmetric W8 g128"):
        run([GOLDEN, gptq_file(tmp_path, ok, {"group": "128"}), out, "--only", W8[0]], monkeypatch)
    with pytest.raises(SystemExit, match="not W8"):
        run([GOLDEN, gptq_file(tmp_path, ok, {"bits": "4"}), out, "--only", W8[0]], monkeypatch)
    with pytest.raises(SystemExit, match="does not have"):
        run([GOLDEN, gptq_file(tmp_path, ok), out, "--only", "layers.9.v"], monkeypatch)
    with pytest.raises(SystemExit, match="lm_head: base is W6"):  # this golden's head is W6 beside its own table
        run([GOLDEN, gptq_file(tmp_path, ok), out, "--only", "lm_head"], monkeypatch)
    c, sc = ok[W8[0]]
    bad_code = c.clone()
    bad_code[0, 0] = -128
    with pytest.raises(SystemExit, match="in -127..127"):
        run([GOLDEN, gptq_file(tmp_path, {W8[0]: (bad_code, sc)}), out, "--only", W8[0]], monkeypatch)
    with pytest.raises(SystemExit, match="scales"):  # same bytes, transposed
        run([GOLDEN, gptq_file(tmp_path, {W8[0]: (c, sc.t().contiguous())}), out, "--only", W8[0]], monkeypatch)
    assert not out.exists() and not (tmp_path / "o.cbin.tmp").exists()


def test_provenance_is_not_taken_from_the_gptq_files_metadata(tmp_path, monkeypatch):
    g = gptq_file(tmp_path, {W8[0]: (codes_of(GOLDEN, W8[0]), scales_of(GOLDEN, W8[0]))},
                  {"sha256": "forged", "file": "forged", "linears": "forged"})
    out = tmp_path / "o.cbin"
    run([GOLDEN, g, out, "--only", W8[0]], monkeypatch)
    rec = pw.header_of(out)[0]["gptq_w8"]
    assert rec["sha256"] == pw.file_sha(g) and rec["file"] == "g.safetensors" and rec["linears"] == [W8[0]]


def test_symmetric_gptq_is_rtn_under_an_identity_hessian_and_targets_sink_tokens():
    torch.manual_seed(0)
    W = torch.randn(64, 256)
    q, s, o = gptq_v2.gptq(W, torch.eye(256), 128, 8, sym=True)
    qw, sw, _ = quantize_weight(W, 8, 128)
    assert o is None and torch.equal(s, sw) and torch.equal(pack_w8(q.t().contiguous()), qw)
    X = torch.randn(4096, 256)
    X[:64, 7] *= 300  # sink tokens: one massive channel, spread over a 64-block by the rotation
    Xr, Wr = hadamard_rotate(X), hadamard_rotate(W)

    def sink_err(H):
        q, s, _ = gptq_v2.gptq(Wr, H, 128, 8, sym=True)
        return ((Xr[:64] @ (q.float() * s.float().repeat_interleave(128, 0).t() - Wr).t()) ** 2).mean()
    assert sink_err(Xr.t() @ Xr) < 0.1 * sink_err(torch.eye(256))
    with pytest.raises(ValueError, match="bits 8"):
        gptq_v2.gptq(W, torch.eye(256), 128, 4, sym=True)


def test_header_of_refuses_a_non_cbin(tmp_path):
    p = tmp_path / "x.cbin"
    p.write_bytes(b"NOTACBIN" + struct.pack("<Q", 2) + json.dumps({}).encode())
    with pytest.raises(SystemExit, match="not a .cbin"):
        pw.header_of(p)
