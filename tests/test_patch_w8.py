"""tools/patch_w8_cbin.py (W8 and W4 replacements) and the symmetric W8 GPTQ of scripts/gptq_v2.py (CPU only)."""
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
from runtime.qlinear import hadamard_rotate, pack_w4, pack_w8, quantize_weight, unpack_w4  # noqa: E402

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
    with pytest.raises(SystemExit, match="not the GPTQ file's asymmetric W4"):  # a W4 file never patches a W8 linear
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


def w4_head_cbin(tmp_path, K=256, N=64, g=128, tied=False):
    """A tiny BPTS-shaped .cbin: a W4 asymmetric g128 head (tools/convert_bpts.py's QLinear(W, None, 4, 128)) beside
    an fp16 embedding table and a BPTS layer linear."""
    torch.manual_seed(1)
    qw, sc, of = quantize_weight(torch.randn(N, K), 4, g)
    tensors = {"lm_head.qweight": qw, "lm_head.scales": sc, "lm_head.offsets": of,
               "layers.0.q.hi": torch.randint(0, 255, (K // 8, N), dtype=torch.uint8),
               "embed": torch.randn(N, K).half()}
    table, blobs, off = {}, [], 0
    for name, t in tensors.items():
        b = t.contiguous().view(torch.uint8).numpy().tobytes()
        table[name] = {"offset": off, "nbytes": len(b), "dtype": str(t.dtype), "shape": list(t.shape)}
        blobs.append(b + b"\0" * (-len(b) % cbin_checksum.ALIGN))
        off += len(blobs[-1])
    h = {"config": {"hadamard": False, "tie_embeddings": tied}, "tensors": table,
         "linears": {"lm_head": {"layout": "w4", "bits": 4, "group": g, "n": N, "k": K, "has_offsets": True,
                                 "has_bias": False},
                     "layers.0.q": {"layout": "bpts", "group": g, "n": N, "k": K, "has_bias": False}}}
    raw = json.dumps(h).encode()
    p = tmp_path / "bpts.cbin"
    p.write_bytes(b"CBIN0001" + struct.pack("<Q", len(raw)) + raw + b"\0" * (-(16 + len(raw)) % cbin_checksum.ALIGN)
                  + b"".join(blobs))
    cbin_checksum.seal(p)
    return p


def w4_gptq_file(tmp_path, entries, meta=None):
    """scripts/gptq_dense.py --bits 4 --head entries {src: (codes [K, N] in 0..15, scales, offsets)} -> safetensors."""
    out = {}
    for src, (codes, scales, offsets) in entries.items():
        out[src + ".qweight"], out[src + ".scales"], out[src + ".offsets"] = pack_w4(codes), scales, offsets
        out[src + ".qcodes"] = codes.to(torch.uint8)  # ignored by the patch tool
    p = tmp_path / "g4.safetensors"
    save_file(out, str(p), metadata={"bits": "4", "group": "128", "hadamard": "0", **(meta or {})})
    return p


def head_entry(K=256, N=64, g=128):
    torch.manual_seed(2)
    return torch.randint(0, 16, (K, N)), torch.rand(K // g, N).half(), torch.randn(K // g, N).half()


def w4_codes_of(path, name):
    L = pw.header_of(path)[0]["linears"][name]
    return unpack_w4(torch.frombuffer(bytearray(blob(path, name + ".qweight")), dtype=torch.int32).view(L["k"] // 8, -1))


def test_w4_head_round_trips(tmp_path, monkeypatch):
    base, out = w4_head_cbin(tmp_path), tmp_path / "o.cbin"
    codes, sc, of = head_entry()
    g = w4_gptq_file(tmp_path, {"lm_head": (codes, sc, of)})
    run([base, g, out, "--only", "lm_head"], monkeypatch)
    h, _ = pw.header_of(out)
    assert cbin_checksum.verify(out) and "gptq_w8" not in h
    assert h["gptq_w4"]["linears"] == ["lm_head"] and h["gptq_w4"]["sha256"] == pw.file_sha(g)
    assert torch.equal(w4_codes_of(out, "lm_head"), codes)
    assert blob(out, "lm_head.scales") == sc.numpy().tobytes() and blob(out, "lm_head.offsets") == of.numpy().tobytes()
    assert {n for n in h["tensors"] if blob(out, n) != blob(base, n)} == {
        "lm_head.qweight", "lm_head.scales", "lm_head.offsets"}


def test_w4_head_from_a_tied_models_table(tmp_path, monkeypatch):  # gptq_dense names a tied head model.embed_tokens
    base, out = w4_head_cbin(tmp_path, tied=True), tmp_path / "o.cbin"
    codes, sc, of = head_entry()
    run([base, w4_gptq_file(tmp_path, {"model.embed_tokens": (codes, sc, of)}), out, "--only", "lm_head"], monkeypatch)
    assert torch.equal(w4_codes_of(out, "lm_head"), codes)


def test_w4_head_of_an_untied_model_refuses_the_table(tmp_path, monkeypatch):  # Codex: embeddings are not its head
    base, out = w4_head_cbin(tmp_path), tmp_path / "o.cbin"
    with pytest.raises(SystemExit, match="not tied"):
        run([base, w4_gptq_file(tmp_path, {"model.embed_tokens": head_entry()}), out, "--only", "lm_head"], monkeypatch)


def test_w4_layers_identity_patch(tmp_path, monkeypatch):  # the golden's W4 g64 layer linears, same codes
    names, entries = ("layers.0.q", "layers.1.down"), {}
    for n in names:
        L = pw.header_of(GOLDEN)[0]["linears"][n]
        sc, of = (torch.frombuffer(bytearray(blob(GOLDEN, n + t)), dtype=torch.float16).view(L["k"] // 64, L["n"])
                  for t in (".scales", ".offsets"))
        _, i, proj = n.split(".")
        entries[f"model.layers.{i}.{pw.MOD[proj]}"] = (w4_codes_of(GOLDEN, n), sc, of)
    out = tmp_path / "o.cbin"
    run([GOLDEN, w4_gptq_file(tmp_path, entries, {"group": "64"}), out, "--only", ",".join(names)], monkeypatch)
    assert pw.header_of(out)[0]["gptq_w4"]["linears"] == list(names)
    for name in pw.header_of(GOLDEN)[0]["tensors"]:
        assert blob(out, name) == blob(GOLDEN, name), name


def test_w4_refusals(tmp_path, monkeypatch):
    base, out = w4_head_cbin(tmp_path), tmp_path / "o.cbin"
    codes, sc, of = head_entry()
    ok = {"lm_head": (codes, sc, of)}
    with pytest.raises(SystemExit, match="not the GPTQ file's asymmetric W4 g64"):
        run([base, w4_gptq_file(tmp_path, {"lm_head": head_entry(g=64)}, {"group": "64"}), out, "--only", "lm_head"],
            monkeypatch)
    with pytest.raises(SystemExit, match="scales"):  # one group too few
        run([base, w4_gptq_file(tmp_path, {"lm_head": (codes, sc[:1], of)}), out, "--only", "lm_head"], monkeypatch)
    with pytest.raises(SystemExit, match="qweight"):  # half the inputs
        run([base, w4_gptq_file(tmp_path, {"lm_head": (codes[:128], sc, of)}), out, "--only", "lm_head"], monkeypatch)
    no_off = tmp_path / "n.safetensors"
    save_file({"lm_head.qweight": pack_w4(codes), "lm_head.scales": sc}, str(no_off),
              metadata={"bits": "4", "group": "128", "hadamard": "0"})
    with pytest.raises(SystemExit, match="not an asymmetric W4 entry"):
        run([base, no_off, out, "--only", "lm_head"], monkeypatch)
    with pytest.raises(SystemExit, match="Hadamard"):
        run([base, w4_gptq_file(tmp_path, ok, {"hadamard": "64"}), out, "--only", "lm_head"], monkeypatch)
    with pytest.raises(SystemExit, match="layers.0.q: base is"):  # a BPTS layer is not a W4 linear
        run([base, w4_gptq_file(tmp_path, ok), out, "--only", "layers.0.q"], monkeypatch)
    with pytest.raises(SystemExit, match="not W8 or W4"):
        run([base, w4_gptq_file(tmp_path, ok, {"bits": "6"}), out, "--only", "lm_head"], monkeypatch)
    with pytest.raises(SystemExit, match="lm_head: base is W6"):  # the golden's head is W6
        run([GOLDEN, w4_gptq_file(tmp_path, {"lm_head": head_entry(K=128, N=512, g=64)}, {"group": "64"}), out,
             "--only", "lm_head"], monkeypatch)
    assert not out.exists() and not (tmp_path / "o.cbin.tmp").exists()


def test_w4_refuses_a_bpts_record_with_w4_fields_and_a_bad_group(tmp_path, monkeypatch):  # Codex r2 #1 / #3
    base, out = w4_head_cbin(tmp_path), tmp_path / "o.cbin"
    codes, sc, of = head_entry()
    entries = {"lm_head": (codes, sc, of), "model.layers.0.self_attn.q_proj": (codes.clone(), sc.clone(), of.clone())}
    real = pw.header_of

    def forged(path):  # the BPTS layer also claims bits 4 / offsets: the layout still refuses it
        h, rest = real(path)
        if str(path) == str(base):
            h["linears"]["layers.0.q"].update(bits=4, has_offsets=True)
        return h, rest
    monkeypatch.setattr(pw, "header_of", forged)
    with pytest.raises(SystemExit, match="layers.0.q: base is"):
        run([base, w4_gptq_file(tmp_path, entries), out, "--only", "layers.0.q"], monkeypatch)
    for bad in ("x", "\u00b2"):  # Codex r3: str.isdigit() accepts a superscript two
        with pytest.raises(SystemExit, match="no integer group"):
            run([base, w4_gptq_file(tmp_path, entries, {"group": bad}), out, "--only", "lm_head"], monkeypatch)
    with pytest.raises(SystemExit, match="neither 0 nor 64"):
        run([base, w4_gptq_file(tmp_path, entries, {"hadamard": "32"}), out, "--only", "lm_head"], monkeypatch)
