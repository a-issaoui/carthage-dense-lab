"""ROADMAP V3: mutation fuzzer for the .cbin loader.

Each case writes a SPARSE copy of the production artifact (header edited, weights all zero, no disk blocks) and loads
it through `carthage-native llscore` on one tiny item (load + one short forward). A case fails when the process dies on
a signal, hangs, or reports a CUDA memory fault; a mutation of the model's geometry (dimensions, tensor offsets,
sizes, shapes, dtypes, bit widths, groups) must also be refused rather than loaded. Deterministic cases plus a seeded
random sample (CARTHAGE_FUZZ_CASES, default 40; CARTHAGE_FUZZ_SEED, default 0). GPU: run under the measuring lock.
"""
import copy
import json
import os
import random
import struct
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build/carthage-native"
MODEL = ROOT / "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin"
FAULTS = ("illegal memory access", "misaligned address", "unspecified launch failure", "illegal instruction")


@pytest.fixture(autouse=True)
def _inputs():  # ROADMAP rule 8: a `make test` file fails, not skips, when its inputs are missing
    missing = [str(p) for p in (EXE, MODEL) if not p.exists()]
    assert not missing, f"missing: {missing}"


def read_header(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"CBIN0001"
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    off = 16 + n
    return h, os.path.getsize(path) - (off + (256 - off % 256) % 256)


HEADER, BLOB = read_header(MODEL) if MODEL.is_file() else ({}, 0)


def write_sparse(dst, header, blob=None, raw_len=None, cut=None):
    j = json.dumps(header).encode()
    off = 16 + len(j)
    pad = (256 - off % 256) % 256
    with open(dst, "wb") as f:
        f.write(b"CBIN0001" + struct.pack("<Q", len(j) if raw_len is None else raw_len % 2**64) + j + b"\0" * pad)
        f.truncate(off + pad + (BLOB if blob is None else blob))
        if cut is not None:
            f.truncate(cut)


def load(path, tmp_path):
    items = tmp_path / "items.txt"
    items.write_text("1 2 3 | 4 5\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    env["CARTHAGE_MAX_LEN"] = "512"
    try:
        return subprocess.run([str(EXE), "llscore", str(path), str(items), str(tmp_path / "out.txt")],
                              capture_output=True, text=True, timeout=180, env=env)
    except subprocess.TimeoutExpired:
        return None


def verdict(r, must_refuse):
    if r is None:
        return "hang"
    if r.returncode < 0:
        return f"signal {-r.returncode}"
    if any(s in r.stderr.lower() for s in FAULTS):
        return "CUDA memory fault: " + r.stderr[-300:]
    if must_refuse and r.returncode == 0:
        return "loaded a file whose geometry was corrupted"
    if must_refuse and not r.stderr.strip():
        return f"refused (rc {r.returncode}) without saying why"
    return None


BAD_INTS = [0, -1, 1, 3, 2**31, 2**62, 1.5, "8", None]


def mutations():
    """(name, header edit, must_refuse) - deterministic geometry cases."""
    out = []
    for key in ("hidden", "heads", "kv_heads", "head_dim", "intermediate", "layers", "vocab"):
        for v in BAD_INTS:
            out.append((f"config.{key}={v!r}", lambda h, k=key, v=v: h["config"].__setitem__(k, v), True))
        out.append((f"config.{key}+1", lambda h, k=key: h["config"].__setitem__(k, h["config"][k] + 1), True))
        out.append((f"config.{key} missing", lambda h, k=key: h["config"].pop(k), True))
    for lin in ("lm_head", "layers.0.q", "layers.27.down"):
        for field, vals in (("bits", [0, 3, 7, 9, -1, "4"]), ("group", [0, 1, 3, -64, 2**31]),
                            ("n", [0, -4, 4, 2**40]), ("k", [0, -64, 64, 2**40])):
            for v in vals:
                def edit_linear(h, lin=lin, field=field, v=v):
                    L = h["linears"][lin]
                    L[field] = v if field in ("bits", "group") or isinstance(v, str) or v <= 0 or v >= 2**40 else L[field] + v
                out.append((f"linears.{lin}.{field}~{v!r}", edit_linear, True))
    for t in ("lm_head.qweight", "embed.qweight", "layers.0.q.qweight", "layers.27.down.scales"):
        for field, vals in (("offset", [-1, 1, 2**62, "bloblen"]), ("nbytes", [0, -1, 4, 2**62]),
                            ("dtype", ["f32", "i8", "zz"]), ("shape", ["zero", "neg", "extra", "huge"])):
            for v in vals:
                def edit_tensor(h, t=t, field=field, v=v):
                    T = h["tensors"][t]
                    if field == "offset":
                        T["offset"] = BLOB if v == "bloblen" else v if v != 1 else T["offset"] + 1
                    elif field == "nbytes":
                        T["nbytes"] = v if v != 4 else T["nbytes"] + 4
                    elif field == "dtype":
                        T["dtype"] = v
                    else:
                        T["shape"] = {"zero": [0] + T["shape"][1:], "neg": [-T["shape"][0]] + T["shape"][1:],
                                      "extra": T["shape"] + [2], "huge": [2**40] + T["shape"][1:]}[v]
                out.append((f"tensors.{t}.{field}~{v!r}", edit_tensor, True))
        out.append((f"tensors.{t} missing", lambda h, t=t: h["tensors"].pop(t), True))
        # aligned and inside the file, but on top of another tensor (the overlap rule, not the bounds rules)
        out.append((f"tensors.{t}.offset onto another tensor",
                    lambda h, t=t: h["tensors"][t].__setitem__("offset", h["tensors"]["layers.13.up.qweight"]["offset"]), True))
    # moe_layers / bos_token_id are metadata for the Python side (the engine finds MoE layers by their router tensors and
    # never emits BOS itself): either outcome is fine, a fault is not
    out.append(("config.moe_layers short", lambda h: h["config"].__setitem__("moe_layers", h["config"]["moe_layers"][:3]), False))
    for v in (2, 0, "1", 1.5, None):
        out.append((f"format={v!r}", lambda h, v=v: h.__setitem__("format", v), True))
    out.append(("format missing", lambda h: h.pop("format"), True))
    out.append(("config.windows short", lambda h: h["config"].__setitem__("windows", h["config"]["windows"][:3]), True))
    # stop ids are only compared, never used as an index (tiny test models keep the real model's ids): either is fine
    out.append(("config.eos_token_ids=[-1]", lambda h: h["config"].__setitem__("eos_token_ids", [-1]), False))
    out.append(("config.bos_token_id=2**40", lambda h: h["config"].__setitem__("bos_token_id", 2**40), False))
    return out


MUTATIONS = mutations() if HEADER else []


@pytest.mark.parametrize("name, edit, must_refuse", MUTATIONS, ids=[m[0] for m in MUTATIONS])
def test_header_mutation(tmp_path, name, edit, must_refuse):
    h = copy.deepcopy(HEADER)
    edit(h)
    p = tmp_path / "m.cbin"
    write_sparse(p, h)
    bad = verdict(load(p, tmp_path), must_refuse)
    assert bad is None, f"{name}: {bad}"


@pytest.mark.parametrize("case", ["len0", "len-1", "len+1", "len2**63", "cut0", "cut7", "cut15", "cut_header",
                                  "cut_blob_start", "cut_last_byte"])
def test_file_level_mutation(tmp_path, case):
    p = tmp_path / "f.cbin"
    n = len(json.dumps(HEADER).encode())
    off = 16 + n
    start = off + (256 - off % 256) % 256
    kw = {"len0": dict(raw_len=0), "len-1": dict(raw_len=n - 1), "len+1": dict(raw_len=n + 1),
          "len2**63": dict(raw_len=2**63), "cut0": dict(cut=0), "cut7": dict(cut=7), "cut15": dict(cut=15),
          "cut_header": dict(cut=16 + n // 2), "cut_blob_start": dict(cut=start), "cut_last_byte": dict(cut=start + BLOB - 1)}[case]
    write_sparse(p, HEADER, **kw)
    assert verdict(load(p, tmp_path), True) is None, case


def test_unmodified_sparse_copy_loads(tmp_path):  # control: the copy itself is well-formed
    p = tmp_path / "ok.cbin"
    write_sparse(p, HEADER)
    r = load(p, tmp_path)
    assert r is not None and r.returncode == 0, r.stderr[-500:] if r else "hang"


def test_random_mutations(tmp_path):
    rng = random.Random(int(os.environ.get("CARTHAGE_FUZZ_SEED", "0")))
    fails = []
    names = list(HEADER["tensors"])
    for i in range(int(os.environ.get("CARTHAGE_FUZZ_CASES", "40"))):
        h = copy.deepcopy(HEADER)
        t = h["tensors"][rng.choice(names)]
        field = rng.choice(["offset", "nbytes", "shape"])
        if field == "shape":
            d = rng.randrange(len(t["shape"]))
            t["shape"][d] = rng.choice([0, -1, t["shape"][d] + rng.choice([-1, 1]), 2**rng.randrange(20, 62)])
        else:
            t[field] = rng.choice([-1, t[field] + rng.choice([-1, 1, 256]), 2**rng.randrange(20, 62)])
        p = tmp_path / f"r{i}.cbin"
        write_sparse(p, h)
        bad = verdict(load(p, tmp_path), True)
        if bad:
            fails.append(f"case {i} {field}: {bad}")
        p.unlink()
    assert fails == []
