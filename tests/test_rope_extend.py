"""N1: tools/rope_extend.py, which extends a .cbin's stored RoPE table for the 7B and the dense engine
(CARTHAGE_ROPE_TABLE). The extension is written only up to the model's native length (max_position_embeddings, from
the header's raw config, its source directory or CONFIG_DIR), with the model's own rope_scaling, and only if it
reproduces every stored row bit for bit. MLA and a second (local) table are refused. CPU only: the tool runs with no
GPU visible."""
import json
import os
import struct
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime.engine import rope_frequencies  # noqa: E402

D, N0, THETA = 8, 16, 10000.0


def table(rows, theta=THETA, scaling=None):
    inv, _ = rope_frequencies({}, D, theta, scaling, rows, "cpu")
    emb = torch.cat([torch.outer(torch.arange(rows).float(), inv)] * 2, -1)
    return emb.cos().half().numpy(), emb.sin().half().numpy()


def cbin(tmp_path, cfg=None, raw=None, source=None, native=64, scaling=None, extra_tensors=None):
    """A minimal CBIN0001 file holding only rope_cos / rope_sin (the default formula, N0 rows) and a config."""
    src = tmp_path / "hf"
    src.mkdir(exist_ok=True)
    (src / "config.json").write_text(json.dumps({"max_position_embeddings": native, "rope_scaling": scaling}))
    c, s = table(N0)
    config = {"head_dim": D, "rope_theta": THETA, **(cfg or {})}
    if raw is not None:
        config["raw"] = raw
    h = {"format": 1, "source": str(src) if source is None else source, "config": config,
         "tensors": {"rope_cos": {"offset": 0, "nbytes": c.nbytes, "dtype": "f16", "shape": [N0, D]},
                     "rope_sin": {"offset": 256, "nbytes": s.nbytes, "dtype": "f16", "shape": [N0, D]},
                     **(extra_tensors or {})}}
    head = json.dumps(h).encode()
    pad = (256 - (16 + len(head)) % 256) % 256
    path = tmp_path / "m.cbin"
    path.write_bytes(b"CBIN0001" + struct.pack("<Q", len(head)) + head + b"\0" * pad + c.tobytes() +
                     b"\0" * (256 - c.nbytes) + s.tobytes())
    return path


def extend(path, rows, out, *extra, env_extra=None):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", **(env_extra or {})}
    return subprocess.run([sys.executable, os.path.join(ROOT, "tools/rope_extend.py"), str(path), str(rows), str(out),
                           *map(str, extra)], capture_output=True, text=True, env=env)


def test_extends_to_the_native_length(tmp_path):
    out = tmp_path / "r.bin"
    r = extend(cbin(tmp_path), 64, out)
    assert r.returncode == 0, r.stderr
    b = out.read_bytes()
    assert b[:8] == b"ROPEX001" and struct.unpack("<QQQ", b[8:32]) == (64, D, N0)
    c = np.frombuffer(b[32:32 + 64 * D * 2], np.float16).reshape(64, D)
    s = np.frombuffer(b[32 + 64 * D * 2:], np.float16).reshape(64, D)
    want_c, want_s = table(64)
    assert np.array_equal(c.view(np.uint16), want_c.view(np.uint16))
    assert np.array_equal(s.view(np.uint16), want_s.view(np.uint16))


def test_refused_beyond_the_native_length(tmp_path):
    r = extend(cbin(tmp_path), 65, tmp_path / "r.bin")
    assert r.returncode != 0 and "native length 64" in r.stderr
    assert not (tmp_path / "r.bin").exists()


def test_the_models_scaling_is_used_and_must_reproduce_the_stored_rows(tmp_path):
    # the stored rows are the default formula; a config declaring linear scaling does not reproduce them
    r = extend(cbin(tmp_path, scaling={"rope_type": "linear", "factor": 2.0}), 32, tmp_path / "r.bin")
    assert r.returncode != 0 and "no device reproduces" in r.stderr


@pytest.mark.parametrize("cfg", [{"local_rope_theta": 10000.0}, {"kv_lora_rank": 64}])
def test_mla_and_local_tables_are_refused(tmp_path, cfg):
    r = extend(cbin(tmp_path, cfg=cfg), 32, tmp_path / "r.bin")
    assert r.returncode != 0 and "not supported" in r.stderr


def test_config_from_raw_source_or_argument(tmp_path):
    # the 7B's header carries the raw config.json; it wins over the source directory
    r = extend(cbin(tmp_path, raw={"max_position_embeddings": 24, "rope_scaling": None}), 32, tmp_path / "r.bin")
    assert r.returncode != 0 and "native length 24" in r.stderr
    # no resolvable source: refused unless CONFIG_DIR is given
    path = cbin(tmp_path, source="no/such-model")
    r = extend(path, 32, tmp_path / "r.bin")
    assert r.returncode != 0 and "cannot find the model's config.json" in r.stderr
    r = extend(path, 32, tmp_path / "r.bin", tmp_path / "hf")
    assert r.returncode == 0, r.stderr


def test_local_tables_refused_even_without_their_config_key(tmp_path):
    t = {"offset": 0, "nbytes": N0 * D * 2, "dtype": "f16", "shape": [N0, D]}
    r = extend(cbin(tmp_path, extra_tensors={"rope_cos_local": t, "rope_sin_local": t}), 32, tmp_path / "r.bin")
    assert r.returncode != 0 and "not supported" in r.stderr


def _snapshot(hub, name, native):
    d = hub / "snapshots" / name
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"max_position_embeddings": native, "rope_scaling": None}))


def test_hf_cache_uses_refs_main_and_refuses_ambiguity(tmp_path):
    cache = tmp_path / "hub"
    hub = cache / "models--org--m"
    _snapshot(hub, "aaa", 64)   # the current snapshot: native 64
    _snapshot(hub, "zzz", 128)  # a stale one that sorts last, with a larger native length
    path = cbin(tmp_path, source="org/m")
    env = {"HF_HUB_CACHE": str(cache)}
    r = extend(path, 96, tmp_path / "r.bin", env_extra=env)
    assert r.returncode != 0 and "no refs/main" in r.stderr  # two snapshots, no ref: ambiguous
    (hub / "refs").mkdir()
    (hub / "refs" / "main").write_text("aaa\n")
    r = extend(path, 96, tmp_path / "r.bin", env_extra=env)
    assert r.returncode != 0 and "native length 64" in r.stderr  # refs/main wins over the stale snapshot
    assert extend(path, 64, tmp_path / "r.bin", env_extra=env).returncode == 0
