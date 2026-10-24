"""The native engine rejects corrupt files and out-of-range inputs with an error instead of crashing or reading
out of bounds (audit 2026-10-02, results/codex_audit 01#1, #2, #4)."""
import os
import json
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "build", "carthage-native")
MODEL = os.path.join(ROOT, "models", "cbin", "qwen3-0.6b-gptq-had-v8.cbin")
pytestmark = pytest.mark.skipif(not (os.path.exists(EXE) and os.path.exists(MODEL)), reason="needs build + model")


def run(*args, timeout=300):
    return subprocess.run([EXE, *args], capture_output=True, text=True, timeout=timeout,
                          env=dict(os.environ, CARTHAGE_MAX_LEN="512"))


def truncated(tmp_path, nbytes):
    p = tmp_path / f"cut{nbytes}.cbin"
    with open(MODEL, "rb") as f:
        p.write_bytes(f.read(nbytes))
    return str(p)


def header_len():
    with open(MODEL, "rb") as f:
        f.seek(8)
        return int.from_bytes(f.read(8), "little")


def test_truncated_header_rejected(tmp_path):
    r = run("bench", truncated(tmp_path, 16 + header_len() // 2), "16", "4")
    assert r.returncode != 0 and r.returncode > 0, r.returncode  # an error exit, not a signal (SIGBUS / SIGSEGV)
    assert "truncated" in r.stderr


def test_truncated_blob_rejected(tmp_path):
    r = run("bench", truncated(tmp_path, 16 + header_len() + 4096), "16", "4")
    assert r.returncode > 0, r.returncode
    assert "outside the file" in r.stderr


def test_out_of_range_token_rejected(tmp_path):
    items = tmp_path / "items.txt"
    items.write_text("1 2 3 | 4\n1 2 999999999 | 5\n")
    r = run("llscore", MODEL, str(items), str(tmp_path / "out.txt"))
    assert r.returncode > 0, r.returncode
    assert "token id out of range" in r.stderr


def test_semantic_linear_shape_rejected(tmp_path):
    """A tensor can be byte-safe yet overflow a statically sized activation if its declared N is corrupt."""
    bad = tmp_path / "bad-shape.cbin"
    data = bytearray(open(MODEL, "rb").read())
    hlen = int.from_bytes(data[8:16], "little")
    header = json.loads(data[16:16 + hlen])
    name = "layers.0.q"
    linear = header["linears"][name]
    original = linear["n"]
    assert original >= 1000
    # Keep the packed tensors internally consistent so the file passes lin()'s byte-level checks and reaches the
    # independent semantic-buffer check.  Reducing N by four preserves W4's N % 4 contract and leaves only unused
    # bytes in the original aligned blob slots; no following tensor offset needs to move.
    corrupt_n = original - 4
    linear["n"] = corrupt_n
    for suffix in ("qweight", "scales", "offsets"):
        tensor = header["tensors"][f"{name}.{suffix}"]
        tensor["shape"][-1] = corrupt_n
        tensor["nbytes"] = (
            linear["k"] * corrupt_n * linear["bits"] // 8
            if suffix == "qweight"
            else linear["k"] // linear["group"] * corrupt_n * 2
        )
    encoded = json.dumps(header).encode()
    # json.dumps is also what the converter uses; all substituted decimal fields preserve their original lengths.
    assert len(encoded) == hlen
    data[16:16 + hlen] = encoded
    bad.write_bytes(data)
    r = run("bench", str(bad), "16", "4")
    assert r.returncode > 0, r.returncode
    assert "layers.0.q: shape" in r.stderr
