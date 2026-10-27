"""ROADMAP V3: golden .cbin file, payload checksum and the `requires` list (docs/FORMAT.md).

- reader: today's native reader on the committed format-1 file reproduces the recorded llscore lines, greedy tokens
  and logits digest bit-exactly, in each recorded configuration;
- writer: today's writers rebuild the committed file byte for byte (tools/make_golden.py);
- checksum: `carthage-native verify` and tools/cbin_checksum.py agree, and both catch one changed weight byte;
- forward compatibility: an unknown optional header key is ignored; an unknown required feature is refused by name.
GPU: run under the measuring lock.
"""
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import cbin_checksum  # noqa: E402
import make_golden  # noqa: E402

GOLDEN = ROOT / "tests/golden/v1"
FILE = GOLDEN / make_golden.NAME
EXP = json.loads((GOLDEN / "expected.json").read_text())
EXE = ROOT / "build/carthage-native"


def test_committed_file_is_the_recorded_one():
    assert hashlib.sha256(FILE.read_bytes()).hexdigest() == EXP["file_sha256"]


@pytest.mark.parametrize("config", sorted(make_golden.CONFIGS))
def test_reader_reproduces_recorded_outputs(config):
    arch = make_golden.gpu_arch()
    assert arch in EXP["outputs"], f"no golden outputs recorded for {arch}: run tools/make_golden.py --expect"
    with tempfile.TemporaryDirectory() as tmp:
        got = make_golden.reader_outputs(str(GOLDEN), tmp, make_golden.CONFIGS[config])
    assert got == EXP["outputs"][arch][config]


def test_writer_rebuilds_the_committed_bytes(tmp_path):
    out = make_golden.build(str(tmp_path))
    assert Path(out).read_bytes() == FILE.read_bytes(), "a writer changed the format-1 bytes: bump the format or explain"


def native_verify(path):
    return subprocess.run([str(EXE), "verify", str(path)], capture_output=True, text=True, timeout=60)


def test_checksum_matches_and_catches_one_byte(tmp_path):
    assert native_verify(FILE).returncode == 0 and cbin_checksum.verify(str(FILE)) is True
    bad = tmp_path / "bad.cbin"
    shutil.copy(FILE, bad)
    with open(bad, "r+b") as f:  # one bit of the last tensor
        f.seek(-1, 2)
        b = f.read(1)
        f.seek(-1, 2)
        f.write(bytes([b[0] ^ 1]))
    r = native_verify(bad)
    assert r.returncode == 1 and "MISMATCH" in r.stdout
    assert cbin_checksum.verify(str(bad)) is False


def rewrite_header(src, dst, edit):
    """Copy src to dst with an edited header (blob bytes unchanged)."""
    shutil.copy(src, dst)
    with open(dst, "rb") as f:
        header, _, _ = cbin_checksum._layout(f, os.path.getsize(dst))
    edit(header)
    raw = json.dumps(header).encode()
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        _, _, start = cbin_checksum._layout(fi, os.path.getsize(src))
        fo.write(b"CBIN0001" + struct.pack("<Q", len(raw)) + raw + b"\0" * (-(16 + len(raw)) % 256))
        fi.seek(start)
        fo.write(fi.read())


def test_file_without_checksum_is_reported_unverified(tmp_path):
    p = tmp_path / "plain.cbin"
    rewrite_header(FILE, p, lambda h: h.pop("blob_sha256"))
    assert native_verify(p).returncode == 2 and cbin_checksum.verify(str(p)) is None


def test_seal_restores_a_stale_checksum(tmp_path):
    p = tmp_path / "stale.cbin"
    rewrite_header(FILE, p, lambda h: h.__setitem__("blob_sha256", "0" * 64))
    assert native_verify(p).returncode == 1
    cbin_checksum.seal(str(p))
    assert native_verify(p).returncode == 0


def llscore(path, tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    env.update(CARTHAGE_MAX_LEN=str(make_golden.MAX_LEN), CARTHAGE_GATE_DIGEST="1")
    return subprocess.run([str(EXE), "llscore", str(path), str(GOLDEN / "items.txt"), str(tmp_path / "o.txt")],
                          capture_output=True, text=True, timeout=120, env=env)


def test_unknown_optional_key_is_ignored(tmp_path):
    p = tmp_path / "extra.cbin"
    rewrite_header(FILE, p, lambda h: h.__setitem__("x_future_provenance", {"note": "readers ignore this"}))
    r = llscore(p, tmp_path)
    assert r.returncode == 0, r.stderr[-300:]
    cfg = EXP["outputs"][make_golden.gpu_arch()]["default"]["llscore"]
    assert (tmp_path / "o.txt").read_text().splitlines() == cfg


@pytest.mark.parametrize("req, msg", [(["paged_kv"], "unsupported required feature 'paged_kv'"),
                                      ([7], "unsupported required feature (not a string)"),
                                      ("paged_kv", "requires must be a list")])
def test_required_features_are_refused_by_name(tmp_path, req, msg):
    p = tmp_path / "req.cbin"
    rewrite_header(FILE, p, lambda h: h.__setitem__("requires", req))
    r = llscore(p, tmp_path)
    assert r.returncode != 0 and msg in r.stderr, r.stderr[-300:]


def test_empty_requires_list_loads(tmp_path):
    p = tmp_path / "req0.cbin"
    rewrite_header(FILE, p, lambda h: h.__setitem__("requires", []))
    assert llscore(p, tmp_path).returncode == 0


@pytest.mark.parametrize("value", ["ABC", "0" * 63, "G" * 64, "0" * 64 + "0", 12])
def test_malformed_checksum_field_is_refused(tmp_path, value):
    p = tmp_path / "sum.cbin"
    rewrite_header(FILE, p, lambda h: h.__setitem__("blob_sha256", value))
    r = llscore(p, tmp_path)
    assert r.returncode != 0 and "blob_sha256 must be 64 lowercase hex digits" in r.stderr, r.stderr[-300:]


def raw_cbin(path, blob, header: dict | None = None, header_len=None):
    """A minimal file: header JSON (a filler key makes it exactly header_len bytes), aligned blob."""
    header = header or {"format": 1}
    if header_len is not None:
        header["note"] = ""
        header["note"] = "x" * (header_len - len(json.dumps(header)))
    raw = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(b"CBIN0001" + struct.pack("<Q", len(raw)) + raw + b"\0" * (-(16 + len(raw)) % 256) + blob)


@pytest.mark.parametrize("n", [0, 1, 55, 56, 57, 63, 64, 65, 119, 120, 128, 1000, (1 << 16) + 3])
def test_native_sha256_matches_hashlib_at_padding_boundaries(tmp_path, n):
    blob = bytes((i * 131 + 7) % 256 for i in range(n))
    p = tmp_path / "s.cbin"
    raw_cbin(p, blob, {"format": 1, "blob_sha256": hashlib.sha256(blob).hexdigest()})
    r = native_verify(p)
    assert r.returncode == 0 and hashlib.sha256(blob).hexdigest() in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("header_len, moves", [(None, False), (240 - 16, True)])
def test_seal_keeps_blob_and_mode_whether_or_not_the_blob_moves(tmp_path, header_len, moves):
    blob = os.urandom(5000)
    p = tmp_path / "m.cbin"
    raw_cbin(p, blob, header_len=header_len)  # 224 header bytes: adding the field crosses the 256-byte boundary
    os.chmod(p, 0o600)
    start = os.path.getsize(p) - len(blob)
    cbin_checksum.seal(str(p))
    assert (os.path.getsize(p) - len(blob) != start) == moves
    assert p.read_bytes()[-len(blob):] == blob and native_verify(p).returncode == 0
    assert os.stat(p).st_mode & 0o777 == 0o600
    assert [q.name for q in tmp_path.iterdir()] == ["m.cbin"]  # no temporary left behind


@pytest.mark.parametrize("data", [b"", b"CBIN0001", b"CBIN0001\x01\x02", b"XXXX0001" + bytes(8)])
def test_checksum_tool_refuses_truncated_or_foreign_files(tmp_path, data):
    p = tmp_path / "t.cbin"
    p.write_bytes(data)
    with pytest.raises(ValueError):
        cbin_checksum.verify(str(p))
    assert native_verify(p).returncode != 0
