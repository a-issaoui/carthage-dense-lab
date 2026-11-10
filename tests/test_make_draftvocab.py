"""N5 G221: tools/make_draftvocab.py, the frequency-ranked draft-vocabulary sidecar of the 7B BPTS engine
(research/n5/plans/2026-11-10_g221_draft_head.md). The ranking is every id of [0, V) by the sum of per-source relative
frequencies, ties by lower id; the file binds the .cbin by its size and the sha256 of its header + index; inputs come
only from the tool's allowlist (canonical name + pinned sha256), never an evaluation stream. CPU only."""
import hashlib
import json
import os
import struct
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import make_draftvocab as mdv  # noqa: E402


def tiny_cbin(path, hlen_pad=b""):
    h = json.dumps({"format": 1, "bpts": {}, "tensors": {}, "pad": hlen_pad.decode()}).encode()
    blob = 16 + len(h)
    blob += (256 - blob % 256) % 256
    data = b"CBIN0001" + struct.pack("<Q", len(h)) + h
    data += b"\0" * (blob - len(data)) + b"\x07" * 512  # the tensor region: not part of the index hash
    path.write_bytes(data)
    return data[:blob]


def test_rank_equal_weight_and_ties_by_lower_id():
    # source a: ids 3 and 1 equal (2 each); source b: id 5 once. Relative: a {1: .5, 3: .5}, b {5: 1.0}
    a = np.array([3, 1, 3, 1], np.int64)
    b = np.array([5], np.int64)
    ids = mdv.rank([a, b], V=8)
    assert ids.dtype == np.int32 and sorted(ids.tolist()) == list(range(8))
    # 5 (1.0) first, then the 1 / 3 tie by lower id, then the unseen ids by id
    assert ids.tolist() == [5, 1, 3, 0, 2, 4, 6, 7]


def test_rank_tie_across_the_cutoff_is_by_id():
    a = np.array([9, 4, 2], np.int64)  # all equal
    assert mdv.rank([a], V=10)[:2].tolist() == [2, 4]


def test_interleave_takes_alternately_and_skips_repeats():
    a = np.array([5, 1, 3, 0, 2, 4], np.int32)
    b = np.arange(6, dtype=np.int32)
    # 5, 0 | 1, (1 again) | 3, 2 | (0), (3) | (2), 4 | (4), (5)
    assert mdv.interleave(a, b).tolist() == [5, 0, 1, 3, 2, 4]
    with pytest.raises(ValueError):
        mdv.interleave(a, np.arange(5, dtype=np.int32))  # not two permutations of the same [0, V)


def test_rank_refuses_out_of_range_ids():
    with pytest.raises(ValueError):
        mdv.rank([np.array([0, 8], np.int64)], V=8)


def test_cbin_index_hashes_header_only(tmp_path):
    p = tmp_path / "m.cbin"
    idx = tiny_cbin(p)
    size, sha, _ = mdv.cbin_index(str(p))
    assert size == p.stat().st_size and sha == hashlib.sha256(idx).hexdigest()
    b = bytearray(p.read_bytes())
    b[-1] ^= 1  # a tensor byte: the index hash is unchanged (the full-file pin covers it)
    p.write_bytes(bytes(b))
    assert mdv.cbin_index(str(p))[1] == sha


def test_cbin_index_refuses_bad_magic(tmp_path):
    p = tmp_path / "x.cbin"
    p.write_bytes(b"NOTACBIN" + b"\0" * 64)
    with pytest.raises(ValueError):
        mdv.cbin_index(str(p))


def test_write_read_roundtrip_and_layout(tmp_path):
    ids = mdv.rank([np.array([2, 2, 7], np.int64)], V=64)
    man = {"inputs": [{"name": "x", "sha256": "0" * 64}], "generator": mdv.GENERATOR}
    p = tmp_path / "v.draftvocab.bin"
    mdv.write(str(p), ids, cbin_size=1234, cbin_index_sha256="ab" * 32, manifest=man)
    r = mdv.read(str(p))
    assert r["version"] == 1 and r["V"] == 64 and r["count"] == 64 and r["cbin_size"] == 1234
    assert r["cbin_index_sha256"] == "ab" * 32 and r["manifest"] == man
    assert r["ids"].tolist() == ids.tolist()
    raw = p.read_bytes()
    assert raw[:8] == mdv.MAGIC
    mlen = struct.unpack_from("<I", raw, 20)[0]
    off = mdv.HEADER + (mlen + 3) // 4 * 4
    assert len(raw) == off + 4 * 64  # exact size: the loader checks it
    assert r["manifest_sha256"] == hashlib.sha256(raw[mdv.HEADER:mdv.HEADER + mlen]).hexdigest()


def test_cbin_index_refuses_missing_tensor_region(tmp_path):
    p = tmp_path / "h.cbin"
    p.write_bytes(tiny_cbin(tmp_path / "full.cbin")[:200])  # the header, cut before the aligned data offset
    with pytest.raises(ValueError):
        mdv.cbin_index(str(p))


def test_read_refuses_partial_ranking(tmp_path):
    p = tmp_path / "v.bin"
    mdv.write(str(p), np.array([3], np.int32), 1, "00" * 32, {"inputs": []})  # count 1, but V must equal count
    raw = bytearray(p.read_bytes())
    struct.pack_into("<I", raw, 12, 64)  # V = 64 with one id: a correctly sized partial ranking
    (tmp_path / "w.bin").write_bytes(bytes(raw))
    with pytest.raises(ValueError):
        mdv.read(str(tmp_path / "w.bin"))


def test_main_refuses_to_overwrite_the_model(tmp_path):
    p = tmp_path / "m.cbin"
    tiny_cbin(p)
    before = p.read_bytes()
    with pytest.raises(ValueError):
        mdv.main([str(p), str(p)])
    assert p.read_bytes() == before


def test_read_refuses_truncated_and_duplicates(tmp_path):
    ids = mdv.rank([np.array([1], np.int64)], V=64)
    p = tmp_path / "v.bin"
    mdv.write(str(p), ids, 1, "00" * 32, {"inputs": []})
    raw = p.read_bytes()
    (tmp_path / "t.bin").write_bytes(raw[:-4])
    with pytest.raises(ValueError):
        mdv.read(str(tmp_path / "t.bin"))
    dup = bytearray(raw)
    dup[-4:] = dup[-8:-4]
    (tmp_path / "d.bin").write_bytes(bytes(dup))
    with pytest.raises(ValueError):
        mdv.read(str(tmp_path / "d.bin"))


def test_allowlist_refuses_unpinned_denied_and_outside(tmp_path, monkeypatch):
    f = tmp_path / "a.txt"
    f.write_text("hello")
    sha = hashlib.sha256(b"hello").hexdigest()
    monkeypatch.setattr(mdv, "ROOTS", (str(tmp_path),))
    assert mdv.check_input(str(f), sha) == b"hello"
    with pytest.raises(ValueError):
        mdv.check_input(str(f), "1" * 64)  # content differs from its pin
    monkeypatch.setattr(mdv, "DENY", {sha: "an evaluation stream"})
    with pytest.raises(ValueError):
        mdv.check_input(str(f), sha)
    monkeypatch.setattr(mdv, "DENY", {})
    monkeypatch.setattr(mdv, "ROOTS", (str(tmp_path / "elsewhere"),))
    with pytest.raises(ValueError):
        mdv.check_input(str(f), sha)  # resolves outside the approved roots


def test_allowlist_names_no_evaluation_stream():
    assert set(mdv.ALLOW) == {"wikitext2-train", "gsm8k-D-outputs-c1", "tokenizer"}
    assert not set(a[1] for a in mdv.ALLOW.values()) & set(mdv.DENY)
    for _, path_sha in mdv.ALLOW.items():
        assert "test" not in os.path.basename(path_sha[0]) and "gsm8k_C" not in path_sha[0]


SIDE = os.path.join(ROOT, "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.draftvocab.bin")
CBIN = os.path.join(ROOT, "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin")


@pytest.mark.skipif(not all(os.path.exists(os.path.join(ROOT, p)) for p, _ in mdv.ALLOW.values())
                    or not os.path.exists(SIDE), reason="the pinned inputs or the sidecar are absent")
def test_pinned_sidecar_regenerates_byte_identical(tmp_path):
    out = tmp_path / "re.bin"
    mdv.main([CBIN, str(out)])
    assert out.read_bytes() == open(SIDE, "rb").read()
