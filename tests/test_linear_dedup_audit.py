import json
import struct
from pathlib import Path

from tools.audit_linear_dedup import ALIGN, audit


def _write_cbin(path: Path, payloads: dict[str, bytes], linears: dict) -> None:
    tensors = {}
    offset = 0
    for name, payload in payloads.items():
        tensors[name] = {"offset": offset, "nbytes": len(payload), "dtype": "u8", "shape": [len(payload)]}
        offset += (len(payload) + ALIGN - 1) // ALIGN * ALIGN
    header = {"config": {"model_type": "test", "layers": 2}, "linears": linears, "tensors": tensors}
    raw = json.dumps(header).encode()
    blob0 = (16 + len(raw) + ALIGN - 1) // ALIGN * ALIGN
    data = bytearray(blob0 + offset)
    data[:8] = b"CBIN0001"
    data[8:16] = struct.pack("<Q", len(raw))
    data[16:16 + len(raw)] = raw
    for name, payload in payloads.items():
        begin = blob0 + tensors[name]["offset"]
        data[begin:begin + len(payload)] = payload
    path.write_bytes(data)


def _meta(group=64):
    return {"bits": 4, "group": group, "n": 64, "k": 64, "has_offsets": True, "has_bias": False}


def test_exact_duplicate_detected(tmp_path):
    path = tmp_path / "same.cbin"
    payloads = {}
    for layer in ("layers.0.q", "layers.1.q"):
        payloads[f"{layer}.qweight"] = b"Q" * 32
        payloads[f"{layer}.scales"] = b"S" * 8
        payloads[f"{layer}.offsets"] = b"O" * 8
    _write_cbin(path, payloads, {"layers.0.q": _meta(), "layers.1.q": _meta()})
    result = audit(path)
    assert result["errors"] == []
    assert result["exact_duplicate_linear_count"] == 1
    assert result["potential_saved_bytes"] == 48
    assert result["potential_saved_fraction"] == 0.5


def test_metadata_or_payload_difference_prevents_alias(tmp_path):
    path = tmp_path / "different.cbin"
    payloads = {
        "layers.0.q.qweight": b"A" * 32,
        "layers.0.q.scales": b"S" * 8,
        "layers.0.q.offsets": b"O" * 8,
        "layers.1.q.qweight": b"B" * 32,
        "layers.1.q.scales": b"S" * 8,
        "layers.1.q.offsets": b"O" * 8,
    }
    _write_cbin(path, payloads, {"layers.0.q": _meta(), "layers.1.q": _meta()})
    result = audit(path)
    assert result["errors"] == []
    assert result["exact_duplicate_linear_count"] == 0
    assert result["potential_saved_bytes"] == 0


def test_bad_magic_is_rejected(tmp_path):
    path = tmp_path / "bad.cbin"
    path.write_bytes(b"not a cbin")
    try:
        audit(path)
    except ValueError as exc:
        assert "magic" in str(exc)
    else:
        raise AssertionError("bad magic was accepted")


def test_missing_required_component_is_reported(tmp_path):
    path = tmp_path / "missing.cbin"
    _write_cbin(path, {"layers.0.q.qweight": b"Q" * 32}, {"layers.0.q": _meta()})
    result = audit(path)
    assert result["exact_duplicate_linear_count"] == 0
    assert len(result["errors"]) == 1
    assert "missing required components" in result["errors"][0]
