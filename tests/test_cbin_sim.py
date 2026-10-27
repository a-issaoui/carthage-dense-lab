"""tools/cbin_sim.py pieces that need no GPU or HF checkpoint: items parsing, the activation quantiser, the reader."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import cbin_sim as cs  # noqa: E402

GOLDEN = ROOT / "tests/golden/v1/qwen3-tiny.cbin"


def test_items_parse_and_refuse_empty_parts():
    assert cs.read_items("1 2 3 | 4 5\n7 | 8\n") == [([1, 2, 3], [4, 5]), ([7], [8])]
    for bad in ("| 1 2\n", "1 2 |\n", ""):
        with pytest.raises(SystemExit):
            cs.read_items(bad)


def test_act_q_is_per_64_symmetric_int8_on_fp16_input():
    x = torch.linspace(-3, 5, 128).view(1, 128)
    y = cs.act_q(x)
    for g in range(2):
        xg = x[0, 64 * g:64 * (g + 1)].half().float()
        s = xg.abs().max() / 127
        assert torch.equal(y[0, 64 * g:64 * (g + 1)], torch.clamp(torch.round(xg / s), -127, 127) * s)
    assert torch.equal(cs.act_q(torch.zeros(1, 64)), torch.zeros(1, 64))  # amax 0: no division by zero


def test_reader_dequantises_the_golden_linears_to_their_header_shapes():
    cb = cs.Cbin(GOLDEN)
    for name, L in cb.h["linears"].items():
        if L["bits"] not in (4, 8):  # the golden head is W6: refused by name, never read as W8 bytes
            with pytest.raises(ValueError, match="not a W4 / W8 layout"):
                cb.weight(name)
            continue
        w = cb.weight(name)
        assert w.shape == (L["n"], L["k"]) and torch.isfinite(w).all(), name


def test_reader_refuses_a_non_cbin(tmp_path):
    p = tmp_path / "x.cbin"
    p.write_bytes(b"NOTACBIN" + bytes(16))
    with pytest.raises(SystemExit, match="not a .cbin"):
        cs.Cbin(p)
