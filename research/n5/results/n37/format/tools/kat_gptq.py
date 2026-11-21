"""GPTQ for KAT's dense linears (N5 G742): the Gram files calib.py --gram writes, and scripts/gptq_v2.gptq applied
to one matrix, returned as the fp32 weight the kernel computes with (same stored format: W4 scale and offset per
group, W8 symmetric). Method letters after "g": "m" the MSE group range, "a" act-order with static groups."""
import sys
from pathlib import Path
from typing import Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "scripts"))
from gptq_v2 import gptq  # noqa: E402

# a linear whose input is another's: (suffix, the suffix its Gram is stored under)
GRAM_ALIAS = (("linear_attn.in_proj_z.weight", "linear_attn.in_proj_qkv.weight"),
              ("self_attn.k_proj.weight", "self_attn.q_proj.weight"), ("self_attn.v_proj.weight", "self_attn.q_proj.weight"),
              ("shared_expert.up_proj.weight", "shared_expert.gate_proj.weight"))


def gram_key(name: str) -> str:
    """The key a dense linear's Gram is stored under (its own name, or the linear it shares its input with)."""
    for a, b in GRAM_ALIAS:
        if name.endswith(a):
            return name[:-len(a)] + b
    return name


class Grams:
    """calib.py --gram's directory; one layer's file is held at a time."""

    def __init__(self, path: str) -> None:
        self.dir = Path(path)
        self._file: Optional[str] = None
        self._d: dict = {}

    def get(self, name: str, k: int) -> torch.Tensor:
        """X^T X [k, k] fp32 (a fresh copy) of the input of the linear `name` (model.layers.L.<...>.weight, lm_head.weight)."""
        fname = "head.pt" if name == "lm_head.weight" else f"layer_{int(name.split('.')[2])}.pt"
        if fname != self._file:
            self._d = torch.load(self.dir / fname, weights_only=True)
            self._file = fname
        key = gram_key(name)
        if key not in self._d["gram"] or self._d["n"][key] == 0:
            raise ValueError(f"gram: no rows for {name}")
        H = self._d["gram"][key]
        if H.shape != (k, k):
            raise ValueError(f"gram: {name}: {tuple(H.shape)} for {k} inputs")
        return H.clone()


def parse_method(method: str, bits: int) -> Tuple[str, float]:
    """"gam:0.1" -> ("gam", 0.1): the letters and the damping (of the mean diagonal, default 0.01); refuses the rest."""
    method, _, d = method.partition(":")
    damp = float(d) if d else 0.01
    if not method.startswith("g") or set(method[1:]) - set("ma") or not 0 < damp <= 1:
        raise ValueError(f"gptq method {method!r} damp {d!r}")
    if bits == 8 and "m" in method:
        raise ValueError("W8 is symmetric: no MSE range")
    return method, damp


@torch.no_grad()
def gptq_codes(W: torch.Tensor, H: torch.Tensor, bits: int, group: int, method: str = "g", name: str = ""
               ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """W [N, K], H [K, K] (consumed) -> GPTQ's (codes [N, K], scales [K / group, N] fp16, offsets likewise or None for
    W8): what tools/convert_q35.py stores and gptq_qdq dequantises."""
    method, damp = parse_method(method, bits)
    return gptq(W.float(), H, group, bits, act_order="a" in method, mse="m" in method, block=max(128, group),
                damp=damp, name=name, sym=bits == 8)


@torch.no_grad()
def gptq_qdq(W: torch.Tensor, H: torch.Tensor, bits: int, group: int, method: str = "g", name: str = ""
             ) -> torch.Tensor:
    """W [N, K], H [K, K] (consumed) -> the dequantised fp32 [N, K] of GPTQ's codes in the kernel's format."""
    q, sc, off = gptq_codes(W, H, bits, group, method, name)
    s = sc.float().t().repeat_interleave(group, 1)
    out = q.float() * s
    if off is not None:
        out += off.float().t().repeat_interleave(group, 1)
    return out
