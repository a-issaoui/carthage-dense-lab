"""Test-only helper (not a test): the Gated DeltaNet mixer of the tiny qwen3_5_moe file, three ways, shared by
tests/test_q35_deltanet_in.py (P8a: gates, conv) and tests/test_q35_deltanet.py (P8b: recurrence, gated norm, output).

  native     build/carthage-native dnmix: Engine::dn_mixer, one call per record of a script (carthage_native.cpp)
  KernelRef  the kernel-backed reference: the torch extension's ops over the same kernel sources, composed in Python
  stages     the float reference, any dtype, on the CPU: runtime/engine.py deltanet_mix cut into its stages (the
             tests anchor it to deltanet_mix in fp64), so a stage can be compared on shared inputs

A script is a list of records ("mix", layer, slots, h [n, hidden] fp16) | ("reset", slot); each mix yields a dict of
the stages (STAGES) plus that layer's state S [slots, VH, DK, DV] and conv window win [slots, C, conv - 1]."""
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union, cast

import numpy as np
import torch
import torch.nn.functional as F

import runtime.engine as E
from q35_tiny import Cbin, Tiny
from runtime.qlinear import dequantize_weight

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import convert_q35 as cq  # noqa: E402

EXE = ROOT / "build/carthage-native"
MAX_LEN, SLOTS = 64, 3
# tests/test_q35_layout.py's geometry: DeltaNet, attention, DeltaNet; two key heads under four value heads
TINY = Tiny(hidden=256, heads=4, kv_heads=2, head_dim=64, vocab=96,
            types=("linear_attention", "full_attention", "linear_attention"), experts=4, topk=2, inter=128,
            key_heads=2, value_heads=4, key_dim=32, value_dim=64, conv=4)
DN_LAYERS = [i for i, t in enumerate(TINY.types) if t == "linear_attention"]
HALF, FLOAT = ("y", "pre", "z", "o"), ("beta", "decay", "c", "out")
STAGES = HALF + FLOAT  # the order dnmix writes them in

Record = Union[Tuple[str, int, List[int], torch.Tensor], Tuple[str, int]]
Out = Dict[str, torch.Tensor]


def fixture_tolerance() -> Dict[str, float]:
    """fp32 against fp64 on this family's tiny model [measured, tests/fixtures/q35_model/tolerance.json: 2 x the
    largest difference over 64 runs, relative to the reference's largest |element|]: the mixer's stream and its state."""
    s = json.loads((ROOT / "tests/fixtures/q35_model/tolerance.json").read_text())["summary"]
    return {"stream": max(layer["mix_rel"]["tolerance"] for layer in s["per_layer"]),
            "state": max(s["dn_S_rel"]["tolerance"], s["dn_conv_rel"]["tolerance"])}


def rel_err(got: torch.Tensor, ref: torch.Tensor) -> float:
    """The fixtures' measure: the largest difference over the reference's largest |element|."""
    return float((got.double() - ref.double()).abs().max() / ref.double().abs().max())


def build(d: Path, tiny: Tiny = TINY) -> Path:
    tiny.write_checkpoint(d / "ckpt")
    cq.convert(str(d / "ckpt"), str(d / "tiny.cbin"), max_len=MAX_LEN, threads=1)
    return d / "tiny.cbin"


@dataclasses.dataclass(frozen=True)
class Geo:
    """The mixer's sizes under runtime/engine.py ModelConfig's names (deltanet_mix reads these and eps)."""
    hidden: int
    dn_key_heads: int
    dn_value_heads: int
    dn_key_dim: int
    dn_value_dim: int
    dn_conv: int
    eps: float
    hadamard: bool

    @property
    def z(self) -> int:
        return self.dn_value_heads * self.dn_value_dim

    @property
    def qkv(self) -> int:
        return 2 * self.dn_key_heads * self.dn_key_dim + self.z

    @classmethod
    def of(cls, c: Cbin) -> "Geo":
        g = c.config
        return cls(g["hidden"], g["dn_key_heads"], g["dn_value_heads"], g["dn_key_dim"], g["dn_value_dim"], g["dn_conv"],
                   float(g["eps"]), bool(g.get("hadamard", False)))

    def empty_state(self, dtype: torch.dtype, slots: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
        return (torch.zeros(slots, self.dn_value_heads, self.dn_key_dim, self.dn_value_dim, dtype=dtype),
                torch.zeros(slots, self.qkv, self.dn_conv - 1, dtype=dtype))


def float_weights(c: Cbin, li: int, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
    """deltanet_mix's P for layer li from the file: the quantised matrices dequantised [N, K], the fp32 rows as stored."""
    p = f"layers.{li}.dn_"
    lin = lambda n: dequantize_weight(*c.linear(p + n)).T.contiguous().to(dtype)  # noqa: E731
    P = {"qkv": lin("qkv"), "z": lin("z"), "out": lin("out")}
    P.update({n: c.get(p + n).to(dtype) for n in ("a", "b", "A_log", "dt_bias", "conv", "norm")})
    return P


# ---- the float reference, stage by stage (runtime/engine.py deltanet_mix's expressions) ------------------------------
def gates(P: Dict[str, torch.Tensor], h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    beta = torch.sigmoid(h @ P["b"].T)
    return beta, (-P["A_log"].exp() * F.softplus(h @ P["a"].T + P["dt_bias"])).exp()


def conv_qkv(P: Dict[str, torch.Tensor], pre: torch.Tensor, win: torch.Tensor, g: Geo) -> torch.Tensor:
    """pre [n, C] -> q | k | v [n, C] after the conv, SiLU and the key heads' L2 norm (q also / sqrt(DK)); win
    [C, conv - 1] is updated in place."""
    n, kd = pre.shape[0], g.dn_key_heads * g.dn_key_dim
    w = torch.cat([win, pre.T], 1)
    win.copy_(w[:, n:])
    x = F.silu((w.unfold(1, g.dn_conv, 1) * P["conv"][:, None, :]).sum(-1)).T

    def l2(t: torch.Tensor) -> torch.Tensor:
        t = t.reshape(n, g.dn_key_heads, g.dn_key_dim)
        return (t * torch.rsqrt((t * t).sum(-1, keepdim=True) + E.DELTANET_L2_EPS)).reshape(n, kd)
    return torch.cat([l2(x[:, :kd]) * g.dn_key_dim ** -0.5, l2(x[:, kd:2 * kd]), x[:, 2 * kd:]], 1)


def step(c: torch.Tensor, beta: torch.Tensor, decay: torch.Tensor, S: torch.Tensor, g: Geo) -> torch.Tensor:
    """c [n, C] (conv_qkv's output), the gates [n, VH]; S [VH, DK, DV] updated in place -> S^T q per token [n, VH DV]."""
    n, KH, VH, DK, DV = c.shape[0], g.dn_key_heads, g.dn_value_heads, g.dn_key_dim, g.dn_value_dim
    q = c[:, :KH * DK].reshape(n, KH, DK).repeat_interleave(VH // KH, dim=1)
    k = c[:, KH * DK:2 * KH * DK].reshape(n, KH, DK).repeat_interleave(VH // KH, dim=1)
    v = c[:, 2 * KH * DK:].reshape(n, VH, DV)
    out = []
    for t in range(n):
        S.mul_(decay[t][:, None, None])
        delta = (v[t] - torch.einsum("hkv,hk->hv", S, k[t])) * beta[t][:, None]
        S.add_(k[t][:, :, None] * delta[:, None, :])
        out.append(torch.einsum("hkv,hk->hv", S, q[t]))
    return torch.stack(out).reshape(n, VH * DV)


def gated_norm(P: Dict[str, torch.Tensor], out: torch.Tensor, z: torch.Tensor, g: Geo) -> torch.Tensor:
    n = out.shape[0]
    o = E.rms_norm_ref(out.reshape(n, g.dn_value_heads, g.dn_value_dim), P["norm"], g.eps)
    return (o * F.silu(z.reshape(n, g.dn_value_heads, g.dn_value_dim))).reshape(n, g.z)


def stages(P: Dict[str, torch.Tensor], h: torch.Tensor, S: torch.Tensor, win: torch.Tensor, g: Geo) -> Out:
    """The whole mixer in h.dtype on one slot's rows: every stage under dnmix's names; S and win updated in place."""
    pre, z = h @ P["qkv"].T, h @ P["z"].T
    beta, decay = gates(P, h)
    c = conv_qkv(P, pre, win, g)
    out = step(c, beta, decay, S, g)
    o = gated_norm(P, out, z, g)
    return {"y": o @ P["out"].T, "pre": pre, "z": z, "o": o, "beta": beta, "decay": decay, "c": c, "out": out}


def oracle_mix(P: Dict[str, torch.Tensor], h: torch.Tensor, S: torch.Tensor, win: torch.Tensor, g: Geo) -> torch.Tensor:
    """runtime/engine.py deltanet_mix itself (it reads the sizes and eps of its config only)."""
    return E.deltanet_mix(P, h, S, win, cast(E.ModelConfig, g))


# ---- the native runtime ----------------------------------------------------------------------------------------------
def dnmix(model: Path, tmp: Path, slots: int, rows: int) -> subprocess.CompletedProcess:
    """build/carthage-native dnmix on tmp / script.bin, for an engine whose largest pass is `rows` rows."""
    assert EXE.is_file(), "native build missing (make native)"
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    env["CARTHAGE_Q35_LAYOUT"] = "1"
    return subprocess.run([str(EXE), "dnmix", str(model), str(slots), str(MAX_LEN), str(rows), str(tmp / "script.bin"),
                           str(tmp / "out.bin")], capture_output=True, text=True, timeout=600, env=env)


def load_refusal(model: Path, tmp: Path) -> str:
    """The message the engine refuses the model with at load (an empty script: nothing is launched)."""
    (tmp / "script.bin").write_bytes(b"")
    p = dnmix(model, tmp, 1, 16)
    assert p.returncode != 0, "the engine loaded the model"
    return p.stderr


def native(model: Path, script: Sequence[Record], tmp: Path, slots: int = SLOTS, rows: int = 16) -> List[Out]:
    """One dnmix run over the script: a dict per mix record. rows = the engine's largest pass."""
    g = Geo.of(Cbin(model))
    blob, shapes = bytearray(), []
    for r in script:
        if r[0] == "reset":
            blob += np.array([2, r[1]], dtype=np.int32).tobytes()
            continue
        _, li, sl, h = cast(Tuple[str, int, List[int], torch.Tensor], r)
        assert h.dtype == torch.float16 and tuple(h.shape) == (len(sl), g.hidden)
        blob += np.array([1, li, len(sl), *sl], dtype=np.int32).tobytes() + h.contiguous().numpy().tobytes()
        shapes.append(len(sl))
    (tmp / "script.bin").write_bytes(bytes(blob))
    p = dnmix(model, tmp, slots, rows)
    assert p.returncode == 0, p.stdout[-1000:] + p.stderr[-2000:]
    raw, at, outs = (tmp / "out.bin").read_bytes(), 0, []
    widths = {"y": g.hidden, "pre": g.qkv, "z": g.z, "o": g.z, "beta": g.dn_value_heads, "decay": g.dn_value_heads,
              "c": g.qkv, "out": g.z}

    def take(shape: Tuple[int, ...], dtype: type) -> torch.Tensor:
        nonlocal at
        n = int(np.prod(shape)) * np.dtype(dtype).itemsize
        t = torch.from_numpy(np.frombuffer(raw[at:at + n], dtype=dtype).reshape(shape).copy())
        at += n
        return t
    for n in shapes:
        o = {s: take((n, widths[s]), np.float16 if s in HALF else np.float32) for s in STAGES}
        o["S"] = take((slots, g.dn_value_heads, g.dn_key_dim, g.dn_value_dim), np.float32)
        o["win"] = take((slots, g.qkv, g.dn_conv - 1), np.float32)
        outs.append(o)
    assert at == len(raw), f"dnmix wrote {len(raw)} bytes, {at} expected"
    return outs


# ---- the kernel-backed reference -------------------------------------------------------------------------------------
class KernelRef:
    """The mixer composed from the extension's ops (the kernels the native runtime launches), with its own state.
    layers: the file's DeltaNet layers (default: the tiny model's); cbin: the file already read (the real model's
    mapped one, tests/q35_model_ref.py)."""

    def __init__(self, model: Path, slots: int = SLOTS, layers: Optional[Sequence[int]] = None,
                 cbin: Optional[Cbin] = None):
        import carthage_qlinear as ext
        self.ext, self.c, self.slots = ext, cbin or Cbin(model), slots
        self.layers = list(DN_LAYERS if layers is None else layers)
        self.g = Geo.of(self.c)
        dev = lambda t: None if t is None else t.cuda()  # noqa: E731
        self.lin = {(li, n): tuple(dev(t) if isinstance(t, torch.Tensor) else t for t in self.c.linear(f"layers.{li}.dn_{n}"))
                    for li in self.layers for n in ("qkv", "z", "out")}
        self.row = {(li, n): self.c.get(f"layers.{li}.dn_{n}").cuda().contiguous()
                    for li in self.layers for n in ("a", "b", "A_log", "dt_bias", "conv", "norm")}
        self.S, self.win = {}, {}
        for li in self.layers:
            self.S[li], self.win[li] = (t.cuda() for t in self.g.empty_state(torch.float32, slots))

    def _gemv(self, q: Tuple[torch.Tensor, ...], li: int, name: str) -> torch.Tensor:
        qw, sc, off, bits, group = self.lin[(li, name)]
        return self.ext.qlinear_q(*q, qw, sc, off, None, bits, group)

    def reset(self, slot: int) -> None:
        for li in self.layers:
            self.S[li][slot].zero_()
            self.win[li][slot].zero_()

    def mix(self, li: int, slots: List[int], h: torch.Tensor, pos: Optional[int] = None) -> Out:
        """pos: the rows are one slot at positions pos, pos + 1, .. and the step takes the engine's selection
        (a contiguous pass: the chunked kernel from dn_chunk_rows rows, N5 G614 b); None: the serial step, as
        dnmix (Engine::dn_debug stages no positions)."""
        ext, g = self.ext, self.g
        hd, sl = h.cuda().contiguous(), torch.tensor(slots, dtype=torch.int64, device="cuda")
        q = ext.quantize_per_token(hd, g.hadamard)
        pre, z = self._gemv(q, li, "qkv"), self._gemv(q, li, "z")
        beta, decay = ext.dn_gates(hd, *(self.row[(li, n)] for n in ("a", "b", "A_log", "dt_bias")))
        c = ext.dn_conv(pre, self.row[(li, "conv")], self.win[li], sl, g.dn_key_heads, g.dn_key_dim, g.dn_value_heads,
                        g.dn_value_dim)
        out = ext.dn_step(c, beta, decay, self.S[li], sl, g.dn_key_heads, -1 if pos is None else pos)
        o = ext.dn_gated_norm(out, z, self.row[(li, "norm")], g.eps)
        y = self._gemv(ext.quantize_per_token(o, g.hadamard), li, "out")
        res = {"y": y, "pre": pre, "z": z, "o": o, "beta": beta, "decay": decay, "c": c, "out": out,
               "S": self.S[li].clone(), "win": self.win[li].clone()}
        return {k: v.cpu() for k, v in res.items()}

    def run(self, script: Sequence[Record]) -> List[Out]:
        for slot in range(self.slots):  # a script starts on new slots, as a dnmix process does
            self.reset(slot)
        outs = []
        for r in script:
            if r[0] == "reset":
                self.reset(r[1])
            else:
                _, li, sl, h = cast(Tuple[str, int, List[int], torch.Tensor], r)
                outs.append(self.mix(li, sl, h))
        return outs


def rows(n: int, seed: int) -> torch.Tensor:
    """n normed-looking input rows [n, hidden] fp16, seeded."""
    return torch.randn(n, TINY.hidden, generator=torch.Generator().manual_seed(seed)).half()


def chunks(li: int, slot: int, h: torch.Tensor, sizes: Sequence[int]) -> List[Record]:
    """h's rows to one slot, in calls of the given sizes."""
    assert sum(sizes) == h.shape[0]
    out: List[Record] = []
    at = 0
    for n in sizes:
        out.append(("mix", li, [slot] * n, h[at:at + n]))
        at += n
    return out


def equal_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.numpy().tobytes() == b.numpy().tobytes()
