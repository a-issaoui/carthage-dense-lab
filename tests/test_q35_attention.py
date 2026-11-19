"""N35 stage 4, package P7 (research/n5/plans/2026-11-17_kat_stage4_native_decode.md): the gated attention mixer of a
qwen3_5_moe attention layer in the native engine (Engine::gated_attention, native/engine_forward.cu).

The mixer is driven one layer at a time, on rows the test chooses (the whole pass: tests/test_native_q35_tiny.py):
`build/carthage-native attnlayer MODEL SLOTS MAX_LEN CASE OUT` (carthage_native.cpp attnlayer(), through
Engine::debug_attention) runs the calls of a case file on one engine and writes, per call, the gated attention, O's
output and the stream after the residual add.

Level A (bytes): the native rows equal runtime/q35_attn_ref.py, the same kernels through the torch extension; a pass
of 16 rows, a pass of 20 (PA1; PA2 at head dim 256, G614 a) and the same rows one at a time agree; neither PA1 off
nor every head-dim-128 knob on moves a byte; at head dim 256 CARTHAGE_PA2=0 takes PA1 again and parts only on the
rows of the pass above 16 rows, within the kernel test's bound (native/test_prefill_flash.cu). Level B (precision, per layer on shared inputs): the native stream against FloatOracle over the same
file. Fails, not skips, without the native build or the extension. GPU: run under the measuring lock."""
import importlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import pytest
import torch

from q35_tiny import Cbin, Tiny, file_oracle

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "tools"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import convert_q35 as cq  # noqa: E402
import make_q35_fixtures as fx  # noqa: E402

EXE = ROOT / "build/carthage-native"
MAX_LEN, SLOTS = fx.MAX_LEN, 2
# the committed fixture's geometry (head dim 256, 64 rotated, 4 heads over 2 KV heads, attention at layers 3 and 7);
# head dim 128, where the shipped families' fused launches live; and the real model's 16 heads over 2 KV heads
MODELS: Dict[str, Tiny] = {
    "fixture": fx.FIXTURE,
    "d128": Tiny(hidden=256, heads=4, kv_heads=2, head_dim=128, vocab=96,
                 types=("linear_attention", "full_attention", "linear_attention"), experts=4, topk=2, inter=128,
                 key_heads=2, value_heads=4, key_dim=32, value_dim=64, conv=4),
    "wide": Tiny(hidden=256, heads=16, kv_heads=2, head_dim=256, vocab=96,
                 types=("linear_attention", "full_attention"), experts=4, topk=2, inter=128,
                 key_heads=2, value_heads=4, key_dim=32, value_dim=64, conv=4, seed=36),
}
# (slot, first position, rows): a 16-row pass (the decode kernel's largest), a 20-row pass over it (PA1), and on the
# other slot single rows around a short pass
BATCHED: Tuple[Tuple[int, int, int], ...] = ((0, 0, 16), (0, 16, 20), (1, 0, 1), (1, 1, 3), (1, 4, 1))
SINGLE = tuple((slot, start + i, 1) for slot, start, n in BATCHED for i in range(n))
# every switch of a head-dim-128 launch that fuses attention with something the gate sits between, set on
GEMV_ROWS = 16  # kernels/carthage_qlinear.cu GEMV_MAXM: a pass of more rows takes the GEMM
# The GEMM against the row-wise kernels: the same products summed in another order, then one fp16 rounding per linear.
# Two linears and the fp16 products of the attention sit between the input and each output: four fp16 steps of 2^-11
# relative to the row's largest value is the stated bound [calc]; measured on the fixture 1.2e-4 absolute at most.
REASSOCIATION_REL = 4 * 2.0 ** -11
# G614 (a): PA2 against PA1 on the same q, K and V, per gated attention element: each within 4e-3 of the fp64
# attention (native/test_prefill_flash.cu, the bound both kernels meet), so at most 8e-3 apart, and the gate
# (sigmoid <= 1) only shrinks it [calc].
PA2_ATT_ABS = 2 * 4e-3
D128_KNOBS = {k: "1" for k in ("CARTHAGE_AS1", "CARTHAGE_DT1", "CARTHAGE_DT1F", "CARTHAGE_PA2", "CARTHAGE_ATT_QFUSE",
                               "CARTHAGE_O_RESFUSE", "CARTHAGE_O19", "CARTHAGE_X5_VATT", "CARTHAGE_FUSE_NQ",
                               "CARTHAGE_NQ1")}
# Level B, fixed before the run, in the precision study's own quantity for a mixer: the Frobenius error of the stream
# after the mixer over the branch (the oracle's output minus the shared input). The study's attention rows under the
# engine's convention (INT8 into every quantised linear, fp16 stream), 64 runs of this tiny model
# (research/n5/results/n35/precision/q35_precision_tiny.json local / a / per_layer 3 and 7) [measured]: medians 1.16e-2
# and 1.11e-2, the largest run 1.243e-2. The bound is that largest run times 1.25: the study emulates the convention in
# torch, without the kernels' summation order, and one prompt here may sit outside its 64 runs. Prediction [calc]: the
# native layer lands at the study's rows, 1.1e-2 to 1.2e-2. A reference with no rotary, or with half the rotated
# width, must fail the bound (the test's own mutation check).
LEVEL_B_STUDY_MAX = 1.243e-2
LEVEL_B_REL = 1.25 * LEVEL_B_STUDY_MAX
Rows = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
Tables = Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]


def attention_layers(g: Tiny) -> List[int]:
    return [i for i, t in enumerate(g.types) if t == "full_attention"]


def stream_rows(g: Tiny, calls: Sequence[Tuple[int, int, int]], seed: int = 7) -> Dict[Tuple[int, int], torch.Tensor]:
    """One fp16 row per (slot, position) the calls touch: the same row whatever pass it arrives in."""
    gen = torch.Generator().manual_seed(seed)
    return {(slot, start + i): torch.randn(g.hidden, generator=gen).half()
            for slot, start, n in calls for i in range(n)}


def call_rows(rows: Dict[Tuple[int, int], torch.Tensor], call: Tuple[int, int, int]) -> torch.Tensor:
    slot, start, n = call
    return torch.stack([rows[(slot, start + i)] for i in range(n)])


def native(model: Path, g: Tiny, calls: Sequence[Tuple[int, int, int, torch.Tensor]], tmp: Path,
           **env: str) -> subprocess.CompletedProcess:
    """calls: (layer, slot, first position, rows [n, hidden] fp16), run in order on one engine."""
    assert EXE.is_file(), "native build missing (make native)"
    case = b"".join(struct.pack("<4i", li, slot, start, x.numel()) + x.numpy().tobytes() for li, slot, start, x in calls)
    (tmp / "case.bin").write_bytes(case)
    e = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    e.update({"CARTHAGE_Q35_LAYOUT": "1", **env})
    return subprocess.run([str(EXE), "attnlayer", str(model), str(SLOTS), str(MAX_LEN), str(tmp / "case.bin"),
                           str(tmp / "out.bin")], capture_output=True, text=True, timeout=600, env=e)


def read_rows(tmp: Path, g: Tiny, counts: Sequence[int]) -> List[Rows]:
    """out.bin as written by the last run: per call (gated attention, O's output, stream), `counts` rows each."""
    raw, out, at = np.fromfile(tmp / "out.bin", dtype=np.float16), [], 0
    for n in counts:
        part = []
        for w in (g.heads * g.head_dim, g.hidden, g.hidden):
            part.append(torch.from_numpy(raw[at:at + n * w].copy()).view(n, w))
            at += n * w
        out.append((part[0], part[1], part[2]))
    assert at == raw.size
    return out


def native_rows(model: Path, g: Tiny, li: int, rows: Dict[Tuple[int, int], torch.Tensor],
                calls: Sequence[Tuple[int, int, int]], tmp: Path, **env: str) -> List[Rows]:
    p = native(model, g, [(li, c[0], c[1], call_rows(rows, c)) for c in calls], tmp, **env)
    assert p.returncode == 0, p.stdout[-1000:] + p.stderr[-2000:]
    assert json.loads(p.stdout.strip().splitlines()[-1]) == {"calls": len(calls)}
    return read_rows(tmp, g, [c[2] for c in calls])


def reference_rows(c: Cbin, g: Tiny, li: int, rows: Dict[Tuple[int, int], torch.Tensor],
                   calls: Sequence[Tuple[int, int, int]], tables: Optional[Tables] = None,
                   pa2: bool = True) -> List[Rows]:
    """runtime/q35_attn_ref.py on the file's tensors: the shared kernels through the extension."""
    ref: Any = importlib.import_module("runtime.q35_attn_ref")
    assert torch.cuda.is_available(), "needs the GPU (ROADMAP rule 8: fail, never skip)"
    p = f"layers.{li}."

    def lin(name: str) -> tuple:
        qw, sc, off, bits, group = c.linear(p + name)
        return qw.cuda(), sc.cuda(), None if off is None else off.cuda(), bits, group

    w = ref.AttentionWeights(*(c.get(p + n).cuda() for n in ("in_norm", "q_norm", "k_norm")),
                             *(lin(n) for n in ("q", "q_gate", "k", "v", "o")))
    kc = torch.zeros(SLOTS, g.kv_heads, MAX_LEN, g.head_dim, dtype=torch.float16, device="cuda")
    vc = torch.zeros_like(kc)
    cos, sin = c.get("rope_cos").cuda(), c.get("rope_sin").cuda()
    assert cos.dtype == torch.float32 and cos.shape[1] == int(g.head_dim * g.rotary_factor)
    if tables is not None:  # a mutation of the rotary (level B's check that its bound sees one)
        cos, sin = tables(cos, sin)
    out = []
    for call in calls:
        r = ref.gated_attention(w, call_rows(rows, call).cuda(), call[0], call[1], kc, vc, cos, sin, g.heads,
                                c.config["eps"], g.head_dim ** -0.5, pa2)
        out.append((r[0].cpu(), r[1].cpu(), r[2].cpu()))
    return out


def same(a: Sequence[Rows], b: Sequence[Rows]) -> bool:
    return len(a) == len(b) and all(x.shape == y.shape and bool((x.view(torch.int16) == y.view(torch.int16)).all())
                                    for ra, rb in zip(a, b, strict=True) for x, y in zip(ra, rb, strict=True))


def by_position(calls: Sequence[Tuple[int, int, int]], out: Sequence[Rows]) -> Dict[Tuple[int, int], Rows]:
    return {(slot, start + i): (r[0][i:i + 1], r[1][i:i + 1], r[2][i:i + 1])
            for (slot, start, n), r in zip(calls, out, strict=True) for i in range(n)}


@pytest.fixture(scope="module")
def models(tmp_path_factory) -> Dict[str, Tuple[Path, Path]]:
    """name -> (the source checkpoint, its .cbin through the real converter)."""
    out = {}
    for name, g in MODELS.items():
        d = tmp_path_factory.mktemp("q35attn_" + name)
        g.write_checkpoint(d / "ckpt")
        cq.convert(str(d / "ckpt"), str(d / "tiny.cbin"), max_len=MAX_LEN, threads=1)
        out[name] = (d / "ckpt", d / "tiny.cbin")
    return out


@pytest.fixture(scope="module")
def batched(models, tmp_path_factory) -> Dict[str, Dict[int, List[Rows]]]:
    """Every model's attention layers, the BATCHED calls, default knobs."""
    return {name: {li: native_rows(models[name][1], g, li, stream_rows(g, BATCHED), BATCHED,
                                   tmp_path_factory.mktemp("batched"))
                   for li in attention_layers(g)} for name, g in MODELS.items()}


# ---- level A: bytes

@pytest.mark.parametrize("name", list(MODELS))
def test_native_equals_the_kernel_reference(models, batched, name):
    """Per layer: the gated attention, O's output and the stream, every pass size, both slots. `wide` is the plan's
    head dim 256 with 16 heads over 2 KV heads."""
    g, c = MODELS[name], Cbin(models[name][1])
    for li in attention_layers(g):
        assert same(batched[name][li], reference_rows(c, g, li, stream_rows(g, BATCHED), BATCHED)), (name, li)


@pytest.mark.parametrize("name", list(MODELS))
def test_the_outputs_are_not_degenerate(batched, name):
    for out in batched[name].values():
        for att, y, x in out:
            assert all(bool(torch.isfinite(t.float()).all()) and float(t.float().abs().max()) > 1e-3 for t in (att, y, x))
        assert not bool((out[0][0][0] == out[0][0][1]).all())  # two rows of one pass differ


@pytest.mark.parametrize("name", list(MODELS))
def test_one_pass_equals_single_rows(models, batched, tmp_path, name):
    """A 16-row pass equals sixteen 1-row passes byte for byte: the row-wise linears and the per-row decode kernel
    (grouped queries at one row, one query per block above) are one arithmetic. Above 16 rows the linears move to the
    GEMM, a reassociation of the row-wise sum (dispatch.json linear.gemm.qgemm2), so the 20-row pass is held to that
    tier here and its attention kernel (PA1) to bytes in test_pa1_off_gives_the_same_bytes."""
    g = MODELS[name]
    li = attention_layers(g)[0]
    single = native_rows(models[name][1], g, li, stream_rows(g, BATCHED), SINGLE, tmp_path)
    a, b = by_position(SINGLE, single), by_position(BATCHED, batched[name][li])
    assert a.keys() == b.keys()
    gemm = {(s, p) for s, p0, n in BATCHED if n > GEMV_ROWS for p in range(p0, p0 + n)}
    assert gemm and len(gemm) < len(a)
    for k in a:
        if k not in gemm:
            assert same([a[k]], [b[k]]), k
            continue
        for u, v in zip(a[k], b[k], strict=True):
            assert float((u.float() - v.float()).abs().max()) <= REASSOCIATION_REL * float(v.float().abs().max()), k


def test_pa1_off_gives_the_same_bytes(models, tmp_path):
    """With PA2 off (head dim 256 takes it above 16 rows, G614 a), PA1 off moves no byte: PA1 is the decode kernel's
    arithmetic."""
    g = MODELS["fixture"]
    li = attention_layers(g)[0]
    rows = stream_rows(g, BATCHED)
    pa1 = native_rows(models["fixture"][1], g, li, rows, BATCHED, tmp_path, CARTHAGE_PA2="0")
    off = native_rows(models["fixture"][1], g, li, rows, BATCHED, tmp_path, CARTHAGE_PA1="0", CARTHAGE_PA2="0")
    assert same(off, pa1)


@pytest.mark.parametrize("name", ["fixture", "wide"])
def test_pa2_off_takes_pa1_and_parts_only_above_16_rows(models, batched, tmp_path, name):
    """G614 (a), head dim 256: CARTHAGE_PA2=0 equals the reference without PA2 byte for byte; against the default
    (PA2 above 16 rows) the passes of at most 16 rows keep every byte and the 20-row pass's gated attention parts
    within PA2_ATT_ABS, not equal (PA2 is taken: a reassociation, not byte_identical)."""
    g, c = MODELS[name], Cbin(models[name][1])
    li = attention_layers(g)[0]
    rows = stream_rows(g, BATCHED)
    off = native_rows(models[name][1], g, li, rows, BATCHED, tmp_path, CARTHAGE_PA2="0")
    assert same(off, reference_rows(c, g, li, rows, BATCHED, pa2=False))
    on = batched[name][li]
    parted = False
    for call, a, b in zip(BATCHED, off, on, strict=True):
        if call[2] <= GEMV_ROWS:
            assert same([a], [b]), call
            continue
        err = float((a[0].float() - b[0].float()).abs().max())
        assert err <= PA2_ATT_ABS, (call, err)
        parted = parted or err > 0
    assert parted


def test_every_head_dim_128_knob_on_gives_the_same_bytes(models, batched, tmp_path):
    """At head dim 128 the shipped families take AS1 / DT1 / PA2 and the fused quantiser and residual launches. None
    knows the gate; with each switched on the layer still takes the generic path."""
    g = MODELS["d128"]
    li = attention_layers(g)[0]
    on = native_rows(models["d128"][1], g, li, stream_rows(g, BATCHED), BATCHED, tmp_path, **D128_KNOBS)
    assert same(on, batched["d128"][li])


def test_the_cache_is_per_slot_and_per_layer(models, tmp_path):
    """Slot 1's rows at the second attention layer do not depend on what slot 0 holds there, nor on what the first
    attention layer cached for slot 1."""
    g = MODELS["fixture"]
    first, second = attention_layers(g)[:2]
    rows = stream_rows(g, BATCHED)
    alone = [c for c in BATCHED if c[0] == 1]
    other = [(second, c[0], c[1], call_rows(rows, c)) for c in BATCHED if c[0] == 0] + \
            [(first, c[0], c[1], call_rows(rows, c)) for c in alone]
    p = native(models["fixture"][1], g, other + [(second, c[0], c[1], call_rows(rows, c)) for c in alone], tmp_path)
    assert p.returncode == 0, p.stdout[-1000:] + p.stderr[-2000:]
    mixed = read_rows(tmp_path, g, [int(c[3].shape[0]) for c in other] + [c[2] for c in alone])[len(other):]
    assert same(mixed, native_rows(models["fixture"][1], g, second, rows, alone, tmp_path))


def test_a_deltanet_layer_is_refused_by_name(models, tmp_path):
    g = MODELS["fixture"]
    p = native(models["fixture"][1], g, [(0, 0, 0, torch.zeros(1, g.hidden, dtype=torch.float16))], tmp_path)
    assert p.returncode != 0 and "debug_attention: a qwen3_5_moe attention layer expected" in p.stderr


def test_without_the_switch_the_family_is_refused(models, tmp_path):
    g = MODELS["fixture"]
    p = native(models["fixture"][1], g, [(3, 0, 0, torch.zeros(1, g.hidden, dtype=torch.float16))], tmp_path,
               CARTHAGE_Q35_LAYOUT="0")
    assert p.returncode != 0 and "unsupported required feature" in p.stderr and "'attn_gate'" in p.stderr


# ---- level B: precision, per layer on shared inputs

def branch_error(got: torch.Tensor, want: torch.Tensor, x_in: torch.Tensor) -> float:
    """|got - want|_F over |want - x_in|_F: the precision study's mixer quantity (q35_precision.py fro)."""
    return float((got.double() - want.double()).norm() / (want.double() - x_in.double()).norm())


def no_rotary(cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.ones_like(cos), torch.zeros_like(sin)


def half_width(cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    half = cos.shape[1] // 2
    return cos[:, :half].contiguous(), sin[:, :half].contiguous()


def test_level_b_against_the_float_oracle(models, tmp_path):
    """The fixture's oracle (fp32 torch over the file's dequantised weights) and the native layer, both fed the fp16
    stream rows the oracle itself reaches at each attention layer on the fixture's longest prompt. The mixer's error
    over the branch is under LEVEL_B_REL and far above the oracle's own fp32 tolerance; the kernel reference with the
    rotary removed, or over half its width, is over the bound."""
    g, (src, cbin) = MODELS["fixture"], models["fixture"]
    torch.set_num_threads(1)
    file = Cbin(cbin)
    eng = file_oracle(str(src), file, max_len=MAX_LEN)
    fx.start(eng)
    prompt = fx.prompts()[-1]
    eng._forward(prompt, last_only=True)
    hidden = [h.clone() for h in cast(List[torch.Tensor], eng._capture_hidden)[:eng.n_layers]]
    tol = json.loads((ROOT / "tests/fixtures/q35_model/tolerance.json").read_text())
    floor = {li: max(run["layers"][li]["mix"]["rel"] for runs in tol["seeds"].values() for run in runs)
             for li in attention_layers(g)}
    report: Dict[int, Dict[str, float]] = {}
    for li in attention_layers(g):
        x16 = hidden[li].half()
        fx.start(eng)
        eng.layer(li, x16.float(), 0)
        want = cast(List[tuple], eng._capture_layer)[-1][1]
        calls = [(0, 0, 16), (0, 16, 16), (0, 32, len(prompt) - 32)]
        rows = {(0, i): x16[i] for i in range(len(prompt))}
        got = torch.cat([r[2] for r in native_rows(cbin, g, li, rows, calls, tmp_path)])
        rel = branch_error(got, want, x16)
        report[li] = {"native": rel}
        assert rel <= LEVEL_B_REL, (li, rel)
        assert rel > floor[li], (li, rel, floor[li])  # INT8 activations and an fp16 stream are not the fp32 oracle
        for name, tables in (("no_rotary", no_rotary), ("half_width", half_width)):
            bad = branch_error(torch.cat([r[2] for r in reference_rows(file, g, li, rows, calls, tables)]), want, x16)
            report[li][name] = bad
            assert bad > LEVEL_B_REL, (li, name, bad)
    print("level B, mixer error over the branch per attention layer [measured]:", json.dumps(report))


def fp16_steps(a: torch.Tensor, b: torch.Tensor) -> int:
    """The largest distance in representable fp16 values between two finite tensors (0: the same bytes or +-0)."""
    def rank(t: torch.Tensor) -> torch.Tensor:
        bits = t.cpu().contiguous().view(torch.int16).to(torch.int32)
        return torch.where(bits < 0, -(bits & 0x7FFF), bits)
    return int((rank(a) - rank(b)).abs().max())


def test_the_output_gate_alone_against_float_math_and_its_mutants():
    """kernels/carthage_attention.cu attn_gate_kernel through the extension, on its own (N5 G593 (e)): att * sigmoid(g)
    in fp64 rounded once to fp16, within one fp16 step (the kernel's sigmoid and product are fp32). The same check
    refuses the output without the gate, the gate without the sigmoid, and sigmoid(-g)."""
    assert torch.cuda.is_available(), "needs the GPU (ROADMAP rule 8: fail, never skip)"
    import carthage_qlinear
    gen = torch.Generator().manual_seed(593)
    att = torch.randn(5, 4 * 64, generator=gen).half()
    g = (4 * torch.randn(5, 4 * 64, generator=gen)).half()
    g[0, :4] = torch.tensor([0.0, -0.0, 30.0, -30.0]).half()
    got = carthage_qlinear.attn_gate(att.cuda(), g.cuda()).cpu()
    assert got.dtype == torch.float16 and got.shape == att.shape
    a, s = att.double(), torch.sigmoid(g.double())
    assert fp16_steps(got, (a * s).half()) <= 1
    for name, bad in (("no_gate", a), ("no_sigmoid", a * g.double()), ("negated", a * (1 - s))):
        assert fp16_steps(got, bad.half()) > 1, name


@pytest.mark.parametrize("case", ["no_heads", "no_kv_heads", "wide_window", "window", "max_start"])
def test_the_pa2_binding_refuses_bad_launches_by_name(case):
    """G614 (a), Codex review: carthage_qlinear.prefill_attention_pa2 checks its 64-bit arguments before the int
    launcher sees them: zero query or KV heads (H % KVH holds at H = 0; the launcher divides by H / KVH) and any
    window (PA2 has none; 2^32 would narrow to 0 and launch the no-window kernel) are refused by name, and so is a
    first position of INT64_MAX (start + M would overflow before the range check)."""
    import carthage_qlinear
    h, kvh, window = {"no_heads": (0, 1, 0), "no_kv_heads": (16, 0, 0), "wide_window": (16, 2, 2 ** 32),
                      "window": (16, 2, 8), "max_start": (16, 2, 0)}[case]
    start = 2 ** 63 - 1 if case == "max_start" else 0
    q = torch.zeros(17, h, 256, dtype=torch.float16, device="cuda")
    k = torch.zeros(1, kvh, 17, 256, dtype=torch.float16, device="cuda")
    want = ("PA2 takes no window" if "window" in case else "rows outside the cache" if case == "max_start"
            else "num_heads and num_kv_heads must be positive")
    with pytest.raises(RuntimeError, match=want):
        carthage_qlinear.prefill_attention_pa2(q, k, k.clone(), 0, start, 0.0625, window, 0.0)
