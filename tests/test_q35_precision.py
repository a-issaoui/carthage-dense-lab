"""N35 stage 4, package P3: research/n5/results/n35/precision/q35_precision.py, the emulation of the engine's
activation conventions (fp16 stream, INT8 activations) on the float oracle. The emulation is a second copy of
FloatOracle.layer's operation order: these tests hold it to the oracle (every switch off = the oracle's bytes) and pin
where each convention rounds. The measured decision is in that directory's README; nothing here re-measures it.

CPU only: no CUDA kernel runs and the CUDA runtime is never opened."""
import dataclasses
import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import make_q35_fixtures as mf  # noqa: E402

CUDA_BEFORE = torch.cuda.is_initialized()


def _load() -> Any:
    path = ROOT / "research/n5/results/n35/precision/q35_precision.py"
    spec = importlib.util.spec_from_file_location("q35_precision", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["q35_precision"] = mod
    spec.loader.exec_module(mod)
    return mod


P = _load()
PASSES = [mf.prompts()[2], [5], [7]]  # the 12-token prompt in one pass, then two single-token passes


@pytest.fixture(scope="module", autouse=True)
def _no_grad() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.no_grad():
        yield
    torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def model() -> Iterator[Any]:
    m = P.TinyModel(mf.FIXTURE.seed, mf.MAX_LEN)
    yield m
    m.close()


@pytest.fixture(scope="module")
def ref(model: Any) -> Dict[str, Any]:
    return P.run(model.oracle(), PASSES, None)


@pytest.fixture(scope="module")
def runs(model: Any) -> Dict[str, Dict[str, Any]]:
    return {n: P.run(model.oracle(cv), PASSES, cv) for n, cv in P.CONVENTIONS.items()}


def is_f16(x: torch.Tensor) -> bool:
    return bool(torch.equal(x.to(torch.float16).to(x.dtype), x))


def quant_c(v: np.ndarray) -> np.ndarray:
    """kernels/carthage_qlinear.cu:86-95 written out element by element in fp32."""
    out = np.empty_like(v, dtype=np.float32)
    for r in range(v.shape[0]):
        for c0 in range(0, v.shape[1], 64):
            amax = np.float32(1e-8)
            for x in v[r, c0:c0 + 64]:
                amax = max(amax, np.float32(abs(x)))
            inv = np.float32(127.0) / amax
            for j, x in enumerate(v[r, c0:c0 + 64]):
                q = np.float32(min(127.0, max(-127.0, float(np.rint(np.float32(x) * inv)))))
                out[r, c0 + j] = (amax / np.float32(127.0)) * q
    return out


# ---------------------------------------------------------------------- the quantiser and the fp16 rounding
def test_quantiser_is_the_kernels_rule() -> None:
    g = torch.Generator().manual_seed(1)
    x = torch.randn(3, 192, generator=g) * torch.tensor([1e-3, 1.0, 40.0])[:, None]
    assert np.array_equal(P.quant_act(x).numpy(), quant_c(x.numpy()))


def test_quantiser_rounds_half_to_even_and_scales_per_chunk() -> None:
    x = torch.zeros(1, 128)
    x[0, :5] = torch.tensor([127.0, 0.5, 1.5, 2.5, -3.5])   # chunk 0: amax 127, so the scale is 1
    x[0, 64:68] = torch.tensor([254.0, 1.0, -3.0, 2.0])      # chunk 1: its own scale, 2
    q = P.quant_act(x)
    assert q[0, :5].tolist() == [127.0, 0.0, 2.0, 2.0, -4.0]
    assert q[0, 64:68].tolist() == [254.0, 0.0, -4.0, 2.0]   # 0.5 -> 0, -1.5 -> -2, in units of 2
    assert float(q[0, 5:64].abs().max()) == 0.0 and float(q[0, 68:].abs().max()) == 0.0


def test_quantiser_floor_dtype_and_width() -> None:
    assert float(P.quant_act(torch.zeros(2, 64)).abs().max()) == 0.0          # amax floor 1e-8: no division by zero
    x64 = torch.randn(2, 64, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    q = P.quant_act(x64)
    assert q.dtype == torch.float64 and torch.equal(q.float(), P.quant_act(x64.float()))  # the arithmetic is fp32
    assert int((q / q.abs().amax(-1, keepdim=True) * 127).round().abs().max()) == 127
    with pytest.raises(ValueError, match="multiple of 64"):
        P.quant_act(torch.zeros(1, 100))


def test_r16_is_the_ieee_cast() -> None:
    x = torch.tensor([1.0 + 2.0 ** -11, 1.0 + 3 * 2.0 ** -11, 60000.0, 1e-9, -0.1])
    assert np.array_equal(P.r16(x).numpy(), x.numpy().astype(np.float16).astype(np.float32), equal_nan=True)
    assert P.r16(x)[:2].tolist() == [1.0, 1.0 + 2.0 ** -9]  # ties to even
    assert P.r16(x, False) is x


# ---------------------------------------------------------------------- the emulation against the oracle
def test_every_switch_off_is_the_oracle(model: Any, ref: Dict[str, Any]) -> None:
    got = P.run(model.oracle(P.FLOAT), PASSES, P.FLOAT)
    assert set(got) == set(ref)
    for key in ref:
        assert torch.equal(got[key], ref[key]), key


def test_install_none_restores_the_oracles_layer(model: Any, ref: Dict[str, Any]) -> None:
    eng = model.oracle(P.CONVENTIONS["a"])
    P.install(eng, None)
    assert "layer" not in vars(eng)
    assert torch.equal(P.run(eng, PASSES, None)["logits"], ref["logits"])


def test_local_run_with_every_switch_off_is_the_oracle(model: Any, ref: Dict[str, Any]) -> None:
    got = P.run_local(model.oracle(), ref, [len(p) for p in PASSES], P.FLOAT)
    for key in ("mix", "moe", "route_ids", "dn_S", "dn_conv"):
        assert torch.equal(got[key], ref[key]), key
    cmp = P.compare_local(got, ref)
    assert cmp["dn_S"] == 0.0 and all(e["mixer_branch"] == 0.0 and e["route_set_equal"] == 1.0 for e in cmp["layers"])


# ---------------------------------------------------------------------- where each convention rounds
def test_candidates_cover_the_task() -> None:
    assert P.DECIDED == ("a", "b", "c", "d") and set(P.DECIDED) < set(P.CONVENTIONS)
    flags = {n: tuple(dataclasses.astuple(c)[2:]) for n, c in P.CONVENTIONS.items()}
    #        stream16 int8 dn_int8 dn_edge16 dn_h16
    assert flags == {"a": (True, True, True, True, True), "b": (True, True, False, True, True),
                     "c": (True, True, False, False, False), "d": (True, True, True, False, True),
                     "fp16_only": (True, False, False, True, True), "int8_only": (False, True, True, False, False)}
    assert len(set(flags.values())) == len(flags)


@pytest.mark.parametrize("name", ["a", "b", "c", "d", "fp16_only"])
def test_stream_and_logits_are_fp16_between_kernels(runs: Dict[str, Dict[str, Any]], name: str) -> None:
    r = runs[name]
    assert is_f16(r["mix"]) and is_f16(r["moe"]) and is_f16(r["logits"])
    assert not is_f16(r["dn_S"])  # the state is fp32 in every convention


def test_int8_only_leaves_the_stream_fp32(runs: Dict[str, Dict[str, Any]], ref: Dict[str, Any]) -> None:
    r = runs["int8_only"]
    assert not is_f16(r["mix"]) and not is_f16(r["logits"]) and not is_f16(ref["mix"])


def test_residual_override_splits_the_fp16_points(model: Any, ref: Dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """The prefix drill-down's two rows: the residual stream's roundings alone, and the branches' alone."""
    monkeypatch.setattr(P, "RESID_OVERRIDE", True)
    resid = P.run(model.oracle(P.FLOAT), PASSES, P.FLOAT)
    assert is_f16(resid["mix"]) and is_f16(resid["moe"]) and not is_f16(resid["dn_conv"])
    assert not torch.equal(resid["moe"], ref["moe"])
    monkeypatch.setattr(P, "RESID_OVERRIDE", False)
    inner = P.run(model.oracle(P.CONVENTIONS["fp16_only"]), PASSES, P.CONVENTIONS["fp16_only"])
    assert not is_f16(inner["mix"]) and not is_f16(inner["moe"]) and is_f16(inner["dn_conv"])
    assert P.PREFIX_ROWS["resid_only"][:2] == (P.FLOAT, True) and P.PREFIX_ROWS["inner_only"][1] is False


def test_conv_window_is_fp16_only_where_the_projection_writes_fp16(runs: Dict[str, Dict[str, Any]]) -> None:
    assert {n: is_f16(r["dn_conv"]) for n, r in runs.items()} == {
        "a": True, "b": True, "fp16_only": True, "c": False, "d": False, "int8_only": False}


def _quantised_widths(model: Any, ref: Dict[str, Any], name: str, li: int, monkeypatch: pytest.MonkeyPatch) -> List[int]:
    seen: List[int] = []
    real = P.quant_act

    def spy(x: torch.Tensor) -> torch.Tensor:
        seen.append(x.shape[1])
        return real(x)
    monkeypatch.setattr(P, "quant_act", spy)
    eng = model.oracle()
    eng.reset()
    P.emu_layer(eng, li, ref["x_in"][li, :1], 0, P.CONVENTIONS[name])
    monkeypatch.setattr(P, "quant_act", real)
    return seen


def test_int8_points_of_a_deltanet_layer(model: Any, ref: Dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    g = mf.FIXTURE
    hid, out_in = g.hidden, g.value_heads * g.value_dim
    moe = [g.hidden, g.inter] * (g.topk + 1)  # one row: top-k experts and the shared expert, each h then SiLU * up
    assert g.types[0] == "linear_attention"
    got = {n: _quantised_widths(model, ref, n, 0, monkeypatch) for n in P.CONVENTIONS}
    assert got["a"] == got["d"] == got["int8_only"] == [hid, out_in] + moe  # h once for qkv and z, the gated norm for out_proj
    assert got["b"] == got["c"] == moe                                      # the DeltaNet projections take no INT8
    assert got["fp16_only"] == []


def test_int8_points_of_an_attention_layer(model: Any, ref: Dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    g = mf.FIXTURE
    li = g.types.index("full_attention")
    moe = [g.hidden, g.inter] * (g.topk + 1)
    want = [g.hidden] * 3 + [g.heads * g.head_dim] + moe  # q, k, v read h; o_proj reads the gated attention output
    for n in ("a", "b", "c", "d"):  # the DeltaNet switches leave an attention layer alone
        assert _quantised_widths(model, ref, n, li, monkeypatch) == want, n


def test_deltanet_switches_change_only_deltanet_layers(model: Any, ref: Dict[str, Any]) -> None:
    lens = [len(p) for p in PASSES]
    loc = {n: P.run_local(model.oracle(), ref, lens, P.CONVENTIONS[n]) for n in P.DECIDED}
    for li, t in enumerate(mf.FIXTURE.types):
        same = all(torch.equal(loc["a"]["moe"][li], loc[n]["moe"][li]) for n in ("b", "c", "d"))
        assert same == (t != "linear_attention"), li


def test_int8_into_the_projections_is_the_larger_state_error(model: Any, ref: Dict[str, Any]) -> None:
    """The decision's direction on the fixture's own model (the study's figures are in the README): the state error
    with INT8 into the DeltaNet projections is several times the error without."""
    lens = [len(p) for p in PASSES]
    err = {n: P.compare_local(P.run_local(model.oracle(), ref, lens, P.CONVENTIONS[n]), ref)["dn_S"] for n in P.DECIDED}
    assert err["a"] > 5 * err["b"] and err["d"] > 5 * err["b"] and err["c"] <= err["b"] < 2e-3 < err["a"] < 5e-2


def test_cost_table_is_consistent() -> None:
    c = P.cost()["conventions"]
    assert set(c) == set(P.DECIDED)
    assert len({r["weight_bytes"] for r in c.values()}) == 1 and c["a"]["new_kernels"] == 0 and c["d"]["new_kernels"] == 0
    assert c["a"]["weight_bytes"] == (12288 * 2048 + 2048 * 4096) // 2 + 4 * (12288 * 16 + 2048 * 32)
    assert all(abs(r["bytes_vs_a"]) < 5e-3 for r in c.values())  # the activation bytes are under 0.5% of the weights


def test_cuda_is_never_opened() -> None:
    assert not CUDA_BEFORE and not torch.cuda.is_initialized()
