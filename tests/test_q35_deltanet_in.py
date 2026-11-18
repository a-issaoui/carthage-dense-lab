"""KAT native decode, P8a (research/n5/plans/2026-11-17_kat_native_decode.md): the Gated DeltaNet mixer's input side
on the tiny qwen3_5_moe file: the q|k|v and z GEMVs, the a / b gates (kernels/carthage_deltanet.cu dn_gates) and the
causal conv with SiLU and the key heads' L2 norm on the slot's window (dn_conv).

  CPU    the per-stage float reference (tests/q35_dn.py) is runtime/engine.py deltanet_mix in fp64, and its fp32 form
         stays inside the family's measured fp32 tolerance (tests/fixtures/q35_model/tolerance.json)
  A      the native runtime (carthage-native dnmix: Engine::dn_mixer) equals the kernel-backed reference (the torch
         extension's ops) byte for byte after 1, 2 and 40 tokens, and the window holds the last conv - 1 GEMV rows
  split  16 rows in one call equal sixteen 1-row calls
  B      on the native stage inputs, the gates and the conv output against fp64 math on the file's weights

Fails, not skips, without the native build or the GPU. GPU: run under the measuring lock."""
import pytest
import torch

import q35_dn as D


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return D.build(tmp_path_factory.mktemp("q35_dn_in"))


@pytest.fixture(scope="module")
def ref(model):
    assert torch.cuda.is_available(), "needs the GPU (ROADMAP rule 8: fail, never skip)"
    return D.KernelRef(model)


# ---- CPU: the float reference ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("li", D.DN_LAYERS)
def test_stage_reference_is_the_oracle_in_fp64(model, li):
    c = D.Cbin(model)
    g, P, h = D.Geo.of(c), D.float_weights(c, li, torch.float64), D.rows(24, 1).double()
    S0, w0 = (t[0] for t in g.empty_state(torch.float64))
    S1, w1 = S0.clone(), w0.clone()
    for a, b in ((0, 1), (1, 9), (9, 24)):  # the state carries across calls of any size
        y = D.oracle_mix(P, h[a:b], S0, w0, g)
        assert D.rel_err(D.stages(P, h[a:b], S1, w1, g)["y"], y) < 1e-12
    assert D.rel_err(S1, S0) < 1e-12 and D.rel_err(w1, w0) < 1e-12


@pytest.mark.parametrize("li", D.DN_LAYERS)
def test_fp32_gates_and_conv_within_the_fixture_tolerance(model, li):
    c, tol = D.Cbin(model), D.fixture_tolerance()
    g, h = D.Geo.of(c), D.rows(40, 2)
    out = {}
    for dt in (torch.float32, torch.float64):
        S, w = (t[0] for t in g.empty_state(dt))
        out[dt] = D.stages(D.float_weights(c, li, dt), h.to(dt), S, w, g)
        out[dt]["win"] = w
    for s in ("beta", "decay", "c", "pre", "z"):
        assert D.rel_err(out[torch.float32][s], out[torch.float64][s]) <= tol["stream"], s
    assert D.rel_err(out[torch.float32]["win"], out[torch.float64]["win"]) <= tol["state"]


def test_conv_window_is_the_last_rows_whatever_the_split(model):
    c = D.Cbin(model)
    g, P = D.Geo.of(c), D.float_weights(c, 0, torch.float64)
    pre = torch.randn(11, g.qkv, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    w1, w2 = (g.empty_state(torch.float64)[1][0] for _ in range(2))
    whole = D.conv_qkv(P, pre, w1, g)
    parts = torch.cat([D.conv_qkv(P, pre[a:b], w2, g) for a, b in ((0, 1), (1, 2), (2, 11))])
    assert D.rel_err(parts, whole) < 1e-12 and torch.equal(w1, w2) and torch.equal(w1, pre[-(g.dn_conv - 1):].T)


# ---- level A: native == the kernel-backed reference ------------------------------------------------------------------
IN_STAGES = ("pre", "z", "beta", "decay", "c", "win")


@pytest.mark.parametrize("li", D.DN_LAYERS)
def test_native_equals_the_kernel_reference_after_1_2_and_40_tokens(model, ref, tmp_path, li):
    script = [("reset", 0)] + D.chunks(li, 0, D.rows(40, 3 + li), [1, 1, 16, 16, 6])
    nat, ker = D.native(model, script, tmp_path), ref.run(script)
    for i, (a, b) in enumerate(zip(nat, ker, strict=True)):
        for s in IN_STAGES:
            assert D.equal_bytes(a[s], b[s]), f"call {i}: {s}"
    g = ref.g
    pre = torch.cat([o["pre"] for o in nat]).float()
    assert torch.equal(nat[-1]["win"][0], pre[-(g.dn_conv - 1):].T)  # the window: the last conv - 1 GEMV rows, fp32
    assert torch.equal(nat[0]["win"][0][:, :-1], torch.zeros(g.qkv, g.dn_conv - 2))  # one token in: the rest still zero


def test_sixteen_rows_equal_sixteen_one_row_calls(model, ref, tmp_path):
    h = D.rows(16, 7)
    script = D.chunks(0, 0, h, [16]) + D.chunks(0, 1, h, [1] * 16)
    for outs in (D.native(model, script, tmp_path), ref.run(script)):
        whole, ones = outs[0], outs[1:]
        for s in ("pre", "z", "beta", "decay", "c"):
            assert D.equal_bytes(whole[s], torch.cat([o[s] for o in ones])), s
        assert D.equal_bytes(whole["win"][0], ones[-1]["win"][1])


def test_extension_refuses_a_slot_out_of_range_and_an_unsupported_kernel(ref):
    ext, g = ref.ext, ref.g
    pre = torch.zeros(1, g.qkv, dtype=torch.float16, device="cuda")
    win = torch.zeros(2, g.qkv, g.dn_conv - 1, device="cuda")
    sizes = (g.dn_key_heads, g.dn_key_dim, g.dn_value_heads, g.dn_value_dim)
    with pytest.raises(RuntimeError, match="outside"):
        ext.dn_conv(pre, ref.row[(0, "conv")], win, torch.tensor([2], device="cuda"), *sizes)
    with pytest.raises(RuntimeError, match="2 to 8 taps"):
        ext.dn_conv(pre, torch.zeros(g.qkv, 9, device="cuda"), torch.zeros(2, g.qkv, 8, device="cuda"),
                    torch.tensor([0], device="cuda"), *sizes)


def test_extension_refuses_more_rows_than_a_launch_grid_holds(ref):
    """The four kernels launch one block row per token row (grid y <= 65535): one row more is refused by name before
    the launch (N5 G593 (k)), and 65535 rows run."""
    ext, n = ref.ext, 65536

    def z(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros(*shape, dtype=dtype, device="cuda")
    slot, one, half = z(n, dtype=torch.int64), z(1, 1), torch.float16
    calls = {
        "dn_gates": lambda m: ext.dn_gates(z(m, 1, dtype=half), one, one, one[0], one[0]),
        "dn_conv": lambda m: ext.dn_conv(z(m, 3, dtype=half), z(3, 2), z(1, 3, 1), slot[:m], 1, 1, 1, 1),
        "dn_step": lambda m: ext.dn_step(z(m, 3), z(m, 1), z(m, 1), z(1, 1, 1, 1), slot[:m], 1),
        "dn_gated_norm": lambda m: ext.dn_gated_norm(z(m, 1), z(m, 1, dtype=half), one[0], 1e-6),
    }
    for call in calls.values():
        with pytest.raises(RuntimeError, match="M out of range"):
            call(n)
    beta, decay = calls["dn_gates"](n - 1)
    assert beta.shape == (n - 1, 1) and bool((beta == 0.5).all()) and decay.shape == (n - 1, 1)
    assert calls["dn_gated_norm"](n - 1).shape == (n - 1, 1)


# ---- level B: per stage on shared inputs, against fp64 on the file's weights -----------------------------------------
@pytest.mark.parametrize("li", D.DN_LAYERS)
def test_gates_and_conv_against_fp64_on_shared_inputs(model, tmp_path, li):
    c, tol = D.Cbin(model), D.fixture_tolerance()
    g, P, h = D.Geo.of(c), D.float_weights(c, li, torch.float64), D.rows(16, 11 + li)
    nat = D.native(model, D.chunks(li, 0, h, [16]), tmp_path)[0]
    beta, decay = D.gates(P, h.double())  # the gate rows read the same fp16 h
    assert D.rel_err(nat["beta"], beta) <= tol["stream"] and D.rel_err(nat["decay"], decay) <= tol["stream"]
    win = g.empty_state(torch.float64)[1][0]
    assert D.rel_err(nat["c"], D.conv_qkv(P, nat["pre"].double(), win, g)) <= tol["stream"]  # on the native GEMV rows
    assert torch.equal(nat["win"][0].double(), win)
