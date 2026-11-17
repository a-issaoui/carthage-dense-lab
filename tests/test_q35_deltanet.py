"""KAT native decode, P8b (research/n5/plans/2026-11-17_kat_native_decode.md): the Gated DeltaNet recurrence on the
slot's state (kernels/carthage_deltanet.cu dn_step: decay, rank-1 write, read, token by token), the gated norm
(dn_gated_norm) and the output projection, on the tiny qwen3_5_moe file.

  CPU    the fp32 form of the reference stays inside the family's measured fp32 tolerance
         (tests/fixtures/q35_model/tolerance.json); each column of the state evolves on its own (the kernel's tiles)
  A      the native runtime (carthage-native dnmix: Engine::dn_mixer) equals the kernel-backed reference (the torch
         extension's ops) byte for byte after 1, 2 and 40 tokens: the read, the gated norm, the output and the state
  split  one recurrence for any number of rows: 16 rows == sixteen 1-row calls == 5 + 11; slots are independent,
         also interleaved in one pass; a reset slot is a new one; 20 rows (the two projections apart, on the
         prefill GEMM) == the kernel reference, and twenty 1-row calls within one fp16 ulp; a state wider than one
         block's tile (the extension's dn_step alone) against fp64 and over splits
  load   a geometry the conv or the step kernel cannot take is refused by name when the model loads
  B      against fp64 math on the file's weights: each stage on the native stage inputs, and the whole branch and its
         state within the precision study's local bounds (research/n5/results/q35/precision/README.md, convention a)

Fails, not skips, without the native build or the GPU. GPU: run under the measuring lock."""
import dataclasses

import pytest
import torch

import q35_dn as D

# research/n5/results/q35/precision/README.md, convention (a), per layer on shared inputs [measured there]: the
# DeltaNet branch and its state, relative to the reference's largest |element|
BRANCH_BOUND, STATE_BOUND = 3.6e-2, 9.7e-3
FP16_HALF_ULP = 2.0 ** -11  # the gated norm's output is rounded once to fp16
FP16_ULP = 2.0 ** -10  # two roundings to fp16 of one value, relative to it
OUT_STAGES = ("out", "o", "y", "S")


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return D.build(tmp_path_factory.mktemp("q35_dn"))


@pytest.fixture(scope="module")
def ref(model):
    pytest.importorskip("carthage_qlinear")
    assert torch.cuda.is_available(), "needs the GPU (ROADMAP rule 8: fail, never skip)"
    return D.KernelRef(model)


# ---- CPU: the float reference ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("li", D.DN_LAYERS)
def test_fp32_recurrence_within_the_fixture_tolerance(model, li):
    c, tol = D.Cbin(model), D.fixture_tolerance()
    g, h = D.Geo.of(c), D.rows(40, 2)
    out = {}
    for dt in (torch.float32, torch.float64):
        S, w = (t[0] for t in g.empty_state(dt))
        out[dt] = D.stages(D.float_weights(c, li, dt), h.to(dt), S, w, g)
        out[dt]["S"] = S
    for s in ("out", "o", "y"):
        assert D.rel_err(out[torch.float32][s], out[torch.float64][s]) <= tol["stream"], s
    assert D.rel_err(out[torch.float32]["S"], out[torch.float64]["S"]) <= tol["state"]


def test_state_columns_evolve_independently(model):
    """Column j of S and of the read depends on column j of v only: the kernel may tile the columns."""
    g = D.Geo.of(D.Cbin(model))
    gen = torch.Generator().manual_seed(5)
    c = torch.randn(9, g.qkv, generator=gen, dtype=torch.float64)
    beta, decay = (torch.rand(9, g.dn_value_heads, generator=gen, dtype=torch.float64) for _ in range(2))
    S = g.empty_state(torch.float64)[0][0]
    whole = D.step(c, beta, decay, S, g).reshape(9, g.dn_value_heads, g.dn_value_dim)
    v = c[:, 2 * g.dn_key_heads * g.dn_key_dim:].reshape(9, g.dn_value_heads, g.dn_value_dim)
    for j in (0, 31, g.dn_value_dim - 1):
        only = torch.zeros_like(v)
        only[:, :, j] = v[:, :, j]
        c1, S1 = torch.cat([c[:, :2 * g.dn_key_heads * g.dn_key_dim], only.reshape(9, g.z)], 1), torch.zeros_like(S)
        one = D.step(c1, beta, decay, S1, g).reshape(9, g.dn_value_heads, g.dn_value_dim)
        assert torch.equal(one[:, :, j], whole[:, :, j]) and torch.equal(S1[:, :, j], S[:, :, j])


# ---- level A: native == the kernel-backed reference ------------------------------------------------------------------
@pytest.mark.parametrize("li", D.DN_LAYERS)
def test_native_equals_the_kernel_reference_after_1_2_and_40_tokens(model, ref, tmp_path, li):
    script = [("reset", 0)] + D.chunks(li, 0, D.rows(40, 3 + li), [1, 1, 16, 16, 6])
    nat, ker = D.native(model, script, tmp_path), ref.run(script)
    for i, (a, b) in enumerate(zip(nat, ker, strict=True)):
        for s in OUT_STAGES:
            assert D.equal_bytes(a[s], b[s]), f"call {i}: {s}"
    assert float(nat[-1]["S"][0].abs().max()) > 0 and not nat[-1]["S"][1:].any()  # only the slot used holds a state


@pytest.mark.parametrize("sizes", [[1] * 16, [5, 11]])
def test_sixteen_rows_equal_any_split(model, ref, tmp_path, sizes):
    h = D.rows(16, 7)
    script = D.chunks(2, 0, h, [16]) + D.chunks(2, 1, h, sizes)
    for outs in (D.native(model, script, tmp_path), ref.run(script)):
        whole, parts = outs[0], outs[1:]
        for s in ("out", "o", "y"):
            assert D.equal_bytes(whole[s], torch.cat([o[s] for o in parts])), s
        assert D.equal_bytes(whole["S"][0], parts[-1]["S"][1]) and D.equal_bytes(whole["win"][0], parts[-1]["win"][1])


def test_twenty_rows_against_twenty_one_row_calls(model, ref, tmp_path):
    """Above 16 rows the qkv and z projections are two launches of the prefill GEMM (launch_qlinear_pair takes up to
    16 rows), whose fp16 rows differ from the GEMV's by a rounding (the engine's reassociation tier, linear.gemm.*).
    The mixer still equals the kernel reference byte for byte; against one row at a time the gates (no projection in
    them) keep their bytes and every other stage stays within one fp16 ulp of its largest element [measured at 17,
    20 and 40 rows: at most 2.7e-4, on z]."""
    h = D.rows(20, 41)
    script = D.chunks(0, 0, h, [20]) + D.chunks(0, 1, h, [1] * 20)
    nat, ker = D.native(model, script, tmp_path, rows=20), ref.run(script)
    for a, b in zip(nat, ker, strict=True):
        for s in D.STAGES + ("S", "win"):
            assert D.equal_bytes(a[s], b[s]), s
    whole, ones = nat[0], nat[1:]
    for s in D.STAGES:
        parts = torch.cat([o[s] for o in ones])
        if s in ("beta", "decay"):
            assert D.equal_bytes(whole[s], parts), s
        else:
            assert D.rel_err(whole[s], parts) < FP16_ULP, s
    assert D.rel_err(whole["S"][0], ones[-1]["S"][1]) < FP16_ULP
    assert D.rel_err(whole["win"][0], ones[-1]["win"][1]) < FP16_ULP


def test_a_state_wider_than_one_tile(ref):
    """dn_step on a geometry whose value columns do not fit one block (DK 96, DV 128: 96 + 32 at 48 KB of shared
    memory; the tiny model's 64 columns are one tile): the fp64 recurrence, and the same bytes over any split."""
    ext, tol = ref.ext, D.fixture_tolerance()
    g = D.Geo(hidden=256, dn_key_heads=2, dn_value_heads=4, dn_key_dim=96, dn_value_dim=128, dn_conv=4, eps=1e-6,
              hadamard=False)
    tile = ext.dn_step_tile(g.dn_key_heads, g.dn_key_dim, g.dn_value_heads, g.dn_value_dim)
    assert 0 < tile < g.dn_value_dim, f"one tile of {tile} columns on this device: widen the geometry"
    gen, n, kd = torch.Generator().manual_seed(17), 12, g.dn_key_heads * g.dn_key_dim
    qk = torch.nn.functional.normalize(torch.randn(n, 2 * g.dn_key_heads, g.dn_key_dim, generator=gen), dim=-1)
    c = torch.cat([qk.reshape(n, 2 * kd), torch.randn(n, g.z, generator=gen)], 1)
    c[:, :kd] *= g.dn_key_dim ** -0.5
    beta, decay = (torch.rand(n, g.dn_value_heads, generator=gen) for _ in range(2))
    S64 = g.empty_state(torch.float64)[0][0]
    want = D.step(c.double(), beta.double(), decay.double(), S64, g)

    def run(sizes):
        S, at, outs = g.empty_state(torch.float32, 2)[0].cuda(), 0, []
        for m in sizes:
            sl = torch.full((m,), 1, dtype=torch.int64, device="cuda")
            outs.append(ext.dn_step(c[at:at + m].cuda(), beta[at:at + m].cuda(), decay[at:at + m].cuda(), S, sl,
                                    g.dn_key_heads).cpu())
            at += m
        return torch.cat(outs), S.cpu()
    out, S = run([n])
    assert D.rel_err(out, want) < tol["stream"] and D.rel_err(S[1], S64) < tol["state"] and not S[0].any()
    for sizes in ([1] * n, [5, 7]):
        o2, S2 = run(sizes)
        assert D.equal_bytes(o2, out) and D.equal_bytes(S2, S), sizes


def test_slots_are_independent_also_interleaved_in_one_pass(model, ref, tmp_path):
    ha, hb = D.rows(8, 21), D.rows(8, 22)
    mixed = torch.stack([ha, hb], 1).reshape(16, -1)  # a0 b0 a1 b1 ...
    script = [("mix", 0, [0, 2] * 8, mixed)]
    apart = D.chunks(0, 0, ha, [8]) + D.chunks(0, 2, hb, [8])
    for run in (lambda s: D.native(model, s, tmp_path), ref.run):
        one, (a, b) = run(script)[0], run(apart)
        assert D.equal_bytes(one["y"][0::2], a["y"]) and D.equal_bytes(one["y"][1::2], b["y"])
        assert D.equal_bytes(one["S"], b["S"]) and D.equal_bytes(one["win"], b["win"])
        assert not one["S"][1].any() and not D.equal_bytes(one["S"][0], one["S"][2])


def test_a_reset_slot_is_a_new_one(model, ref, tmp_path):
    h = D.rows(6, 31)
    script = D.chunks(0, 1, D.rows(9, 30), [9]) + [("reset", 1)] + D.chunks(0, 1, h, [6]) + D.chunks(0, 0, h, [6])
    for outs in (D.native(model, script, tmp_path), ref.run(script)):
        again, fresh = outs[1], outs[2]
        assert D.equal_bytes(again["y"], fresh["y"]) and D.equal_bytes(fresh["S"][0], fresh["S"][1])


def test_extension_refuses_key_heads_that_do_not_divide_the_value_heads(ref):
    g = ref.g
    c = torch.zeros(1, 2 * 3 * g.dn_key_dim + g.z, device="cuda")
    gate = torch.zeros(1, g.dn_value_heads, device="cuda")
    with pytest.raises(RuntimeError, match="multiple of KH"):
        ref.ext.dn_step(c, gate, gate, torch.zeros(1, g.dn_value_heads, g.dn_key_dim, g.dn_value_dim, device="cuda"),
                        torch.tensor([0], device="cuda"), 3)


# ---- load: the kernels' limits are checked before any launch -----------------------------------------------------------
def test_load_refuses_a_conv_kernel_the_conv_cannot_take(tmp_path):
    """Nine taps pass the header's check; the engine refuses them at load, not after a pass has started."""
    model = D.build(tmp_path, dataclasses.replace(D.TINY, conv=9))
    assert "conv 9): the conv kernel takes 2 to 8 taps" in D.load_refusal(model, tmp_path)


def test_load_refuses_a_key_dimension_without_a_tile(ref, tmp_path):
    """A key dimension that leaves no warp of state columns in a block's shared memory (512 at 48 KB): refused at
    load, where the step used to refuse after the conv had advanced the slot's window."""
    tiny = dataclasses.replace(D.TINY, key_dim=512)
    if ref.ext.dn_step_tile(tiny.key_heads, tiny.key_dim, tiny.value_heads, tiny.value_dim):
        pytest.skip("this device's shared memory holds a tile of a 512-wide key")
    model = D.build(tmp_path, tiny)
    assert "no room for one warp of state columns" in D.load_refusal(model, tmp_path)


# ---- level B: against fp64 on the file's weights ---------------------------------------------------------------------
@pytest.mark.parametrize("li", D.DN_LAYERS)
def test_step_and_gated_norm_against_fp64_on_shared_inputs(model, tmp_path, li):
    c, tol = D.Cbin(model), D.fixture_tolerance()
    g, P = D.Geo.of(c), D.float_weights(c, li, torch.float64)
    nat = D.native(model, D.chunks(li, 0, D.rows(16, 11 + li), [16]), tmp_path)[0]
    S = g.empty_state(torch.float64)[0][0]
    out = D.step(nat["c"].double(), nat["beta"].double(), nat["decay"].double(), S, g)  # on the native conv and gates
    assert D.rel_err(nat["out"], out) <= tol["stream"] and D.rel_err(nat["S"][0], S) <= tol["state"]
    o = D.gated_norm(P, nat["out"].double(), nat["z"].double(), g)                      # on the native read and z
    assert D.rel_err(nat["o"], o) <= tol["stream"] + FP16_HALF_ULP


@pytest.mark.parametrize("li", D.DN_LAYERS)
def test_branch_and_state_within_the_precision_bounds(model, tmp_path, li):
    c = D.Cbin(model)
    g, P, h = D.Geo.of(c), D.float_weights(c, li, torch.float64), D.rows(40, 41 + li)
    nat = D.native(model, D.chunks(li, 0, h, [16, 16, 8]), tmp_path)
    S, w = (t[0] for t in g.empty_state(torch.float64))
    y = D.oracle_mix(P, h.double(), S, w, g)
    assert D.rel_err(torch.cat([o["y"] for o in nat]), y) <= BRANCH_BOUND
    assert D.rel_err(nat[-1]["S"][0], S) <= STATE_BOUND
