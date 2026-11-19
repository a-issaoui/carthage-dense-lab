"""N5 G614 (b): the chunk-parallel Gated DeltaNet step for prefill (kernels/carthage_deltanet.cu dn_chunk_kernel), the
reassociation of dn_step_kernel's serial walk over a pass's whole grid chunks.

  fp64   the chunked kernel and the serial kernel against an fp64 evaluation of the serial recurrence, on the tiny
         model's DeltaNet shape (2 key heads under 4 value heads, dims 32 / 64) and on KAT's (16 / 32, dims 128), at 1,
         C - 1, C, C + 1, 512 and 4,096 rows, from a nonzero state and on and off the chunk grid: the reads and the final
         state; the conv window beside them. The chunked kernel's error stays within twice the serial kernel's plus
         the floor of one fp32 accumulation (ERR_FLOOR); fewer than C rows are the serial kernel's bytes.
  math   the chunked form in fp64 (chunk_ref, this file) equals the serial recurrence to fp64 rounding; its mutants
         (the decay dropped inside a chunk, beta applied twice) part from it by orders of magnitude, and the kernel
         sits on the clean form, not on a mutant
  model  the tiny and the wide fixtures of tests/test_q35_prefill.py: the kernel reference with the engine's selection
         (tests/q35_model_ref.py dn_chunked) against the all-serial one: the same tokens over a chunked prefill and a
         serial decode (on wide, up to a tie), logits within RATIO x the accepted GEMM / GEMV reassociation's; the
         native engine equals the chunked reference byte for byte

Stage 5's canonical rule with the chunk grid (a row's class includes whether its grid chunk lay whole in its pass) is
tests/test_q35_prefill.py's split matrix and test_the_chunk_grid_is_absolute. Fails, not skips, without the GPU or the
builds. GPU: run under tools/measuring_lock.py run --."""
import functools
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
import torch

import q35_dn as D
import test_q35_prefill as P
from q35_model_ref import ModelRef
from test_native_q35_tiny import reference

GEOS = {
    "tiny": D.Geo(hidden=256, dn_key_heads=2, dn_value_heads=4, dn_key_dim=32, dn_value_dim=64, dn_conv=4, eps=1e-6,
                  hadamard=False),
    "kat": D.Geo(hidden=2048, dn_key_heads=16, dn_value_heads=32, dn_key_dim=128, dn_value_dim=128, dn_conv=4,
                 eps=1e-6, hadamard=False),
}
U32 = 2.0 ** -24  # fp32 unit roundoff
ROW_CLASS = 16  # kernels/carthage_deltanet.cu DN_ROW_CLASS: a pass of at most 16 rows keeps the serial step (G432)
# both chunk lengths the kernel has, forced (dn_step's chunk argument): this GPU selects one of them for a geometry,
# another GPU may select the other, so the numerical tests check both specialisations
FORCED = (16, 32)


def err_floor(g: D.Geo, chunk: int) -> float:
    """One fp32 evaluation's accumulation floor relative to the largest element: the longest chain of dependent
    roundings per chunk is about 2 DK (the two key dots of a serial step) or DK + 2 C (k . s0, the substitution and
    the read), each step at most one unit roundoff (Higham's gamma_m ~ m u). Covers the cases where the serial kernel's
    own error is near 0 (one row)."""
    return 4 * (2 * g.dn_key_dim + 2 * chunk) * U32


def ext():
    assert torch.cuda.is_available(), "needs the GPU (ROADMAP rule 8: fail, never skip)"
    import carthage_qlinear as e
    return e


def chunk_len(g: D.Geo) -> int:
    c = ext().dn_chunk_rows(g.dn_key_heads, g.dn_key_dim, g.dn_value_heads, g.dn_value_dim)
    assert c in (16, 32), c
    return c


@functools.lru_cache(maxsize=None)
def inputs(name: str, n: int, seed: int = 3) -> Dict[str, torch.Tensor]:
    """n rows of one slot in the shapes the step sees: c from the extension's dn_conv on random fp16 projections (q and
    k L2-normalised, q / sqrt(DK)), beta in (0, 1), decays from about 0.04 to 0.97 (exp(-exp(a) softplus(x)) with a
    per-head strength), a nonzero starting state S0, and the conv window the pass leaves."""
    g, e = GEOS[name], ext()
    gen = torch.Generator().manual_seed(seed + n)
    pre = torch.randn(n, g.qkv, generator=gen).half().cuda()
    w = (0.5 * torch.randn(g.qkv, g.dn_conv, generator=gen)).cuda()
    win = torch.zeros(1, g.qkv, g.dn_conv - 1, device="cuda")
    slot = torch.zeros(n, dtype=torch.int64, device="cuda")
    c = e.dn_conv(pre, w, win, slot, g.dn_key_heads, g.dn_key_dim, g.dn_value_heads, g.dn_value_dim)
    strength = torch.linspace(-2.0, 1.5, g.dn_value_heads).exp()
    decay = torch.exp(-strength * torch.nn.functional.softplus(torch.randn(n, g.dn_value_heads, generator=gen)))
    beta = torch.sigmoid(torch.randn(n, g.dn_value_heads, generator=gen))
    S0 = 0.1 * torch.randn(g.dn_value_heads, g.dn_key_dim, g.dn_value_dim, generator=gen)
    return {"c": c, "beta": beta.cuda(), "decay": decay.cuda(), "S0": S0, "win": win.cpu(), "pre": pre.cpu()}


@functools.lru_cache(maxsize=None)
def fp64_serial(name: str, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """The serial recurrence in fp64 (tests/q35_dn.py step) on the same inputs: the reads and the final state."""
    x, g = inputs(name, n), GEOS[name]
    S = x["S0"].double()
    out = D.step(x["c"].double().cpu(), x["beta"].double().cpu(), x["decay"].double().cpu(), S, g)
    return out, S


def run(name: str, n: int, pos0: int = -1, chunk: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """The extension's dn_step on slot 1 of two: pos0 < 0 the serial kernel; chunk > 0 the chunked kernel forced."""
    x, g = inputs(name, n), GEOS[name]
    S = torch.zeros(2, g.dn_value_heads, g.dn_key_dim, g.dn_value_dim, device="cuda")
    S[1] = x["S0"].cuda()
    slot = torch.ones(n, dtype=torch.int64, device="cuda")
    out = ext().dn_step(x["c"], x["beta"], x["decay"], S, slot, g.dn_key_heads, pos0, chunk)
    torch.cuda.synchronize()
    S = S.cpu()
    assert not S[0].any()  # the other slot is untouched
    return out.cpu(), S[1]


def chunk_ref(c: torch.Tensor, beta: torch.Tensor, decay: torch.Tensor, S: torch.Tensor, g: D.Geo, C: int, p0: int,
              mutant: str = "") -> torch.Tensor:
    """The chunked form of kernels/carthage_deltanet.cu's derivation in c's dtype (fp64 here), with its absolute
    grid: the rows before the first whole chunk of [p0, p0 + n) and after the last take the serial step. S [VH, DK, DV]
    is updated in place. mutant: "no_decay" drops the decay inside a chunk (D = 1), "beta_twice" applies beta twice
    to the chunk's new values."""
    n, KH, VH, DK = c.shape[0], g.dn_key_heads, g.dn_value_heads, g.dn_key_dim
    rep = VH // KH
    head = min(n, (C - p0 % C) % C)
    nch = (n - head) // C
    if nch == 0:
        head = n
    outs = [D.step(c[:head], beta[:head], decay[:head], S, g)] if head else []
    for ch in range(nch):
        r = slice(head + ch * C, head + (ch + 1) * C)
        q = c[r, :KH * DK].reshape(C, KH, DK).repeat_interleave(rep, 1).transpose(0, 1)  # [VH, C, DK]
        k = c[r, KH * DK:2 * KH * DK].reshape(C, KH, DK).repeat_interleave(rep, 1).transpose(0, 1)
        v = c[r, 2 * KH * DK:].reshape(C, VH, g.dn_value_dim).transpose(0, 1)               # [VH, C, DV]
        gt, bt = decay[r].T, beta[r].T                                                      # [VH, C]
        L = gt.log().cumsum(1)
        Dm = torch.tril((L[:, :, None] - L[:, None, :]).exp())                              # D[i][j], j <= i
        if mutant == "no_decay":
            Dm = torch.tril(torch.ones_like(Dm))
        G = L.exp()
        bw = bt * bt if mutant == "beta_twice" else bt
        A = torch.tril(bt[:, :, None] * Dm * (k @ k.transpose(1, 2)), -1)
        w = bw[:, :, None] * (v - G[:, :, None] * (k @ S))
        eye = torch.eye(C, dtype=c.dtype).expand_as(A)
        u = torch.linalg.solve_triangular(eye + A, w, upper=False, unitriangular=True)
        o = G[:, :, None] * (q @ S) + (Dm * (q @ k.transpose(1, 2))) @ u
        S.mul_(G[:, -1, None, None]).add_(k.transpose(1, 2) @ (Dm[:, -1, :, None] * u))
        outs.append(o.transpose(0, 1).reshape(C, VH * g.dn_value_dim))
    if nch and head + nch * C < n:
        t = slice(head + nch * C, n)
        outs.append(D.step(c[t], beta[t], decay[t], S, g))
    return torch.cat(outs)


# ---- fp64: the chunked and the serial kernels against the serial recurrence ------------------------------------------

ERRORS: List[str] = []


def row_counts(C: int) -> List[int]:
    return [1, C - 1, C, C + 1, 512, 4096]


@pytest.mark.parametrize("C", FORCED)
@pytest.mark.parametrize("name", list(GEOS))
@pytest.mark.parametrize("which", range(6))
def test_chunked_against_fp64_within_the_serial_kernels_error(name, which, C):
    """The chunked kernel forced at C (16 and 32), at p0 0 (on the grid) and 7 (a head and a tail of serial rows):
    the reads and S within 2 x the serial kernel's error against fp64 + err_floor; under C rows the chunked kernel
    is the serial bytes. The launcher's own selection equals the forced kernel at the length it selects."""
    g = GEOS[name]
    n = row_counts(C)[which]
    want, S64 = fp64_serial(name, n)
    so, sS = run(name, n)
    s_err = (D.rel_err(so, want), D.rel_err(sS, S64))
    floor = err_floor(g, C)
    for p0 in (0, 7):
        co, cS = run(name, n, p0, C)
        c_err = (D.rel_err(co, want), D.rel_err(cS, S64))
        ERRORS.append(f"{name} n={n} p0={p0}: out chunked {c_err[0]:.2e} serial {s_err[0]:.2e}; "
                      f"S chunked {c_err[1]:.2e} serial {s_err[1]:.2e}")
        print(ERRORS[-1])
        for ce, se in zip(c_err, s_err, strict=True):
            assert ce <= 2 * se + floor, (ce, se, floor)
        head = min(n, (C - p0 % C) % C)
        if (n - head) // C == 0:  # no whole grid chunk in [p0, p0 + n): the serial walk, its bytes
            assert D.equal_bytes(co, so) and D.equal_bytes(cS, sS)
        # the launcher's own selection (chunk 0): the forced kernel at its chunk length, or serial below C rows and
        # in the row class (at most ROW_CLASS rows)
        if C == chunk_len(g):
            lo, lS = run(name, n, p0)
            chunked = n >= C and n > ROW_CLASS
            assert D.equal_bytes(lo, co if chunked else so) and D.equal_bytes(lS, cS if chunked else sS)


@pytest.mark.parametrize("C", FORCED)
@pytest.mark.parametrize("name", list(GEOS))
def test_the_chunk_grid_is_absolute_in_the_kernel(name, C):
    """At C = 16 and 32 (forced), one pass of rows [100, 612) against two passes split on the grid ([100, 192) +
    [192, 612)): the same bytes in every read and in S (the chunks are the grid's, whatever pass holds them); split
    off it at 200: the reads of the grid chunk [192, 192 + C) move (walked serially) and nothing before them. A grid
    counted from each pass's first row would part already at 192."""
    g = GEOS[name]
    e, n, at = ext(), 512, 100
    assert 192 % C == 0 and 200 % C and (192 - at) % C
    x = inputs(name, n)

    def passes(cuts):
        S = torch.zeros(1, g.dn_value_heads, g.dn_key_dim, g.dn_value_dim, device="cuda")
        S[0] = x["S0"].cuda()
        outs, bounds = [], [0, *[c - at for c in cuts], n]
        for a, b in zip(bounds, bounds[1:], strict=False):
            slot = torch.zeros(b - a, dtype=torch.int64, device="cuda")
            outs.append(e.dn_step(x["c"][a:b], x["beta"][a:b], x["decay"][a:b], S, slot, g.dn_key_heads, at + a, C))
        return torch.cat(outs).cpu(), S.cpu()
    one, S1 = passes([])
    on, S2 = passes([192])
    off, _ = passes([200])
    assert D.equal_bytes(on, one) and D.equal_bytes(S2, S1)
    moved = (off != one).any(1).nonzero().flatten().tolist()
    assert moved and min(moved) >= 192 - at and any(r < 192 + C - at for r in moved), moved[:4]


@pytest.mark.parametrize("bad", [8, 64, -16, 2 ** 32 + 16, 2 ** 32 + 32])
def test_the_extension_refuses_a_chunk_length_the_kernel_has_not(bad):
    """chunk is checked as the 64-bit value, before any narrowing: 2^32 + 16 is not 16. 0 (the selection), 16 and
    32 are the only lengths; the state is untouched by a refused call."""
    g, x = GEOS["tiny"], inputs("tiny", 64)
    S = torch.zeros(1, g.dn_value_heads, g.dn_key_dim, g.dn_value_dim, device="cuda")
    slot = torch.zeros(64, dtype=torch.int64, device="cuda")
    with pytest.raises(RuntimeError, match="chunk must be 0, 16 or 32"):
        ext().dn_step(x["c"], x["beta"], x["decay"], S, slot, g.dn_key_heads, 0, bad)
    assert not S.any()


def test_only_the_first_position_is_read_and_a_huge_one_does_not_overflow():
    """The kernel reads pos[0] only (the pass's rows are consecutive): dn_step stages one element, so pos0 = 2^63 - 1
    with 64 rows does not overflow pos0 + M. Its grid offset is (2^63 - 1) % 16 = 15 (and % 32 = 31): the bytes are
    those of pos0 15 and 31 at the same chunk length."""
    big = 2 ** 63 - 1
    for C in FORCED:
        on, oS = run("tiny", 64, big, C)
        want, wS = run("tiny", 64, big % C, C)
        assert D.equal_bytes(on, want) and D.equal_bytes(oS, wS)
    lo, lS = run("tiny", 64, big)  # the selection
    so, sS = run("tiny", 64, big % chunk_len(GEOS["tiny"]))
    assert D.equal_bytes(lo, so) and D.equal_bytes(lS, sS)


def test_a_geometry_without_value_or_key_heads_has_no_chunked_path():
    """dn_chunk_rows gives 0 (no chunked path) for VH = 0 and KH = 0 (0 % KH == 0 would otherwise pass the VH % KH
    check); a negative count is refused before it, by the op's int check."""
    e = ext()
    assert e.dn_chunk_rows(2, 32, 4, 64) in FORCED  # the tiny geometry, as a control
    assert e.dn_chunk_rows(1, 32, 0, 64) == 0 and e.dn_chunk_rows(0, 32, 4, 64) == 0
    for bad in ((2, 32, -2, 64), (-1, 32, 4, 64)):
        with pytest.raises(RuntimeError):
            e.dn_chunk_rows(*bad)


def test_the_conv_window_is_the_pass_s_last_rows():
    """dn_step does not touch the window; the window the pass leaves (dn_conv) is its last conv - 1 projections."""
    for name in GEOS:
        x = inputs(name, 512)
        assert D.equal_bytes(x["win"][0], x["pre"][-(GEOS[name].dn_conv - 1):].float().T.contiguous())


@pytest.mark.parametrize("C", FORCED)
def test_a_decay_that_underflows_to_zero(C):
    """Rows whose decay is exactly 0 (a decay of exp(-large) in fp32), at C = 16 and 32: no 0 / 0 in the chunked
    form, the state restarts there; within the bound of the serial kernel."""
    name, n = "tiny", 96
    g, x = GEOS[name], inputs(name, n)
    decay = x["decay"].clone()
    decay[[5, 40, 41, 70]] = 0.0
    S = torch.zeros(1, g.dn_value_heads, g.dn_key_dim, g.dn_value_dim, device="cuda")
    S2 = S.clone()
    slot = torch.zeros(n, dtype=torch.int64, device="cuda")
    e = ext()
    co = e.dn_step(x["c"], x["beta"], decay, S, slot, g.dn_key_heads, 0, C).cpu()
    so = e.dn_step(x["c"], x["beta"], decay, S2, slot, g.dn_key_heads).cpu()
    S64 = torch.zeros(g.dn_value_heads, g.dn_key_dim, g.dn_value_dim, dtype=torch.float64)
    want = D.step(x["c"].double().cpu(), x["beta"].double().cpu(), decay.double().cpu(), S64, g)
    assert torch.isfinite(co).all() and torch.isfinite(S).all()
    assert D.rel_err(co, want) <= 2 * D.rel_err(so, want) + err_floor(g, C)
    assert D.rel_err(S.cpu()[0], S64) <= 2 * D.rel_err(S2.cpu()[0], S64) + err_floor(g, C)


# ---- math: the derivation in fp64, and its mutants --------------------------------------------------------------------


@pytest.mark.parametrize("C", FORCED)
@pytest.mark.parametrize("name", list(GEOS))
def test_the_chunked_form_is_the_serial_recurrence_and_the_mutants_are_not(name, C):
    """chunk_ref in fp64 equals the serial recurrence to fp64 rounding (the derivation is exact); the kernel forced
    at C (16 and 32) sits on it within the fp32 bound, and each mutant is farther from the kernel than the bound by
    orders of magnitude."""
    g = GEOS[name]
    n, p0 = 3 * C + 9, 7
    x = inputs(name, n)
    args = (x["c"].double().cpu(), x["beta"].double().cpu(), x["decay"].double().cpu())
    want, S64 = fp64_serial(name, n)
    S = x["S0"].double()
    clean = chunk_ref(*args, S, g, C, p0)
    assert D.rel_err(clean, want) < 1e-12 and D.rel_err(S, S64) < 1e-12
    co, cS = run(name, n, p0, C)
    so, sS = run(name, n)
    bound = 2 * D.rel_err(so, want) + err_floor(g, C)
    assert D.rel_err(co, clean) <= bound and D.rel_err(cS, S) <= 2 * D.rel_err(sS, S64) + err_floor(g, C)
    for mutant in ("no_decay", "beta_twice"):
        Sm = x["S0"].double()
        bad = chunk_ref(*args, Sm, g, C, p0, mutant)
        print(f"{name} {mutant}: {D.rel_err(bad, want):.2e} against the bound {bound:.2e}")
        assert D.rel_err(co, bad) > 100 * bound and D.rel_err(Sm, S64) > 100 * bound, mutant


# ---- model: the tiny and wide fixtures, chunked prefill against the all-serial reference ------------------------------

N_MODEL = 2 * P.R + 77  # two whole R-row pieces and a 77-row tail: whole chunks, then a few serial rows
TOKENS = 16
# The logits bound is the engine's accepted reassociation of the same rows: the all-serial reference over passes of
# 16 rows (the row class: the GEMV) against the same in the engine's pieces (the GEMM). The chunked step may move the
# logits by at most RATIO times that [measured at N_MODEL rows: 1.89e-2 against 2.44e-2 on tiny, 1.86e-2 against
# 1.89e-2 on wide].
RATIO = 1.25


@pytest.fixture(scope="module", params=["tiny", "wide"])
def model(request, tmp_path_factory) -> Path:
    return P.build(tmp_path_factory.mktemp(f"dnchunk_{request.param}"), P.q35_dn.TINY if request.param == "tiny"
                   else P.WIDE)


def worst(a: List[torch.Tensor], b: List[torch.Tensor]) -> float:
    return max(D.rel_err(x, y) for x, y in zip(a, b, strict=True))


def test_chunked_prefill_then_serial_decode_gives_the_all_serial_tokens(model):
    """(c) and (d): N_MODEL prompt rows in the engine's pieces, then 15 decoded one-row passes (the serial step on the
    state the chunked prefill left), against the all-serial reference:
      - fed the serial run's tokens, every row's logits within RATIO x the row-class reassociation's difference;
      - free-running, the same tokens on the tiny fixture. On the wide one (random weights, near-flat logits: G545's
        48-row expert path flips a token there too) the tokens agree until the first step whose serial top-2 margin
        is below the measured logit difference, a tie at this precision, and nowhere before it;
      - the states differ (the chunked path ran); the native session equals the chunked reference in tokens, logits
        digest and state digest."""
    ids = P.ids_of(model, N_MODEL)
    pieces = [ids[a:a + k] for a, k in P.pieces(0, N_MODEL)]
    rows16 = [ids[a:a + k] for a, k in P.pieces(0, N_MODEL, 16)]
    se, se_rows = reference(ModelRef(model, P.LONG, dn_chunked=False), pieces, tokens=TOKENS)
    _, ch_rows = reference(ModelRef(model, P.LONG), pieces, forced=se["tok"], tokens=TOKENS)
    _, r16_rows = reference(ModelRef(model, P.LONG, dn_chunked=False), rows16, forced=se["tok"], tokens=TOKENS)
    diff, accepted = worst(ch_rows, se_rows), worst(r16_rows, se_rows)
    print(f"{model.parent.name}: logits chunked against serial {diff:.2e}, row class against pieces {accepted:.2e}")
    assert 0 < diff <= RATIO * accepted
    ch, _ = reference(ModelRef(model, P.LONG), pieces, tokens=TOKENS)
    assert len(set(se["tok"])) > 1 and ch["state"] != se["state"]
    if "dnchunk_wide" not in str(model):
        assert ch["tok"] == se["tok"]
    else:
        first = next((i for i, (a, b) in enumerate(zip(ch["tok"], se["tok"], strict=True)) if a != b), None)
        if first is not None:
            top = se_rows[first].float().sort(descending=True).values
            margin = float((top[0] - top[1]) / se_rows[first].float().abs().max())
            print(f"wide: first token difference at step {first}, serial margin {margin:.1e} against {diff:.1e}")
            assert margin < diff
    nat = P.as_reference(P.session(model, [P.line(ids, TOKENS)])[0])
    assert nat == ch
