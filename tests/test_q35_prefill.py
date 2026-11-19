"""N35 stage 5, package P2 (research/n5/plans/2026-11-18_kat_stage5_native_prefill.md, P2 and review rounds 1 and 2):
canonical cuts and the row-invariance record of the qwen3_5_moe prefill, on three fixtures of tests/q35_dn.py's family
(Gated DeltaNet, gated attention, Gated DeltaNet; a gated shared expert in every layer), converted with a RoPE table
long enough for passes of R = 512 rows:

  tiny   tests/q35_dn.py TINY (hidden 256): the fixture the kernel reference (tests/q35_model_ref.py) is held on
  wide   hidden 1,024, head and DeltaNet dims 128 as KAT's, 8 experts (N5 G545: GEMV and GEMM round differently on it;
         a 48-row pass on the batched expert path changes a token against its sub-chunks)
  katt   tiny with KAT's gated attention (16 heads over 2 KV heads, head dim 256, 64 rotated): its passes above 16
         rows take PA2 (G614 a), whose row bytes depend on the row's position and the cache only, so the classes hold

What a row's bytes depend on, measured here on both: the class of the pass it runs in, and nothing else of that pass.

  row     1..16 rows: every kernel row-wise (the GEMV, the decode attention, moe.rows_hg1): a row equals itself
          computed alone (T1, G432: any split into passes of <= 16 rows equals decode-only)
  mid     17..47 rows: the mixers' projections on the GEMM (mixer.deltanet, mixer.attention), the experts in 16-row
          sub-chunks (moe.subchunk16)
  batch   48 rows or more (CARTHAGE_MOE_BATCH_MIN): the GEMM, and the experts on moe.batch_path

Since N5 G614 b a row's class also says whether the DeltaNet step took it chunk-parallel: its chunk of the absolute
grid of dn_chunk(model) positions lay whole in its pass (kernels/carthage_deltanet.cu dn_chunk_kernel); the other rows take
the serial step. An R-row piece at a multiple of R is all whole chunks.

Two passes of the same class give a row the same bytes whatever their sizes, cuts, positions or groups (T2, T3 and the
split matrix of review round 2 item 5: R - 1, R, R + 1, threshold - 1, threshold, threshold + 1, an odd tail, 2R and a
continuation that the aligned cut puts in the mid class). Rows of different classes differ (the detector's control,
T4). Prefill, decode, then extend is served from row 0 (no snapshot before stage 6 P1: the request's reused-row count
is 0, the only restore / replay counter that exists) and equals the one-shot prefill; continuing the decode-written
state in place does not (round 1 rule 1). Arm A (round 2 item 1) is the row class end to end: no kernel above 16 rows
launches in it [nsys]. Faults (round 2 item 3): CARTHAGE_TEST_FAULT's sites in the row path, after a batched group,
and a cancel between groups, each followed by a clean request equal to a cold engine; the batched path itself has no
fault site (strict xfail, a register candidate). T5: the launches and syncs of 2- to 512-row passes on the tiny
model [nsys] against tools/carthage_cost/moe.py prefill_pass [calc], exact for every pass with a batched pass's
routes, the 2..16-row branch counted as moe.rows_hg1 (FIXES G608 b). Wide batched passes equal the kernel
reference in tokens, logits and the state; the split_combine reference (the batched combine rounded apart, not one
FMA) does not in the state.

Fails, not skips, without the native build, the extensions or nsys. GPU: run under tools/measuring_lock.py run --."""
import dataclasses
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest
import torch

import q35_dn
from q35_model_ref import ModelRef
from test_native_q35_tiny import LOGITS_REL, environment, line, moe_streams, reference

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import convert_q35 as cq  # noqa: E402
from carthage_cost import moe  # noqa: E402

EXE = ROOT / "build/carthage-native"
CHILD = ROOT / "tests/q35_serving_child.py"
P12 = ROOT / "research/n5/results/n35/p12"
R = 512  # the C ABI's FRESH_CHUNK and the session's largest pass (max_rows_): the shipped piece
THRESHOLD = moe.BATCH_MIN  # 48: engine.h moe_batch_min_
# the DeltaNet step's chunk lengths (kernels/carthage_deltanet.cu dn_chunk_rows: of these, the one with more resident
# blocks per SM on the device): a model's own is dn_chunk(model), the extension's answer for its geometry
DN_CHUNKS = (16, 32)
GRID = 32  # a multiple of every DN_CHUNKS entry: a cut at a multiple of it is on the grid whatever the device's
LONG = 1664  # the fixtures' RoPE table and every engine's max_len: three pieces of R, a tail and the decoded tokens
TOKENS = 9
WIDE = dataclasses.replace(q35_dn.TINY, hidden=1024, heads=8, kv_heads=2, head_dim=128, inter=512, experts=8,
                           key_heads=4, value_heads=8, key_dim=128, value_dim=128, vocab=256)
KATT = dataclasses.replace(q35_dn.TINY, heads=16, kv_heads=2, head_dim=256)
Run = Dict[str, Any]


def build(d: Path, tiny: q35_dn.Tiny) -> Path:
    tiny.write_checkpoint(d / "ckpt")
    cq.convert(str(d / "ckpt"), str(d / "model.cbin"), max_len=LONG, threads=1)
    return d / "model.cbin"


@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> Path:
    return build(tmp_path_factory.mktemp("q35long"), q35_dn.TINY)


@pytest.fixture(scope="module")
def wide(tmp_path_factory) -> Path:
    return build(tmp_path_factory.mktemp("q35wide"), WIDE)


@pytest.fixture(scope="module")
def katt(tmp_path_factory) -> Path:
    return build(tmp_path_factory.mktemp("q35katt"), KATT)


@pytest.fixture(scope="module", params=["tiny", "wide", "katt"])
def model(request) -> Path:
    return request.getfixturevalue(request.param)


def ids_of(model: Path, n: int, seed: int = 7) -> List[int]:
    v = WIDE.vocab if "q35wide" in str(model) else q35_dn.TINY.vocab
    return [(seed + 13 * i + (i * i) % 11) % v for i in range(n)]


def session(model: Path, lines: Sequence[str], chunk: int = R, stderr: Optional[List[str]] = None,
            **env: str) -> List[Run]:
    """test_native_q35_tiny.session at max_len LONG: per command {"tok", "logits", "state"}."""
    assert EXE.is_file(), "native build missing (make native)"
    p = subprocess.run([str(EXE), "session", str(model), "1", str(LONG), str(chunk)], input="\n".join(lines) + "\n",
                       capture_output=True, text=True, timeout=300, env=environment(CARTHAGE_GATE_DIGEST="1", **env))
    assert p.returncode == 0, p.stdout[-1000:] + p.stderr[-2000:]
    if stderr is not None:
        stderr.append(p.stderr)
    out = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
    assert len(out) == 2 * sum(ln[0] in "GC" for ln in lines), p.stdout[-1000:]
    return [{"tok": a["tok"], "logits": b["logits_fnv64"], "state": b["kv_fnv64"]}
            for a, b in zip(out[0::2], out[1::2], strict=True)]


def split(model: Path, ids: List[int], cuts: Sequence[int], tokens: int = TOKENS, chunk: int = R, **env: str) -> Run:
    """The prompt as one G line and C lines at the cuts (each an in-place continuation, align = true), then tokens
    decoded: the last command's run."""
    bounds = [0, *cuts, len(ids)]
    lines = [line(ids[a:b], tokens if b == len(ids) else 1, "C" if a else "G")
             for a, b in zip(bounds, bounds[1:], strict=False)]
    return session(model, lines, chunk, None, **env)[-1]


def as_reference(run: Run) -> Run:
    """A session run in test_native_q35_tiny.reference's form (each digest in a list)."""
    return {"tok": run["tok"], "logits": [run["logits"]], "state": [run["state"]]}


def pieces(start: int, n: int, chunk: int = R, align: bool = True) -> List[Tuple[int, int]]:
    """Engine::prefill_rows' cut of n rows appended at `start` (native/engine_forward.cu): (position, rows)."""
    out: List[Tuple[int, int]] = []
    at = 0
    while at < n:
        k = min(chunk, n - at)
        if align:
            k = min(k, chunk - (start + at) % chunk)
        out.append((start + at, k))
        at += k
    return out


def kind(rows: int, threshold: int = THRESHOLD) -> str:
    """A pass's class: what a row's bytes depend on (the module docstring)."""
    return "row" if rows <= moe.GEMV_MAXM else "mid" if rows < threshold else "batch"


def dn_chunk(model: Path) -> int:
    """The engine's chunk length for the model's DeltaNet geometry on this device (the extension's dn_chunk_rows)."""
    import carthage_qlinear as ext
    from q35_tiny import Cbin
    g = Cbin(model).config
    c = ext.dn_chunk_rows(g["dn_key_heads"], g["dn_key_dim"], g["dn_value_heads"], g["dn_value_dim"])
    assert c in DN_CHUNKS, c
    return c


def classes(schedule: Sequence[Tuple[int, int]], chunk: int) -> List[Tuple[str, bool]]:
    """Every row's class under a schedule of (position, rows) passes, in position order: its pass's kind, and whether
    the DeltaNet step took it chunk-parallel (N5 G614 b: its grid chunk [floor(p / chunk) chunk, + chunk) of the
    absolute grid lies whole in its pass, and the pass is not of the row class; every other row takes the serial
    step)."""
    out = []
    for at, n in sorted(schedule):
        for p in range(at, at + n):
            first = p // chunk * chunk
            out.append((kind(n), chunk > 0 and kind(n) != "row" and first >= at and first + chunk <= at + n))
    return out


def schedule(n: int, cuts: Sequence[int], chunk: int = R) -> List[Tuple[int, int]]:
    """The passes of split(): the first call from row 0, each later one aligned at its own start."""
    bounds = [0, *cuts, n]
    return [p for a, b in zip(bounds, bounds[1:], strict=False) for p in pieces(a, b - a, chunk)]


# ---------------------------------------------------------------- T1 (G432): the row class equals decode-only


T1_N = 45
T1_SPLITS = {"one": [], "two": [23], "five": [7, 16, 25, 38]}


@pytest.mark.parametrize("cuts", T1_SPLITS.values(), ids=T1_SPLITS.keys())
def test_t1_passes_of_at_most_16_rows_equal_decode_only(model, cuts):
    """A 45-row prompt at chunk 16 in 1, 2 and 5 calls cut off the grid, then 9 tokens: tokens, the last call's logits
    digest and the state digest equal the same rows as 45 one-row passes (G432's test: byte_identical)."""
    ids = ids_of(model, T1_N)
    single = split(model, ids, list(range(1, T1_N)), chunk=16)
    assert len(set(single["tok"])) > 1
    assert split(model, ids, cuts, chunk=16) == single


def test_t1_the_comparison_sees_a_conv_window_not_carried(tiny):
    """The mutant (tests/q35_model_ref.py drop_window: every pass after the first starts on a zeroed conv window):
    fed the two-call schedule it parts from the engine; the clean reference fed the same passes equals it."""
    ids = ids_of(tiny, T1_N)
    passes = [ids[a:b] for a, b in zip([0, 16, 23, 32], [16, 23, 32, T1_N], strict=True)]  # chunk 16, cut 23, aligned
    got = as_reference(split(tiny, ids, [23], chunk=16))
    assert reference(ModelRef(tiny, LONG), passes, tokens=TOKENS)[0] == got
    bad = reference(ModelRef(tiny, LONG, "drop_window"), passes, tokens=TOKENS)[0]
    assert bad["state"] != got["state"] and bad["logits"] != got["logits"]


# ------------------------------------------------------- arm A by kernels (round 2 item 1): no >16-row kernel runs


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


nc = _load("p12_nsys_counts_s5", P12 / "nsys_counts.py")


def traced(model: Path, tmp: Path, name: str, lines: Sequence[str], chunk: int = R, **env: str) -> Dict[str, Any]:
    """One session under nsys (research/n5/results/n35/p12/nsys_counts.py's commands): its counts, its kernels
    ({base name: launches}) and its stderr. The GEMV choice cache is the caller's (XDG_CACHE_HOME in env)."""
    nsys = shutil.which("nsys")
    assert nsys, "nsys not found"  # fail, not skip (ROADMAP V7)
    rep = str(tmp / name)
    cmd = nc.profile_argv(rep, [str(EXE), "session", str(model), "1", str(LONG), str(chunk)])
    p = subprocess.run(cmd, input="".join(ln + "\n" for ln in lines), capture_output=True, text=True, timeout=600,
                       env=environment(**env))
    assert p.returncode == 0, p.stderr[-2000:]
    assert "(timed)" not in p.stderr, "a traced load tuned the GEMV: warm the cache first (N5 G589)"
    out = [subprocess.run(nc.stats_argv(rep + ".nsys-rep", r), capture_output=True, text=True, check=True).stdout
           for r in nc.REPORTS]
    return {**nc.counts(out[0], out[1], allow_none=True), "kernels": nc.kernel_instances(out[1]) if "Time" in out[1]
            and "cudaLaunchKernel" in out[0] else {}, "stderr": p.stderr}


@pytest.fixture(scope="module")
def nsys_env(tiny, tmp_path_factory) -> Dict[str, str]:
    """A GEMV choice cache of the module's own, warmed by one untraced load (N5 G589: a cold load times candidates)."""
    env = {"XDG_CACHE_HOME": str(tmp_path_factory.mktemp("gemvcache"))}
    session(tiny, [line([11], 1)], R, None, **env)
    return env


ARM_N = 100


@pytest.fixture(scope="module")
def arms(tiny, nsys_env, tmp_path_factory) -> Dict[str, Dict[str, Any]]:
    """The same 100 rows and 9 tokens: one-row passes only (decode-only), arm A (chunk 16), its mutant (chunk 20: five
    mid-class passes, none of 16 rows or fewer) and arm B (chunk 512: one batched pass); and the row-class baseline
    taken without arm A: the 100 rows in one-row passes, then 40 tokens verified in passes of 2, 3, 8 and 16 rows
    (the session's V line: Engine::verify_greedy)."""
    tmp = tmp_path_factory.mktemp("arms")
    ids = ids_of(tiny, ARM_N)
    one = [line(ids[:1], 1)] + [line([t], 1, "C") for t in ids[1:-1]] + [line(ids[-1:], TOKENS, "C")]
    return {"decode": traced(tiny, tmp, "decode", one, **nsys_env),
            "verify": traced(tiny, tmp, "verify", [line(ids, 40, "V")], chunk=1, **nsys_env),
            "arm_a": traced(tiny, tmp, "arm_a", [line(ids, TOKENS)], chunk=16, **nsys_env),
            "arm_a_mutant": traced(tiny, tmp, "arm_a20", [line(ids, TOKENS)], chunk=20, **nsys_env),
            "arm_b": traced(tiny, tmp, "arm_b", [line(ids, TOKENS)], **nsys_env)}


def test_arm_a_launches_no_kernel_of_a_pass_above_16_rows(arms):
    """The kernels a mid-class (the chunk-20 mutant) or batched (arm B) pass launches that passes of 1 to 16 rows
    (decode-only and the verify baseline, arm A apart) never do are the above-16-row variants (the GEMM, the prefill
    attention, the batched expert path); arm A launches none of them. The mutant's own such kernels are not empty:
    the proof can fail."""
    decode = set(arms["decode"]["kernels"]) | set(arms["verify"]["kernels"])
    mid = set(arms["arm_a_mutant"]["kernels"]) - decode
    above = (set(arms["arm_b"]["kernels"]) | set(arms["arm_a_mutant"]["kernels"])) - decode
    print("above-16-row kernels [measured]:", sorted(above), "of the mid class:", sorted(mid))
    assert mid and above - mid, (sorted(mid), sorted(above))
    assert not above & set(arms["arm_a"]["kernels"]), sorted(above & set(arms["arm_a"]["kernels"]))


def test_arm_a_equals_decode_only_and_arm_b_does_not(tiny):
    """The bytes behind the kernels above: arm A's tokens, logits and state are decode-only's; arm B's state is not."""
    ids = ids_of(tiny, ARM_N)
    one = split(tiny, ids, list(range(1, ARM_N)), chunk=16)
    assert split(tiny, ids, [], chunk=16) == one
    assert split(tiny, ids, [])["state"] != one["state"]


# ------------------------------------------------- T2 (G543): groups of 1, 2, 3 pieces and repeated processes


T2_N = 3 * R + 37


def test_t2_group_sizes_and_processes_give_the_same_bytes(model):
    """Three batched pieces and a 37-row tail: a share of 1, 2 and 3 forms 3, 2 and 1 expert streams (the engine's
    own count) and the same tokens, logits and state, in two processes each."""
    ids = ids_of(model, T2_N)
    runs, streams = [], []
    for share in ("1", "1", "2", "2", "3", "3"):
        err: List[str] = []
        runs.append(session(model, [line(ids, TOKENS)], stderr=err, CARTHAGE_MOE_SHARE=share)[0])
        streams.append(moe_streams(err[0]))
    assert streams == [(3, 3), (3, 3), (3, 2), (3, 2), (3, 1), (3, 1)]
    assert all(r == runs[0] for r in runs) and len(set(runs[0]["tok"])) > 1


def grouped_against_reference(tiny: Path, rows: int, mutant: str = "") -> Tuple[Run, Run]:
    """Two batched pieces of `rows` rows run as one group (the engine's count says so) and the reference fed the same
    pieces (tests/q35_moe_ref.py's batched expert path from moe.BATCH_MIN rows)."""
    ids = ids_of(tiny, 2 * rows)
    err: List[str] = []
    got = session(tiny, [line(ids, TOKENS)], chunk=rows, stderr=err, CARTHAGE_MOE_SHARE="3")[0]
    assert moe_streams(err[0]) == (2, 1)
    return as_reference(got), reference(ModelRef(tiny, LONG, mutant), [ids[:rows], ids[rows:]], tokens=TOKENS)[0]


def test_t2_a_group_that_does_not_switch_pieces_is_seen(tiny):
    """A group of two 64-row pieces equals the reference fed the same pieces in tokens, logits and state; the
    stale_group reference (the second piece's expert block reads the first piece's rows) does not. The engine-side
    mutant is G543's, still open: no knob keeps a piece's buffers."""
    got, want = grouped_against_reference(tiny, 64)
    assert got == want
    _, stale = grouped_against_reference(tiny, 64, "stale_group")
    assert stale["state"] != got["state"] and stale["tok"] != got["tok"]


BATCHED = {"one_256": (256, 1), "group_2x512": (R, 2)}


def batched_against_reference(tiny: Path, rows: int, n: int, mutant: str = "") -> Tuple[Run, Run]:
    """One batched pass of `rows` rows (n = 1) or a group of two such pieces (n = 2), and the reference fed the same
    passes."""
    if n == 2:
        return grouped_against_reference(tiny, rows, mutant)
    ids = ids_of(tiny, rows)
    got = as_reference(session(tiny, [line(ids, TOKENS)], chunk=rows)[0])
    return got, reference(ModelRef(tiny, LONG, mutant), [ids], tokens=TOKENS)[0]


@pytest.fixture(scope="module", params=list(BATCHED.values()), ids=list(BATCHED))
def batched(tiny, request) -> Tuple[Run, Run]:
    return batched_against_reference(tiny, *request.param)


def test_wide_batched_passes_equal_the_reference_in_tokens_and_logits(batched):
    got, want = batched
    assert got["tok"] == want["tok"] and got["logits"] == want["logits"]


def test_wide_batched_passes_equal_the_reference_in_the_state(batched):
    """The state digest too: a 256-row pass and a group of two 512-row pieces route ~125 rows to each expert, and the
    batched combine (native/ops.cu scatter_add_weighted_kernel, one explicit FMA) moves the last bit of some sums
    against a combine rounded apart: one fp16 value in ~250 rows by an ulp, tokens and logits equal, the next DeltaNet
    layer's S not (its gates read the fp16 rows)."""
    got, want = batched
    assert got["state"] == want["state"]


def test_a_split_combine_is_seen_in_the_state(tiny):
    """The split_combine reference (the product and the sum rounded apart, runtime/moe.py's index_add_) parts from
    the engine in the state of the 256-row pass, not in its tokens."""
    got, split = batched_against_reference(tiny, *BATCHED["one_256"], "split_combine")
    assert split["state"] != got["state"] and split["tok"] == got["tok"]


# ---------------------------------------- G614 (a): PA2 at head dim 256, the gated attention's passes above 16 rows

KATT_PASSES = {"mid_40": 40, "batch_512": R}


@pytest.mark.parametrize("rows", KATT_PASSES.values(), ids=KATT_PASSES.keys())
def test_katt_passes_equal_the_reference_with_pa2(katt, rows):
    """Level A on KAT's attention shape: one pass of 40 or 512 rows equals tests/q35_model_ref.py, whose attention
    takes PA2 where the engine does, in tokens, logits and state."""
    ids = ids_of(katt, rows)
    got = as_reference(session(katt, [line(ids, TOKENS)])[0])
    assert got == reference(ModelRef(katt, LONG), [ids], tokens=TOKENS)[0]


@pytest.mark.parametrize("rows", KATT_PASSES.values(), ids=KATT_PASSES.keys())
def test_katt_pa2_against_pa1_tokens_equal_logits_within_the_bound(katt, rows):
    """The reassociation: CARTHAGE_PA2=0 (PA1, the decode kernel's arithmetic) against the default gives the same
    tokens; each arm equals tests/q35_model_ref.py in that arm byte for byte (tokens, logits and the kv digest), and
    there the difference starts at the attention layer's output: every attention layer's K / V (written before its
    attention) and every DeltaNet layer before the first attention layer keep every byte, and a DeltaNet layer after
    it does not (PA2 is taken; the kv digest also holds the DeltaNet state and window, so it is no witness by itself). On
    the reference fed the same tokens every row's logits are within LOGITS_REL of the largest
    (tests/test_native_q35_tiny.py: the family's reassociation bound at a mixer). The logits digest is a witness only
    where the arms' bytes differ: at 40 rows it must; with the chunked DeltaNet step (G614 b) the 512-row pass's
    logits bytes are equal in both arms, in the engine and on the reference alike [measured, 2026-11-19]."""
    ids = ids_of(katt, rows)
    on = session(katt, [line(ids, TOKENS)])[0]
    off = session(katt, [line(ids, TOKENS)], CARTHAGE_PA2="0")[0]
    assert on["tok"] == off["tok"]
    if rows == KATT_PASSES["mid_40"]:
        assert on["logits"] != off["logits"]
    ref_on, ref_off = ModelRef(katt, LONG), ModelRef(katt, LONG, pa2=False)
    assert as_reference(on) == reference(ref_on, [ids], tokens=TOKENS)[0]
    assert as_reference(off) == reference(ref_off, [ids], tokens=TOKENS)[0]
    assert ref_on.len == ref_off.len and set(ref_on.kc) == set(ref_off.kc)
    n, first_att = ref_on.len, min(ref_on.kc)
    for li in ref_on.kc:  # this fixture's one attention layer writes its K / V before its attention
        assert torch.equal(ref_on.kc[li][:, :, :n], ref_off.kc[li][:, :, :n])
        assert torch.equal(ref_on.vc[li][:, :, :n], ref_off.vc[li][:, :, :n])

    def dn_equal(li: int) -> bool:
        return all(torch.equal(getattr(ref_on.dn, t)[li], getattr(ref_off.dn, t)[li]) for t in ("S", "win"))
    before = [li for li in ref_on.dn.layers if li < first_att]
    after = [li for li in ref_on.dn.layers if li > first_att]
    assert before and after
    assert all(dn_equal(li) for li in before), "the arms differ before the attention layer: not PA2 alone"
    assert not all(dn_equal(li) for li in after), "nothing after the attention layer moved: PA2 not taken"
    _, a = reference(ModelRef(katt, LONG), [ids], tokens=TOKENS)
    _, b = reference(ModelRef(katt, LONG, pa2=False), [ids], forced=on["tok"], tokens=TOKENS)
    worst = max(float((x.float() - y.float()).abs().max()) / float(y.float().abs().max()) for x, y in zip(a, b, strict=True))
    print(f"katt {rows} rows: PA2 vs PA1 logits, largest |difference| / largest |logit| = {worst:.3g} [measured]")
    assert worst <= LOGITS_REL


# ------------------------------------- T3 / T4 and round 2 item 5: the split matrix against the one-shot prefill


SPLIT_N = 2 * R + 77  # an odd tail of 77 rows
SPLITS = {"R-1": [R - 1], "R": [R], "R+1": [R + 1], "threshold-1": [THRESHOLD - 1], "threshold": [THRESHOLD],
          "threshold+1": [THRESHOLD + 1], "2R": [2 * R], "odd": [R + 89], "mid_tail": [2 * R - 24],
          "two_cuts": [THRESHOLD + 1, R + 89], "grid": [R + 4 * GRID], "grid_two": [3 * GRID, R + 5 * GRID]}


@pytest.fixture(scope="module")
def one_shot(model) -> Run:
    return session(model, [line(ids_of(model, SPLIT_N), TOKENS)])[0]


@pytest.fixture(scope="module")
def mref(model) -> ModelRef:
    """The kernel reference with the engine's DeltaNet selection (chunked on the pass's positions)."""
    return ModelRef(model, LONG)


def matched(ref: ModelRef, model: Path, n: int, cuts: Sequence[int], tokens: int = TOKENS) -> Run:
    """The reference fed split()'s exact pass schedule (schedule(n, cuts)): the same passes at the same positions, so
    the same pass kinds and chunk flags; in test_native_q35_tiny.reference's form, as as_reference(split(..))."""
    ids = ids_of(model, n)
    return reference(ref, [ids[a:a + k] for a, k in schedule(n, cuts)], tokens=tokens)[0]


@pytest.mark.parametrize("cuts", SPLITS.values(), ids=SPLITS.keys())
def test_split_matrix_in_place_equals_one_shot_exactly_when_every_row_keeps_its_class(model, one_shot, mref, cuts):
    """Each cut as an in-place continuation (align = true). Every run equals the reference fed the same pass
    schedule (matched: the same kinds and chunk flags) in tokens, logits and state, byte for byte. Equal to the
    one-shot prefill whenever every row keeps its class in both schedules: the cut alone never moves a byte (T3:
    the prefix of R or 2R rows, then the rest, equals the fresh prefill); a change of a pass's kind always does (T4).
    A change of the chunk flags alone (G614 b: a grid chunk cut off, so walked serially) is held by the matched
    reference only: those rows' serial and chunked reads differ by fp32 roundings that the fp16 rows mostly absorb
    and the state decays before the prompt ends, so the one-shot's digests may or may not move [measured: R + 89,
    threshold + 1 and both cuts equal the one-shot on the tiny model]."""
    ids = ids_of(model, SPLIT_N)
    C = dn_chunk(model)
    now, one = classes(schedule(SPLIT_N, cuts), C), classes(schedule(SPLIT_N, []), C)
    got = split(model, ids, cuts)
    assert as_reference(got) == matched(mref, model, SPLIT_N, cuts), cuts
    if now == one:
        assert got == one_shot, (cuts, got, one_shot)
    elif [k for k, _ in now] != [k for k, _ in one]:
        assert got["state"] != one_shot["state"], cuts


@pytest.mark.parametrize("chunk", DN_CHUNKS)
def test_the_split_matrix_holds_both_outcomes(chunk):
    """The matrix is not one-sided, at either chunk length: the cuts at R, 2R and on the DeltaNet step's chunk grid
    keep every class (the threshold, 48, is a grid point at a chunk of 16, not of 32); R - 1, R + 1, threshold - 1
    and the cut that leaves a 24-row aligned piece do not, and since G614 b neither do the cuts off the grid
    (threshold + 1, R + 89): they move a grid chunk to the serial step."""
    keep = {k for k, c in SPLITS.items()
            if classes(schedule(SPLIT_N, c), chunk) == classes(schedule(SPLIT_N, []), chunk)}
    assert keep == {"R", "2R", "grid", "grid_two"} | ({"threshold"} if THRESHOLD % chunk == 0 else set()), keep
    pass_kinds = lambda sch: [k for k, _ in classes(sch, chunk)]  # noqa: E731
    assert {k for k, c in SPLITS.items() if pass_kinds(schedule(SPLIT_N, c)) == pass_kinds(schedule(SPLIT_N, []))} \
        == keep | {"threshold", "threshold+1", "odd", "two_cuts"}
    # T3's mutant, relative cuts on the continuation: it would put the 101 rows after row 1,000 in one batched pass,
    # and the matrix (which measures the aligned engine part from the one-shot there) would then fail at mid_tail
    relative = [p for a, b in ((0, 2 * R - 24), (2 * R - 24, SPLIT_N)) for p in pieces(a, b - a, align=False)]
    assert pass_kinds(relative) == pass_kinds(schedule(SPLIT_N, [])) != pass_kinds(schedule(SPLIT_N, SPLITS["mid_tail"]))


MID_N = 40


def test_the_mid_class_is_cut_invariant_and_parts_from_the_row_class(model, mref):
    """40 rows: two mid-class calls of 17 + 23 and 20 + 20 rows hold the same whole chunks of the DeltaNet step's grid
    (rows 0..15 at a chunk of 16, none at 32) and equal each other; the one 40-row pass also takes rows 16..31 (or
    0..31) as a chunk (G614 b): another class by its chunk flags only, held by the matched reference (every run
    equals it byte for byte; test_split_matrix_...'s docstring). The cut that leaves a pass of at most 16 rows is
    another kind and parts from all of them."""
    ids, C = ids_of(model, MID_N), dn_chunk(model)
    runs = {tuple(c): split(model, ids, c) for c in ([], [17], [20], [16, 32])}
    for c, run in runs.items():
        assert as_reference(run) == matched(mref, model, MID_N, list(c)), c
    kinds = {c: [k for k, _ in classes(schedule(MID_N, list(c)), C)] for c in runs}
    assert kinds[()] == kinds[(17,)] == kinds[(20,)] != kinds[(16, 32)]
    assert classes(schedule(MID_N, [17]), C) == classes(schedule(MID_N, [20]), C) != classes(schedule(MID_N, []), C)
    assert runs[(17,)] == runs[(20,)]
    assert all(runs[(16, 32)]["state"] != runs[c]["state"] for c in ((), (17,), (20,)))


GRID_N = 640


def test_the_chunk_grid_is_absolute(model, mref):
    """A continuation off the grid (100 rows, then the rest): the step's chunks stay on the absolute grid of
    dn_chunk(model) positions, so a second cut at 192 (a grid point at 16 and 32) leaves every row's class and every
    byte; a cut at 200 (off it) moves the chunk at 192 to the serial step (another class). Each of the three runs
    equals the reference fed its schedule byte for byte, the off-grid continuation included (the engine's positions
    on a pass that starts off the grid). A grid counted from each pass's first row would move chunks at 192 too.
    The kernel-level twin, where the moved chunk shows in every byte, is tests/test_q35_deltanet_chunked.py
    test_the_chunk_grid_is_absolute_in_the_kernel."""
    ids, C = ids_of(model, GRID_N), dn_chunk(model)
    base, on, off = ([100], [100, 192], [100, 200])
    assert classes(schedule(GRID_N, on), C) == classes(schedule(GRID_N, base), C) != classes(schedule(GRID_N, off), C)
    assert any(a % C for a, _ in schedule(GRID_N, on))  # not every pass starts on the grid: a real test
    runs = {tuple(c): split(model, ids, c) for c in (base, on, off)}
    for c, run in runs.items():
        assert as_reference(run) == matched(mref, model, GRID_N, list(c)), c
    assert runs[tuple(on)] == runs[tuple(base)]


def test_a_split_inside_the_first_chunk_is_not_canonical(model, mref):
    """Rejected by design (Codex G614 b round 2): R rows cut as 8 + (R - 8) leave the first grid chunk out of both
    passes, so it is walked serially and the state at R differs from the one-pass run's. Stage 5's canonical rule
    (research/n5/plans/2026-11-18_kat_stage5_native_prefill.md, review round 1, item 1): a row's result depends on
    its class only, and the class includes whether its grid chunk lay whole in its pass; the served path (stage 6 reuse) prefills from a
    multiple of R, where every chunk is whole but the tail's. The difference is exactly the one the class rule
    predicts: rows 0..7 in the row class, rows 8..C - 1 batched and serial, the rest chunked, and the state at R (the
    prompt pass alone: one token) equal byte for byte to the reference fed that schedule, as the one-pass run equals
    its own."""
    ids, C = ids_of(model, R), dn_chunk(model)
    one, cut = split(model, ids, [], tokens=1), split(model, ids, [8], tokens=1)
    assert classes(schedule(R, []), C) == [("batch", True)] * R
    assert classes(schedule(R, [8]), C) == [("row", False)] * 8 + [("batch", False)] * (C - 8) \
        + [("batch", True)] * (R - C)
    assert cut["state"] != one["state"]
    assert as_reference(cut) == matched(mref, model, R, [8], tokens=1)
    assert as_reference(one) == matched(mref, model, R, [], tokens=1)


def test_the_chunk_length_is_the_extensions(model):
    """dn_chunk(model), which the class rule above uses, is one of the lengths the kernel has (DN_CHUNKS) and the
    same in every query (stable per device and geometry)."""
    assert dn_chunk(model) == dn_chunk(model) in DN_CHUNKS


@pytest.mark.parametrize("rows", [THRESHOLD, 100])
def test_the_batched_expert_path_is_reassociation_against_its_sub_chunks(model, rows):
    """moe.batch_path against moe.subchunk16 on the same pass (CARTHAGE_MOE_BATCH_MIN above it): the state and the
    logits differ (asserted on both fixtures and both sizes). Before G614 b a 48-row pass on the wide fixture also
    changed a decoded token; that assertion is dropped because the token sat at a near tie: on the reference with the
    serial step, decoded steps 6 and 7 have top-2 margins of 1.7e-2 and 8.6e-3 of the largest logit, at or below the
    1.1-1.7e-2 that a reassociation of the DeltaNet step alone moves the logits by [measured, 2026-11-18]. With the
    chunked step the batched and sub-chunk paths now give the same 9 tokens there; their logits still differ."""
    ids = ids_of(model, rows)
    err: List[str] = []
    batched = session(model, [line(ids, TOKENS)], stderr=err)[0]
    sub = session(model, [line(ids, TOKENS)], stderr=err, CARTHAGE_MOE_BATCH_MIN=str(rows + 1))[0]
    assert [moe_streams(e) for e in err] == [(1, 1), None]
    assert batched["state"] != sub["state"] and batched["logits"] != sub["logits"]


# ---------------------------------------------- prefill, decode, then extend (round 1 rule 1, round 2 item 5)


def serve(model: Path, ops: Sequence[list], **env: str) -> List[Dict[str, Any]]:
    """tests/q35_serving_child.py at max_len LONG: one engine in its own process through the C ABI. Each result keeps
    its outputs and the full state digest (stage 6 P3, G608 d); the engine's cumulative reuse counters are dropped (a
    second request's differ from a fresh engine's first by construction)."""
    p = subprocess.run([sys.executable, str(CHILD), str(model), str(LONG), json.dumps(ops)], capture_output=True,
                       text=True, timeout=600, env=environment(**env))
    assert p.returncode == 0, p.stdout[-1000:] + p.stderr[-2000:]
    return [{k: v for k, v in r.items() if k != "stats"} for r in json.loads(p.stdout.strip().splitlines()[-1])]


EXTEND = {"R-1": R - 1, "R+1": R + 1, "threshold-1": THRESHOLD - 1, "threshold+1": THRESHOLD + 1, "odd": R + 89}
DECODED = 5


@pytest.mark.parametrize("at", EXTEND.values(), ids=EXTEND.keys())
def test_prefill_decode_then_extend_is_the_one_shot_prefill(tiny, at):
    """A request of `at` rows decodes 5 tokens; the next request is those rows, the 5 tokens and new rows up to
    SPLIT_N + 5. It is prefilled from row 0 (reused rows 0: no snapshot before stage 6 P1, so every row is
    replayed; this engine runs with reuse off) and equals a fresh engine's one-shot prefill of the same rows, token for
    token, in every step's logits and in the C ABI's full state digest (stage 6 P3, G608 d); the session's runs of the
    same lines are those passes (tokens and logits digest). The same extension continued in place on the decode-written state (the session's C line) gives another
    state wherever the decoded rows would have run in a batched pass: what rule 1 forbids is visible."""
    ids = ids_of(tiny, SPLIT_N)
    first = serve(tiny, [["gen", ids[:at], DECODED]])[0]
    full = ids[:at] + first["tok"] + ids[at:]
    served = serve(tiny, [["gen", ids[:at], DECODED], ["gen", full, TOKENS]])
    cold = serve(tiny, [["gen", full, TOKENS]])[0]
    assert served[0] == first and served[1] == cold and served[1]["k"] == 0
    fresh = session(tiny, [line(full, TOKENS)])[0]
    decoded, in_place = session(tiny, [line(ids[:at], DECODED), line(full[at + DECODED - 1:], TOKENS, "C")])
    assert (decoded["tok"], decoded["logits"]) == (first["tok"], first["fnv"])  # the session runs the C ABI's passes
    assert (fresh["tok"], fresh["logits"]) == (cold["tok"], cold["fnv"])
    assert in_place["state"] != fresh["state"]
    assert session(tiny, [line(full, TOKENS)])[0] == fresh  # the state digest compared above repeats


# --------------------------------------------------------------- faults and a cancel (round 2 item 3)


FAULT_N = 2 * R + 5  # a group of two batched pieces, then a 5-row tail on the row path (the HG1 sites)
FAULT_STEPS = 8
# CARTHAGE_TEST_FAULT sites reached by FAULT_N's prefill: the tail's first layer after the group's copy-back, before
# its expert wait (hg1_before_wait:1); its second layer after the wait kernel is queued, before the copy-back
# (hg1_after_wait:2); the CPU experts of its first layer, once the second layer's head is queued (hg1_cpu:1).
FAULTS = ("hg1_before_wait:1", "hg1_after_wait:2", "hg1_cpu:1")
# The positions inside the batched path round 2 names have no site: moe_block_batch and the ring throw nowhere on
# request. Proposed site names, for the engine package that adds them (a register candidate).
BATCH_FAULTS = ("batch_before_route:1", "batch_mid_group:1", "batch_after_copyback:1")


@pytest.fixture(scope="module")
def cold_fault(tiny) -> Dict[str, Any]:
    return serve(tiny, [["gen", ids_of(tiny, FAULT_N), FAULT_STEPS]])[0]


def after_fault(tiny: Path, **env: str) -> List[Dict[str, Any]]:
    ids = ids_of(tiny, FAULT_N)
    return serve(tiny, [["gen", ids_of(tiny, FAULT_N, seed=3), FAULT_STEPS], ["gen", ids, FAULT_STEPS]], **env)


_FAULTED: Dict[str, List[Dict[str, Any]]] = {}


def faulted(tiny: Path, site: str) -> List[Dict[str, Any]]:
    """after_fault under CARTHAGE_TEST_FAULT=site, once per site and module."""
    if site not in _FAULTED:
        _FAULTED[site] = after_fault(tiny, CARTHAGE_TEST_FAULT=site)
    return _FAULTED[site]


@pytest.mark.parametrize("site", FAULTS)
def test_a_fault_in_a_prefill_leaves_the_next_request_as_a_cold_engine(tiny, cold_fault, site):
    """The fault throws in the first request's prefill (by name); the clean request after it gives the cold engine's
    tokens and every step's logits, prefilled from row 0. Its completion is the proof that no stream was left with
    work waiting (the HG1 wait kernel is released on every throw, N5 G420)."""
    out = faulted(tiny, site)
    assert out[0]["error"] and "test fault: " + site.split(":")[0] in out[0]["error"], out[0]
    assert out[1] == cold_fault


@pytest.mark.parametrize("share", ["1", "3"])
def test_a_cancel_between_groups_leaves_the_next_request_as_a_cold_engine(tiny, share):
    """set_stop_after(1): the first request's prefill stops after its first group (one batched piece at a share of 1,
    the two-piece group at 3), no token; the clean request equals a cold engine. The mutant: the reset keeps the
    DeltaNet state (CARTHAGE_TEST_FAULT=dn_keep_state), and the same request then differs."""
    ids = ids_of(tiny, FAULT_N)
    ops = [["call", "set_stop_after", [1]], ["stream", ids_of(tiny, FAULT_N, seed=3), FAULT_STEPS, -1],
           ["call", "set_stop_after", [-1]], ["gen", ids, FAULT_STEPS]]
    cold = serve(tiny, [["gen", ids, FAULT_STEPS]], CARTHAGE_MOE_SHARE=share)[0]
    out = serve(tiny, ops, CARTHAGE_MOE_SHARE=share)
    assert out[1]["finish"] == "callback" and out[1]["emitted"] == 0 and out[1]["tok"] == []
    assert out[-1] == cold
    stale = serve(tiny, ops, CARTHAGE_MOE_SHARE=share, CARTHAGE_TEST_FAULT="dn_keep_state")
    assert stale[-1]["sha"] != cold["sha"]


@pytest.mark.xfail(strict=True, reason="register candidate: CARTHAGE_TEST_FAULT has no site in the batched expert path "
                                       "(native/engine_moe.cu moe_block_batch, ring_start / ring_issue): a fault before "
                                       "routing, mid-group or after the copy-back cannot be injected there (stage 5 "
                                       "review round 2 item 3); an engine package adds the sites")
@pytest.mark.parametrize("site", BATCH_FAULTS)
def test_a_fault_site_exists_inside_the_batched_path(tiny, site):
    out = faulted(tiny, site)
    assert out[0]["error"] and "test fault: " + site.split(":")[0] in out[0]["error"], out[0]


@pytest.mark.parametrize("site", BATCH_FAULTS)
def test_after_a_batched_path_fault_the_next_request_is_a_cold_engine(tiny, cold_fault, site):
    """Unmarked: today the site does not fire and the request after it is trivially a cold engine's; once an engine
    package adds the site this is the cleanup check, and a corrupted cleanup fails here, not as the expected XFAIL."""
    assert faulted(tiny, site)[1] == cold_fault


# ------------------------------------------------- T5: launches and syncs of a pass against the cost model (G504)


T5_ROWS = (2, 3, 5, 9, 16, 20, 64, 512)  # 16: the last row-path size (Codex s5p2 r2 #2)


@pytest.fixture(scope="module")
def t5(tiny, nsys_env, tmp_path_factory) -> Dict[Any, Dict[str, Any]]:
    """nsys over a load alone and over one G 1 line of n rows: the pass is their difference (P11's method, the load
    cancelling on the warm GEMV cache). One token: the prompt pass, its logits read back."""
    tmp = tmp_path_factory.mktemp("t5")
    out: Dict[Any, Dict[str, Any]] = {"load": traced(tiny, tmp, "load", [], **nsys_env)}
    for n in T5_ROWS:
        out[n] = traced(tiny, tmp, f"rows{n}", [line(ids_of(tiny, n), 1)], **nsys_env)
    return out


def measured_pass(t5: Dict[Any, Dict[str, Any]], n: int) -> Dict[str, int]:
    return {k: t5[n][k] - t5["load"][k] for k in ("launches", "event_syncs", "stream_syncs")}


def route_counts(tiny: Path, ids: List[int]) -> List[List[int]]:
    """Per layer, the rows of each touched expert in one pass of ids: the reference's routes (the engine's on these
    passes: equal tokens, logits and state, test_t2_a_group_that_does_not_switch_pieces_is_seen's 64 rows)."""
    import torch
    ref = ModelRef(tiny, LONG)
    ref.trace = []
    ref.forward(ids, last_only=True)
    return [[int(c) for c in torch.bincount(r.flatten()) if c] for name, r in ref.trace if name.endswith(".experts")]


def predicted_pass(tiny: Path, n: int, routed: bool) -> Dict[str, float]:
    """prefill_pass [calc] in the measured units: its syncs are the expert block's stream syncs; the logits' read-back
    adds one stream sync and stage_rows one event sync (P11: the 20-row pass is 110 launches, 1 event, 6 + 1 stream).
    routed: a batched pass gets each layer's route histogram (counts); prefill_pass charges one histogram to every
    layer, so the pass is the mean over the layers' records (the parts outside the experts are the same in each)."""
    s = moe.shape(moe.header(str(tiny)))
    if routed and n >= THRESHOLD:
        recs = [moe.prefill_pass(s, n, counts=c) for c in route_counts(tiny, ids_of(tiny, n))]
        launches, syncs = sum(r["launches"] for r in recs) / len(recs), recs[0]["syncs"]
    else:
        p = moe.prefill_pass(s, n)
        launches, syncs = p["launches"], p["syncs"]
        if p["path"] == "rows_hg1":  # its syncs are the HG1 event waits, one per layer (FIXES G608 b)
            return {"launches": launches, "event_syncs": syncs + 1, "stream_syncs": 1}
    return {"launches": launches, "event_syncs": 1, "stream_syncs": syncs + 1}


@pytest.mark.parametrize("n", T5_ROWS)
def test_t5_a_pass_launches_and_waits_what_the_cost_model_counts(tiny, t5, n):
    """Exact for every pass, with a batched pass's routes. Without them prefill_pass spreads the rows evenly over the
    touched experts and misses the second launch launch_qlinear takes for a bucket whose rows past a 128-row tile
    are at most 64 (qlinear_launches): the even spread is printed beside it, a finding, not a tolerance."""
    got, want = measured_pass(t5, n), predicted_pass(tiny, n, routed=True)
    even = predicted_pass(tiny, n, routed=False)
    print(f"{n}-row pass: measured {got}, predicted {want}, even spread {even}")
    assert got == want
    if n == R:  # the routes are what the count needs: the even spread charges 18 launches fewer [measured]
        assert even["launches"] < got["launches"]


# the row path's pass on the tiny model (3 layers, every expert on the CPU) [measured, nsys, 2026-11-18]: the model's
# 74 launches + one wait_flag per layer; one HG1 event wait per layer + stage_rows' event; the read-back's stream sync
HG1_PASS = {"launches": 74 + 3, "event_syncs": 3 + 1, "stream_syncs": 1}


@pytest.mark.parametrize("n", [n for n in T5_ROWS if n <= moe.MOE_ROWS])
def test_t5_a_row_path_pass_launches_and_waits_the_measured_hg1_counts(t5, n):
    """The 2..16-row pass's measured counts held as numbers, apart from the cost model (which T5 above compares), so
    a change of the engine's counts fails here even if the model moves with it."""
    assert measured_pass(t5, n) == HG1_PASS
