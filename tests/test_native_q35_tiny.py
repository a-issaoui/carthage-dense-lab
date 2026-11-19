"""N35 stage 4, package P11, first half (research/n5/plans/2026-11-17_kat_stage4_native_decode.md): a whole
qwen3_5_moe pass through Engine::forward on the tiny model of tests/q35_dn.py (DeltaNet, attention, DeltaNet; a gated
shared expert in every layer), behind CARTHAGE_Q35_LAYOUT=1: embedding, the layers (mixer, then the tail every MoE
layer shares), final norm, head, exact greedy argmax.

`build/carthage-native session` (the driver of the shipped MoE families) runs each prompt on a reset slot: the prompt
in one pass, then one row per token, and prints the tokens, the chained FNV-1a 64 of every pass's logits and the
state digest (Engine::kv_digest: K / V of the attention layers, then the DeltaNet state and conv window).

Level A (bytes) against tests/q35_model_ref.py, the same kernels through the torch extensions fed the same passes:
  one-row decode   a 1-token prompt and 32 decoded tokens: tokens, every row's logits and the state digest are equal
  a 20-row pass    (the mixers' linears take the GEMM above 16 rows) then 32 tokens: equal the same way
  a 5-row pass     (the row-wise kernels at several rows) then 32 tokens: equal the same way
Reassociation, the 20-row pass against the same rows one at a time (both through the reference): the first mixer that
differs is within the kernels' bound MIXER_REL [calc] on equal inputs and every row routes to the same experts; the
logits are within LOGITS_REL of the largest logit [measured, times 1.25], the token equal wherever the one-row margin
exceeds twice that.
Mutants of the reference (a skipped mixer, two layer types swapped, the shared expert's gate dropped, a state advanced
twice, a missing residual, a wrong norm gain) must not match, and each parts from the clean reference at its own stage.
Fix rounds (G539 and the reviews): a fresh engine's first pass completes with the kernel modules loaded eagerly (the
launcher's default) and the load is refused by name with CUDA_MODULE_LOADING=LAZY forced; a pass that throws midway
tears its slot until a reset; a pass that fills max_len exactly and the row beyond it; a prompt split across calls;
the batched expert pass, grouped (the engine's own count of passes and expert streams says a group formed) or not;
two slots.
Any placement of the expert blocks gives the same bytes. The shipped families are held by their own bit-exact tests
(tests/test_native_dense_tiny.py, tests/test_native_moe.py, tests/test_native_neox.py: tokens and logits against the
Python engine), which this change must leave passing.

Fails, not skips, without the native build or the extensions. GPU: run under the measuring lock."""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import torch

import q35_dn
from q35_model_ref import FNV_SEED, ModelRef, fnv1a64
from q35_tiny import Cbin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from carthage_cost import moe  # noqa: E402

EXE = ROOT / "build/carthage-native"
MAX_LEN = q35_dn.MAX_LEN
TOKENS = 33  # the prompt pass's token and 32 one-row decodes
PREFILL = 20  # one pass above the row-wise GEMV's 16 rows, below the batched MoE pass
PROMPTS: Tuple[List[int], ...] = ([11], [(7 + 13 * i) % q35_dn.TINY.vocab for i in range(PREFILL)], [5, 90, 3, 41, 8])
# The GEMM against the row-wise kernels at the mixer where the two paths first part, on byte-equal inputs
# (tests/test_q35_attention.py REASSOCIATION_REL: four fp16 steps of 2^-11 of the row's largest value) [calc]; measured
# here 4.6e-4.
MIXER_REL = 4 * 2.0 ** -11
# The logits have no first-order bound: the layers after that mixer quantise their activations, and a last-bit change
# that moves one code is a whole quantiser step (measured: 4.6e-4 after the mixer, 7.0e-3 after its expert block, the
# same experts routed). The sum of the mixers' bounds, 3 * MIXER_REL = 5.9e-3, was the first prediction and is wrong:
# the largest of the 33 passes is 2.779e-2 of the largest logit [measured, research/n5/results/n35/p11]. The bound is
# that run times 1.25, the convention of tests/test_q35_attention.py; the bytes are held by level A, not by this.
LOGITS_REL = 1.25 * 2.779e-2
# mutant -> the first mixer / expert-block output that parts from the clean reference ("": none in the first pass)
MUTANTS = {"skip_mixer:0": "0.mixer", "skip_mixer:1": "1.mixer", "swap_types": "0.mixer", "no_shared_gate": "0.moe",
           "double_state:0": "", "no_residual:0": "0.mixer", "no_residual:2": "2.mixer", "wrong_gain": "0.moe"}
# the last layer's residual reaches the logits only: fed the same rows, no state, K or V is computed from it
STATE_KEPT = ("no_residual:2",)
LAZY_TIMEOUT = 20  # s: a load or a first pass takes < 1 s [measured, research/n5/results/n35/p11]; the hang never returns
Run = Dict[str, list]


def environment(**env: str) -> Dict[str, str]:
    """The caller's, without its engine knobs and its CUDA_MODULE_LOADING (the launcher's own default is under test)."""
    e = {k: v for k, v in os.environ.items()
         if (not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD") and k != "CUDA_MODULE_LOADING"}
    return {**e, "CARTHAGE_Q35_LAYOUT": "1", **env}


def session(model: Path, lines: Sequence[str], slots: int = 1, chunk: int = 512, timeout: float = 120,
            stderr: Optional[List[str]] = None, **env: str) -> List[Run]:
    """One engine over the lines: per command {"tok", "logits", "state"} (the two digests as printed). `stderr`
    takes the process's (the engine's exit report)."""
    assert EXE.is_file(), "native build missing (make native)"
    p = subprocess.run([str(EXE), "session", str(model), str(slots), str(MAX_LEN), str(chunk)],
                       input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=timeout,
                       env=environment(CARTHAGE_GATE_DIGEST="1", **env))
    assert p.returncode == 0, p.stdout[-1000:] + p.stderr[-2000:]
    if stderr is not None:
        stderr.append(p.stderr)
    out = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
    assert len(out) == 2 * sum(ln[0] in "GCB" for ln in lines), p.stdout[-1000:]
    return [{"tok": a["tok"], "logits": [b["logits_fnv64"]], "state": [b["kv_fnv64"]]}
            for a, b in zip(out[0::2], out[1::2], strict=True)]


def moe_streams(stderr: str) -> Optional[Tuple[int, int]]:
    """The engine's exit line: batched prefill passes and the expert streams they ran on (None: no batched pass)."""
    m = re.search(r"MoE prefill: (\d+) batched passes on (\d+) expert streams", stderr)
    return (int(m.group(1)), int(m.group(2))) if m else None


def layout(model: Path, max_len: int, **env: str) -> Dict[str, Any]:
    """The layout driver's report, one slot: its last steps are passes on slot 0 (3 rows, 2 more, 1 more, then the
    first 3 again on the reset slot), each caught and printed by name."""
    p = subprocess.run([str(EXE), "layout", str(model), "1", str(max_len)], capture_output=True, text=True,
                       timeout=120, env=environment(**env))
    assert p.returncode == 0, p.stdout[-1000:] + p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def line(prompt: Sequence[int], tokens: int = TOKENS, cmd: str = "G") -> str:
    return f"{cmd} {tokens} " + " ".join(map(str, prompt))


def argmax(row: torch.Tensor) -> int:
    return int(np.argmax(row.float().numpy()))  # the lowest index of the largest logit, as the device's


def reference(ref: ModelRef, passes: Sequence[List[int]], forced: Sequence[int] = (), tokens: int = TOKENS,
              reset: bool = True) -> Tuple[Run, List[torch.Tensor]]:
    """The session's G line on the reference (C: without the reset): the prompt in the given passes, then tokens - 1
    one-row passes. The digest chains the last prompt row's logits as fp32 and each decoded row's as fp16, as the
    driver does. `forced`: the tokens to feed instead of the reference's own (the logits of another run's sequence)."""
    if reset:
        ref.reset()
    last = torch.cat([ref.forward(ids, last_only=True) for ids in passes])[-1]
    rows, dig = [last], fnv1a64(last.float().numpy().tobytes())
    tok = [argmax(last)]
    for i in range(1, tokens):
        row = ref.forward([forced[i - 1] if forced else tok[-1]])[0]
        dig = fnv1a64(row.numpy().tobytes(), dig)
        rows.append(row)
        tok.append(argmax(row))
    return {"tok": tok, "logits": [f"{dig:016x}"], "state": [f"{ref.digest():016x}"]}, rows


@pytest.fixture(scope="module")
def model(tmp_path_factory) -> Path:
    return q35_dn.build(tmp_path_factory.mktemp("q35tiny"))


@pytest.fixture(scope="module")
def native(model) -> List[Run]:
    """Every prompt, then the first again: a reset slot starts from a zero state. The first line is a fresh
    engine's first pass, one row: the attention layer's first launch comes behind layer 0's pending expert job."""
    return session(model, [line(p) for p in (*PROMPTS, PROMPTS[0])])


@pytest.fixture(scope="module")
def oracle(model) -> List[Tuple[Run, List[torch.Tensor]]]:
    ref = ModelRef(model, MAX_LEN)
    return [reference(ref, [p]) for p in PROMPTS]


def test_the_model_is_the_family(model):
    c = Cbin(model)
    assert c.config["model_type"] == "qwen3_5_moe" and c.config["layer_types"] == ["deltanet", "attention", "deltanet"]
    assert c.config["shared_expert"] is True and all(f"layers.{i}.sh_router" in c.tensors for i in range(3))
    assert FNV_SEED == 0xcbf29ce484222325 and len(PROMPTS[1]) == PREFILL and PREFILL + TOKENS <= MAX_LEN


@pytest.mark.parametrize("case", [0, 1, 2], ids=["one_row", "prefill_20", "prefill_5"])
def test_tokens_logits_and_state_equal_the_kernel_reference(native, oracle, case):
    got, want = native[case], oracle[case][0]
    assert len(got["tok"]) == TOKENS and len(set(got["tok"])) > 1
    assert got["tok"] == want["tok"]
    assert got["logits"] == want["logits"]
    assert got["state"] == want["state"]


def test_the_reference_takes_the_head_of_a_prompt_pass_on_its_last_row_alone(model, monkeypatch):
    """The engine's prefill runs the head on the last row (one row: the GEMV); the head over all 20 rows is the GEMM,
    whose last row differs on the real file (largest difference 1.75 of a largest logit 15.3 before the expert block's
    sub-chunks were matched, the digest still unequal after [measured, research/n5/results/n35/p11/q35_real.json]).
    This file's shapes hide it, so the structure is held: the head runs on one row per pass."""
    ref = ModelRef(model, MAX_LEN)
    want = ref.forward(PROMPTS[2])
    seen, real = [], ref.ext.qlinear_q
    monkeypatch.setattr(ref.ext, "qlinear_q", lambda *a: (seen.append(a[0].shape[0]) if a[3] is ref.head[0] else None,
                                                          real(*a))[1])
    reference(ref, [PROMPTS[1]], tokens=2)
    assert seen == [1, 1], seen  # the 20-row pass's head, then the decoded row's
    ref.reset()
    assert bool((ref.forward(PROMPTS[2], last_only=True) == want[-1:]).all())  # the same bytes on this file


def test_a_reset_slot_repeats_its_run(native):
    assert native[3] == native[0] and native[1] != native[0]


@pytest.mark.parametrize("minpos", ["1", "17"])
def test_as1_on_the_gated_layer_changes_no_byte(model, native, minpos):
    """N5 G613: from CARTHAGE_LONG_MIN_POS every one-row decode of the attention layer takes AS1 (the split over
    positions, decode_attention_as1_kernel; by default the class starts at 1,024 > MAX_LEN, so `native` never does):
    tokens, every row's logits and the K / V and state digest equal the default run's, and with CARTHAGE_AS1=0 too.
    At 17 the switch falls inside every 33-token run (the prompt pass and the first decodes take the generic kernel)."""
    assert session(model, [line(p) for p in (*PROMPTS, PROMPTS[0])], CARTHAGE_LONG_MIN_POS=minpos) == native
    assert session(model, [line(PROMPTS[0])], CARTHAGE_LONG_MIN_POS=minpos, CARTHAGE_AS1="0") == native[:1]


def stages(model: Path, passes: Sequence[List[int]], mutant: str = "") -> Dict[str, torch.Tensor]:
    """Every row of the passes after each layer's mixer and expert block, and its routed experts (sorted); then
    "logits" (every row's) and "state" (the digest after the last pass, as bytes)."""
    ref = ModelRef(model, MAX_LEN, mutant)
    ref.trace = []
    logits = [ref.forward(ids) for ids in passes]
    out: Dict[str, List[torch.Tensor]] = {}
    for name, rows in ref.trace:
        out.setdefault(name, []).append(rows)
    return {**{k: torch.cat(v) for k, v in out.items()}, "logits": torch.cat(logits),
            "state": torch.tensor(list(ref.digest().to_bytes(8, "little")))}


def test_the_wide_pass_parts_from_single_rows_at_a_mixer_within_the_kernel_bound(model):
    """The 20 prompt rows in one pass against one at a time: the first stage that differs is a mixer's output (its
    input equal to the byte), within MIXER_REL per row, and no row changes its experts in any layer."""
    wide, single = stages(model, [PROMPTS[1]]), stages(model, [[t] for t in PROMPTS[1]])
    first = ""
    for name, a in wide.items():
        b = single[name]
        if name.endswith(".experts"):
            assert torch.equal(a, b), name
        elif not first and not torch.equal(a, b):
            first = name
            a32, b32 = a.float(), b.float()
            assert bool(((a32 - b32).abs().amax(1) <= MIXER_REL * b32.abs().amax(1)).all()), name
    assert first.endswith(".mixer"), first  # the GEMM is taken, and it is a mixer's


def test_the_wide_pass_agrees_with_single_rows_within_the_reassociation_bound(model, native, oracle):
    """The 20-row pass against its rows one at a time, on the native tokens: every pass's logits within the bound,
    the token equal where the one-row margin (largest minus second largest logit) allows."""
    wide, wide_rows = oracle[1]
    single, rows = reference(ModelRef(model, MAX_LEN), [[t] for t in PROMPTS[1]], forced=native[1]["tok"])
    decided = 0
    for i, (a, b) in enumerate(zip(wide_rows, rows, strict=True)):
        a32, b32 = a.float(), b.float()
        bound = LOGITS_REL * float(b32.abs().max())
        assert float((a32 - b32).abs().max()) <= bound, i
        top = torch.topk(b32, 2).values
        if float(top[0] - top[1]) > 2 * bound:
            decided += 1
            assert single["tok"][i] == wide["tok"][i], i
    assert decided >= TOKENS // 2, decided  # the margin decides most tokens of this model: the check is not empty


@pytest.mark.parametrize("mutant", MUTANTS)
def test_a_broken_composition_does_not_match(model, native, mutant):
    for case, prompt in enumerate(PROMPTS[:2]):
        bad = reference(ModelRef(model, MAX_LEN, mutant), [prompt])[0]
        assert bad["logits"] != native[case]["logits"], (mutant, case)
        assert bad["state"] != native[case]["state"], (mutant, case)  # its own tokens follow: another state


def first_difference(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor], rows: slice) -> str:
    """The first mixer / expert-block output, in layer order, whose `rows` differ ("" if none)."""
    return next((k for k in a if k.endswith((".mixer", ".moe")) and not torch.equal(a[k][rows], b[k][rows])), "")


@pytest.mark.parametrize("mutant", MUTANTS)
def test_each_mutant_parts_from_the_reference_at_its_own_stage(model, mutant):
    """Which quantity each mutant moves: a 5-row pass, then one row. A mixer mutant parts at that layer's mixer
    output, a tail mutant at layer 0's expert block with the mixer before it equal; the double state advance leaves
    the whole first pass equal (its logits too) and shows in the state and in the next pass's layer-0 mixer."""
    passes = [PROMPTS[2], [17]]
    n = len(PROMPTS[2])
    good, bad = stages(model, passes), stages(model, passes, mutant)
    assert first_difference(good, bad, slice(0, n)) == MUTANTS[mutant]
    assert torch.equal(good["state"], bad["state"]) == (mutant in STATE_KEPT)
    if mutant == "no_shared_gate":  # the router's rows are untouched: the same experts, another sum
        assert torch.equal(good["0.experts"], bad["0.experts"])
    if mutant.startswith("double_state"):
        assert torch.equal(good["logits"][:n], bad["logits"][:n])
        assert first_difference(good, bad, slice(n, None)) == "0.mixer"
    else:
        assert not torch.equal(good["logits"][:n], bad["logits"][:n])


def test_resident_expert_blocks_give_the_same_bytes(model, native):
    """Every expert block on the device (the NE1 cache, static and adaptive): tokens, logits and state unchanged."""
    slot = Cbin(model).config["moe"]["slot_bytes"]
    mb = repr((len(q35_dn.TINY.types) * q35_dn.TINY.experts + 0.5) * slot / 2**20)
    for adapt in ("0", "1"):
        got = session(model, [line(p) for p in (*PROMPTS, PROMPTS[0])], CARTHAGE_NE1="1", CARTHAGE_EXPERT_GPU_MB=mb,
                      CARTHAGE_NE1_ADAPT=adapt)
        assert got == native, adapt


def test_the_deferred_expert_job_changes_no_byte(model, native):
    """CARTHAGE_HG1=0: the CPU experts joined in their own layer. HG1 (the default) moves when they run, not what
    they compute."""
    assert session(model, [line(p) for p in (*PROMPTS, PROMPTS[0])], CARTHAGE_HG1="0") == native


def test_rollback_to_a_partial_length_is_refused_by_name(model):
    """P10's: the recurrent state has no way back but 0 (Engine::rollback); the pass before it ran."""
    p = subprocess.run([str(EXE), "session", str(model), "1", str(MAX_LEN)], input=f"G 2 {PROMPTS[0][0]}\nR 1\n",
                       capture_output=True, text=True, timeout=120, env=environment())
    assert p.returncode != 0 and "goes back to 0 only" in p.stderr, p.stderr[-1000:]
    assert '"tok"' in p.stdout


FIRST = {1: [11], 2: [5, 90]}  # a fresh engine's first pass, by its row count


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("mode", ["", "EAGER"], ids=["unset", "eager"])
def test_a_fresh_engines_first_pass_completes(model, rows, mode):
    """N5 G539: every kernel module is loaded with the context (carthage-native sets CUDA_MODULE_LOADING=EAGER when
    the caller exported none), so no first launch waits behind layer 0's pending expert job. Bytes as the reference.
    The timeout is the proof: without the modules loaded this pass never returns."""
    env = {"CUDA_MODULE_LOADING": mode} if mode else {}
    got = session(model, [line(FIRST[rows], 3)], timeout=60, **env)[0]
    assert got == reference(ModelRef(model, MAX_LEN), [FIRST[rows]], tokens=3)[0]


def test_a_forced_lazy_module_load_is_refused_at_load(model):
    """What used to hang (a first launch waiting for an idle device behind a wait kernel only this thread releases):
    with CUDA_MODULE_LOADING=LAZY exported (an exported value is kept) the engine asks the driver for its loading
    mode after cudaSetDevice and refuses this family by name, before any pass."""
    p = subprocess.run([str(EXE), "session", str(model), "1", str(MAX_LEN)], input=line(FIRST[1], 3) + "\n",
                       capture_output=True, text=True, timeout=LAZY_TIMEOUT, env=environment(CUDA_MODULE_LOADING="LAZY"))
    assert p.returncode != 0 and '"tok"' not in p.stdout, p.stdout[-1000:]
    for word in ("qwen3_5_moe", "CUDA_MODULE_LOADING", "lazily", "EAGER"):
        assert word in p.stderr, p.stderr[-1000:]


def test_a_pass_that_fails_midway_tears_its_slot_until_a_reset(model):
    """CARTHAGE_TEST_FAULT throws at the second expert block of the first 3-row pass (layer 1): layer 0's DeltaNet
    state has advanced, the length has not. The slot refuses further rows by name, and after reset() the same pass
    leaves the bytes of an engine that never failed."""
    clean = layout(model, MAX_LEN)
    assert [clean[k] for k in ("forward", "forward_again", "forward_over", "forward_reset")] == ["ok"] * 4
    assert [clean[k] for k in ("len_after_forward", "len_after_again", "len_after_over", "len_after_reset")] == [3, 5, 6, 3]
    assert clean["digest_after_reset"] == clean["digest_after_forward"] != clean["digest_after_again"]
    torn = layout(model, MAX_LEN, CARTHAGE_TEST_FAULT="hg1_before_wait:2")
    assert "test fault" in torn["forward"] and torn["len_after_forward"] == 0
    assert torn["nonzero_after_forward"][0] > 0  # the state a retry would advance again
    for key in ("forward_again", "forward_over"):
        assert "a pass failed midway" in torn[key] and "reset the slot" in torn[key], torn[key]
    assert torn["len_after_again"] == 0 and torn["len_after_over"] == 0
    assert torn["forward_reset"] == "ok" and torn["len_after_reset"] == 3
    assert torn["digest_after_reset"] == clean["digest_after_forward"]


def test_a_reset_that_fails_midway_leaves_its_slot_torn(model):
    """CARTHAGE_TEST_FAULT=dn_zero_throw:4 throws in the 4th zeroing of the layout driver (its rollback of a dirty
    state at length 0), after the first buffer's memset: the rest of the state is still the ones written. The slot
    is torn from the zeroing's first step until one completes (N5 G593 (h)): rows are refused by name, and after the
    driver's reset() the pass leaves the bytes of an engine that never failed."""
    clean = layout(model, MAX_LEN)
    torn = layout(model, MAX_LEN, CARTHAGE_TEST_FAULT="dn_zero_throw:4")
    assert clean["rollback_dirty"] == "ok" and clean["nonzero_after_dirty_rollback"] == [0]
    assert "test fault: dn_zero_throw" in torn["rollback_dirty"], torn["rollback_dirty"]
    assert 0 < torn["nonzero_after_dirty_rollback"][0] < clean["nonzero_dirty_at_zero"][0]
    for key in ("forward", "forward_again", "forward_over"):
        assert "a pass failed midway" in torn[key] and "reset the slot" in torn[key], (key, torn[key])
    assert [torn[k] for k in ("len_after_forward", "len_after_again", "len_after_over")] == [0, 0, 0]
    assert torn["forward_reset"] == "ok" and torn["len_after_reset"] == 3
    assert torn["digest_after_reset"] == clean["digest_after_forward"]


def test_a_pass_fills_max_len_exactly_and_the_next_row_is_refused(model):
    """max_len 5: 3 rows, then 2 reach it (bytes as the reference at that length); one more row is refused before
    anything is staged, length and bytes unchanged, and the slot is not torn."""
    got = layout(model, 5)
    ref = ModelRef(model, 5)
    ref.forward([1, 2, 3])
    assert got["forward"] == "ok" and got["digest_after_forward"] == f"{ref.digest():016x}"
    ref.forward([4, 5])
    assert got["forward_again"] == "ok" and got["len_after_again"] == 5
    assert got["digest_after_again"] == f"{ref.digest():016x}"
    assert "context overflow" in got["forward_over"] and got["len_after_over"] == 5
    assert got["digest_after_over"] == got["digest_after_again"]
    assert got["forward_reset"] == "ok" and got["digest_after_reset"] == got["digest_after_forward"]


def test_a_prompt_split_across_calls_equals_its_rows_one_at_a_time(model):
    """28 prompt rows in calls of 7, 16 and 5 rows (each on the row-wise kernels), then 8 tokens: tokens, the last
    call's logits and the state equal the same rows in 28 one-row calls, and the reference fed the three passes."""
    ids = [(3 + 29 * i) % q35_dn.TINY.vocab for i in range(28)]
    cuts = [ids[:7], ids[7:23], ids[23:]]
    split = session(model, [line(cuts[0], 1), line(cuts[1], 1, "C"), line(cuts[2], 9, "C")])
    single = session(model, [line(ids[:1], 1)] + [line([t], 1, "C") for t in ids[1:-1]] + [line(ids[-1:], 9, "C")])
    assert split[-1] == single[-1] and len(split[-1]["tok"]) == 9
    ref = ModelRef(model, MAX_LEN)
    ref.forward(cuts[0])
    ref.forward(cuts[1])
    assert split[-1] == reference(ref, [cuts[2]], tokens=9, reset=False)[0]


BATCHED = [(9 + 31 * i) % q35_dn.TINY.vocab for i in range(40)]


def test_the_batched_expert_pass_grouped_or_not(model):
    """Two 20-row pieces with CARTHAGE_MOE_BATCH_MIN=20: each takes moe_block_batch (the experts as GEMMs over their
    rows), and CARTHAGE_MOE_SHARE=3 runs the two pieces' expert blocks as one group (P = 2): the engine counts 2
    batched passes on 1 expert stream, 2 on 2 at a share of 1, none on the row-wise path. Grouping changes no byte.
    The same two passes on the row-wise expert path equal the reference, and the grouped tokens are its tokens; a
    reference whose second piece's expert block reads the first piece's rows (stale_group: a group that does not
    switch pieces) gives other tokens, so the comparison sees a broken group."""
    ln = [line(BATCHED, 9)]
    err: List[str] = []
    grouped = session(model, ln, chunk=20, stderr=err, CARTHAGE_MOE_BATCH_MIN="20", CARTHAGE_MOE_SHARE="3")
    alone = session(model, ln, chunk=20, stderr=err, CARTHAGE_MOE_BATCH_MIN="20", CARTHAGE_MOE_SHARE="1")
    rowwise = session(model, ln, chunk=20, stderr=err)
    assert [moe_streams(e) for e in err] == [(2, 1), (2, 2), None]
    assert grouped == alone
    pieces = [BATCHED[:20], BATCHED[20:]]
    clean = reference(ModelRef(model, MAX_LEN), pieces, tokens=9)[0]
    assert rowwise[0] == clean and grouped[0]["tok"] == clean["tok"]
    stale = reference(ModelRef(model, MAX_LEN, "stale_group"), pieces, tokens=9)[0]
    assert stale["tok"] != grouped[0]["tok"] and stale["state"] != clean["state"]


def test_the_grouped_pass_equals_the_batched_reference_in_logits_and_state(model, monkeypatch):
    """The grouped pass of the test above beyond its tokens (N5 G593 (g)): the reference fed the same two pieces
    through its own batched expert path (tests/q35_moe_ref.py from BATCH_MIN rows, here 20 as the engine's knob:
    each expert once over its rows through the GPU kernels, as moe_block_batch) gives the grouped run's tokens, its
    logits digest and its state digest, byte for byte."""
    err: List[str] = []
    grouped = session(model, [line(BATCHED, 9)], chunk=20, stderr=err, CARTHAGE_MOE_BATCH_MIN="20",
                      CARTHAGE_MOE_SHARE="3")
    assert moe_streams(err[0]) == (2, 1)
    monkeypatch.setattr(moe, "BATCH_MIN", 20)
    assert grouped[0] == reference(ModelRef(model, MAX_LEN), [BATCHED[:20], BATCHED[20:]], tokens=9)[0]


def test_two_slots_decode_as_each_alone(model):
    """B: two slots prefilled, then decoded together (two rows per pass, one per slot). Each slot gets the tokens of
    its prompt run alone, whichever slot it is in and whatever the other slot holds."""
    a, b = PROMPTS[2], PROMPTS[0]
    n = 9
    alone = {id(p): r["tok"] for p, r in zip((a, b), session(model, [line(a, n), line(b, n)]), strict=True)}
    for first, second in ((a, a), (a, b), (b, a)):
        got = session(model, [f"B {n} 2", " ".join(map(str, first)), " ".join(map(str, second))], slots=2)[0]["tok"]
        assert got[0::2] == alone[id(first)] and got[1::2] == alone[id(second)], (first, second)


def traced(model: Path, tmp_path: Path, tokens: int, **env: str) -> Tuple[Dict[str, int], Dict[str, int]]:
    """nsys (cuda trace) over one session of one G line, a 1-token prompt and tokens - 1 one-row passes:
    ({runtime API call: count}, {kernel: launches})."""
    from test_dispatch_kernels import kernel_name, report
    nsys = shutil.which("nsys")
    assert nsys, "nsys not found"  # fail, not skip (ROADMAP V7)
    rep = tmp_path / f"rep{tokens}{''.join('_' + v for v in env.values())}"
    p = subprocess.run([nsys, "profile", "-o", str(rep), "--force-overwrite", "true", "-t", "cuda", str(EXE), "session",
                        str(model), "1", str(MAX_LEN)], input=line(PROMPTS[0], tokens) + "\n", capture_output=True,
                       text=True, timeout=600, env=environment(**env))
    assert p.returncode == 0 and '"tok"' in p.stdout, p.stdout[-1000:] + p.stderr[-2000:]
    api = {re.sub(r"_v\d+$", "", r["Name"]): int(r["Num Calls"]) for r in report(nsys, rep, "cuda_api_sum")}
    kernels: Dict[str, int] = {}
    for r in report(nsys, rep, "cuda_gpu_kern_sum"):
        name = kernel_name(r["Name"])
        kernels[name] = kernels.get(name, 0) + int(r["Instances"])
    return api, kernels


def test_a_decoded_token_launches_what_the_cost_model_counts(model, tmp_path):
    """The launches and waits of one decoded token [measured, nsys]: (a 33-token run - a 9-token run) / 24, the load
    and the prompt pass cancelling, against tools/carthage_cost/moe.py decode_token [calc] on the file's header (N5
    G593 (f); research/n5/results/n35/p11/q35_token_nsys_counts.json is the same measurement, recorded once). The
    event waits are the block's and the one stage_rows waits on; the stream wait is the token's read-back. Every
    kernel the family launches is named in research/n5/dispatch.json."""
    from test_dispatch_kernels import NAMED
    want = moe.decode_token(moe.shape(moe.header(str(model))))
    (api9, k9), (api33, k33) = traced(model, tmp_path, 9), traced(model, tmp_path, 33)
    token = {name: (api33.get(name, 0) - api9.get(name, 0)) / 24 for name in api33}
    print("one decoded token [measured]:", json.dumps({k: v for k, v in token.items() if v}))
    assert (sum(k33.values()) - sum(k9.values())) / 24 == token["cudaLaunchKernel"] == want["launches"] == 78
    assert token["cudaEventSynchronize"] == want["syncs"] + 1 == 4 and token["cudaStreamSynchronize"] == 1
    assert set(k9) == set(k33) and not [k for k in k33 if k not in NAMED], sorted(k33)
    assert "decode_attention_as1_kernel" not in k33  # the long class starts at 1,024 > MAX_LEN by default


def test_as1_launches_on_the_gated_layer_from_the_long_class(model, tmp_path):
    """N5 G613 (research/n5/dispatch.json attn.fp16.as1): with the long class from position 9, the 24 one-row passes
    between a 9- and a 33-token run (positions 9 .. 32) take decode_attention_as1_kernel once each (one attention
    layer) instead of decode_attention_kv1_kernel, with the same launches per token."""
    from test_dispatch_kernels import NAMED
    _, k9 = traced(model, tmp_path, 9, CARTHAGE_LONG_MIN_POS="9")
    _, k33 = traced(model, tmp_path, 33, CARTHAGE_LONG_MIN_POS="9")
    assert "decode_attention_as1_kernel" not in k9
    assert k33["decode_attention_as1_kernel"] == 24 and k33["decode_attention_kv1_kernel"] == k9["decode_attention_kv1_kernel"]
    assert (sum(k33.values()) - sum(k9.values())) / 24 == 78
    assert re.search(r"\bdecode_attention_as1_kernel\b", NAMED)
