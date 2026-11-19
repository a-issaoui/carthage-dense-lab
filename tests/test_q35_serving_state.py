"""N35 P10, serving safety, and stage 6 P3, prefix reuse on: the tiny qwen3_5_moe model (tests/q35_dn.py: Gated
DeltaNet, gated attention, Gated DeltaNet) through the serving C ABI (native/capi_dense.cpp, runtime/native_dense.py).

A DeltaNet layer's state S and conv window cannot be rolled back to a partial length without a snapshot. With reuse
off every request starts from a reset slot; with reuse on (stage 6 P3: grid snapshots every R = 512 rows) a request
below the first grid position (every request of this 64-row model) is a counted miss that also starts from a reset
slot. Held here against a fresh engine in its own process, by tokens, the bytes of every step's logits and (reuse on)
the full state digest: the same prompt twice, a prompt after a callback stop, after a prefill stopped between its
pieces, and after a prompt it shares a prefix with. Each is run again with the reset broken
(CARTHAGE_TEST_FAULT=dn_keep_state keeps S, dn_keep_window the conv window) and must then differ. Warm and the three
kinds of speculation are refused by name (they roll back rows a decode or a verify pass wrote; stage 6 D8); the same
calls on an attention-only model of the family are accepted, so the refusal is the recurrent state's. Requests past
the grid are tests/test_q35_reuse.py's. GPU: run under tools/measuring_lock.py run --."""
import dataclasses
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pytest

import q35_dn
from test_native_q35_tiny import PROMPTS, environment

ROOT = Path(__file__).resolve().parents[1]
CHILD = ROOT / "tests/q35_serving_child.py"
MAX_LEN = q35_dn.MAX_LEN
STEPS = 16
V = q35_dn.TINY.vocab
A = PROMPTS[1]  # 20 rows
B = A[:12] + [(3 + 29 * i) % V for i in range(8)]  # A's first 12 rows, then its own
C = PROMPTS[2]
D = [(1 + 17 * i) % V for i in range(20)]
NAME = "recurrent state (Gated DeltaNet)"
KEEP = ("dn_keep_state", "dn_keep_window")
PIECES = {"CARTHAGE_DENSE_PREFILL_CHUNK": "8"}  # a 20-row prompt in pieces of 8, 8 and 4

# what the engine served before the request under test -> (the operations, the knobs, the request)
BEFORE: Dict[str, Any] = {
    "the_same_prompt": ([["gen", A, STEPS]], {}, A),
    "another_prompt": ([["gen", C, STEPS]], {}, A),
    "a_shared_prefix": ([["gen", A, STEPS]], {}, B),
    "a_callback_stop": ([["stream", D, STEPS, 3]], {}, A),
    "a_stopped_prefill": ([["call", "set_stop_after", [1]], ["stream", D, STEPS, -1], ["call", "set_stop_after", [-1]]],
                          PIECES, A),
}


def serve(model: Path, ops: Sequence[list], **env: str) -> List[Dict[str, Any]]:
    """One engine in its own process over the operations: one result each."""
    p = subprocess.run([sys.executable, str(CHILD), str(model), str(MAX_LEN), json.dumps(ops)], capture_output=True,
                       text=True, timeout=300, env=environment(**env))
    assert p.returncode == 0, p.stdout[-1000:] + p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def model(tmp_path_factory) -> Path:
    return q35_dn.build(tmp_path_factory.mktemp("q35serve"))


@pytest.fixture(scope="module")
def fresh(model) -> Dict[str, Dict[str, Any]]:
    """Each request as a fresh engine's first, under the knobs of its case."""
    return {case: serve(model, [["gen", prompt, STEPS]], **env)[0] for case, (_, env, prompt) in BEFORE.items()}


REUSE_ON = [["call", "set_reuse", [512]]]


def after(model: Path, case: str, reuse: bool = False, **env: str) -> List[Dict[str, Any]]:
    ops, knobs, prompt = BEFORE[case]
    out = serve(model, [*(REUSE_ON if reuse else []), *ops, ["gen", prompt, STEPS]], **knobs, **env)
    assert all(r["error"] is None for r in out), out
    return out[1:] if reuse else out


def same(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    return all(a[k] == b[k] for k in ("tok", "sha", "fnv", "digest"))


def test_a_fresh_engine_decodes(fresh):
    for case, r in fresh.items():
        assert r["error"] is None and r["k"] == 0 and len(r["tok"]) == STEPS, (case, r)
    assert fresh["the_same_prompt"]["sha"] != fresh["a_shared_prefix"]["sha"]  # the comparison below sees a prompt
    # the piece size is not under test: a case under other knobs has its own fresh engine
    assert fresh["the_same_prompt"]["tok"] == fresh["a_stopped_prefill"]["tok"]


@pytest.mark.parametrize("reuse", [False, True], ids=["reuse_off", "reuse_on"])
@pytest.mark.parametrize("case", BEFORE)
def test_a_request_equals_a_fresh_engine(model, fresh, case, reuse):
    out = after(model, case, reuse)
    assert same(out[-1], fresh[case]), case
    assert out[-1]["k"] == 0  # prefilled from 0, whatever it shares with the request before
    if reuse:  # below the first grid position: every prefilled request is a counted miss, none restores
        st = out[-1]["stats"]
        assert st["restores"] == 0 and st["reuse_miss"] == sum(1 for r in out if "sha" in r or "finish" in r), st
        chunk = int(BEFORE[case][1].get("CARTHAGE_DENSE_PREFILL_CHUNK", 512))
        assert st["last_chunk"] == chunk and st["entries"] == 0, st
    if case == "the_same_prompt":
        assert same(out[0], out[1])
    if case == "a_callback_stop":
        assert out[0]["finish"] == "callback" and len(out[0]["tok"]) == 3
    if case == "a_stopped_prefill":  # no token: the prefill stopped after its first group, rows left in the slot
        assert out[1]["finish"] == "callback" and out[1]["emitted"] == 0 and out[1]["tok"] == []


@pytest.mark.parametrize("reuse", [False, True], ids=["reuse_off", "reuse_on"])
@pytest.mark.parametrize("keep", KEEP)
@pytest.mark.parametrize("case", BEFORE)
def test_a_reset_that_keeps_a_stale_state_is_caught(model, fresh, case, keep, reuse):
    """The mutants: the reset leaves S, or the conv window, as the request before left it."""
    first = serve(model, [["gen", BEFORE[case][2], STEPS]], **BEFORE[case][1], CARTHAGE_TEST_FAULT=keep)[0]
    assert same(first, fresh[case])
    stale = after(model, case, reuse, CARTHAGE_TEST_FAULT=keep)[-1]
    assert stale["sha"] != fresh[case]["sha"], (case, keep)


# the call -> the words its refusal carries beside the family's (prefix reuse is on since stage 6 P3: ACCEPTED)
REFUSED = [
    (["call", "warm", [A]], "warm"),
    (["call", "set_lookup", [-7]], "prompt-lookup speculation"),
    (["call", "set_lookup", [4, 3]], "prompt-lookup speculation"),
    (["stream", A, 4, -1, {"lookup": -7}], "prompt-lookup speculation"),
    (["stream", A, 4, -1, {"prediction": [1, 2, 3]}], "predicted-output speculation"),
    (["call", "set_draft", [None, 4]], "draft-model speculation"),
]
ACCEPTED = [["call", "set_reuse", [0]], ["call", "set_lookup", [0]], ["call", "set_draft", [None, 0]],
            ["stream", C, 4, -1, {"lookup": 0}], ["call", "set_reuse", [64]], ["call", "set_reuse", [512]],
            ["call", "reuse_grid", []], ["call", "set_reuse", [0]]]


def test_warm_and_speculation_are_refused_by_name_and_reuse_is_accepted(model, fresh):
    ops = [op for op, _ in REFUSED] + [["call", "set_draft", [str(model), 4]]]
    out = serve(model, [*ops, *ACCEPTED, ["gen", A, STEPS]])
    for (op, words), r in zip(REFUSED + [(ops[-1], "draft-model speculation")], out, strict=False):
        assert r["error"] and NAME in r["error"] and words in r["error"], (op, r)
    for op, r in zip(ACCEPTED, out[len(ops):], strict=False):
        assert r["error"] is None, (op, r)
    assert out[len(ops) + 6]["value"] == 512  # reuse on a recurrent family: the snapshot grid R, whatever the value
    assert same(out[-1], fresh["the_same_prompt"])  # a refusal changes nothing: the engine serves as a fresh one


def test_a_model_without_recurrent_state_is_not_refused(tmp_path):
    """The control of the test above: three attention layers, the same family and file format, and every setter the
    recurrent model refuses is accepted (the draft model aside: a second engine)."""
    flat = q35_dn.build(tmp_path, dataclasses.replace(q35_dn.TINY, types=("full_attention",) * 3))
    ops = [["call", "set_reuse", [64]], ["call", "set_reuse", [512]], ["call", "warm", [A]], ["call", "set_lookup", [-7]],
           ["call", "set_lookup", [4, 3]], ["stream", A, 4, -1, {"lookup": -7}], ["stream", A, 4, -1, {"prediction": [1, 2, 3]}]]
    out = serve(flat, ops)
    assert [r["error"] for r in out] == [None] * len(ops), out


def test_a_draft_model_with_recurrent_state_is_refused(model, tmp_path):
    """The draft engine rolls back as the target does (DC1, DPR), so a recurrent draft is refused at its load, by name,
    on a target that has no recurrent state itself; the target then serves as before."""
    flat = q35_dn.build(tmp_path, dataclasses.replace(q35_dn.TINY, types=("full_attention",) * 3))
    out = serve(flat, [["call", "set_draft", [str(model), 4]], ["call", "set_draft", [None, 4]], ["gen", A, 4]])
    assert out[0]["error"] and NAME in out[0]["error"] and "draft-model speculation" in out[0]["error"], out
    assert out[1]["error"] and "no draft model loaded" in out[1]["error"], out  # the refused draft was not kept
    assert out[2]["error"] is None, out
