"""N35 stage 6 P4 (research/n5/plans/2026-11-18_kat_stage6_snapshots_reuse_cancel.md D7, P4 and review rounds 1 to 4;
register G410, G617): a cancel read inside a prefill group. The engine read the cancel flag between groups only (G410),
so a stop waited for the whole group (up to 3.0 s on KAT [estimate]). It is now also read after each MoE layer of a
batched group, on the host right after that layer's routing sync (no sync added). On a stop inside a group the slot
returns to the group's start: the length is not advanced (the group commits nothing) and the recurrent state is loaded
back (Engine::state_load's copy) from the group-start state: this call's grid snapshot at that position when the
previous group took one, else a copy of the state queued on the compute stream before the group. Nothing of the group
is published, and the next request reuses the rows before the group.

On the tiny model of tests/q35_dn.py (DeltaNet, attention, DeltaNet; every layer MoE). The test knob: with
Engine::set_stop_after(n), CARTHAGE_TEST_FAULT=stop_in_group:L moves that stop from before group n + 1 to after the
first L layers of it. Each case is held against the stop between groups at the same group (the group's start: the
length and Engine::kv_digest, which folds the committed K / V rows and every DeltaNet layer's S and window).
Mutant: stop_no_restore (the group-start state not loaded back).

GPU: run under tools/measuring_lock.py run --."""
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pytest

import q35_dn
from test_native_q35_tiny import EXE, environment

ROOT = Path(__file__).resolve().parents[1]
CHILD = ROOT / "tests/q35_serving_child.py"

R = 512
LONG = 1664
N = 3 * R + 37
V = q35_dn.TINY.vocab
LAYERS = len(q35_dn.TINY.types)  # 3, each with MoE: the stop is read after each of them
Out = List[Dict[str, Any]]


@pytest.fixture(scope="module")
def model(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("q35cancel")
    q35_dn.TINY.write_checkpoint(d / "ckpt")
    q35_dn.cq.convert(str(d / "ckpt"), str(d / "model.cbin"), max_len=LONG, threads=1)
    return d / "model.cbin"


def prompt(n: int, seed: int = 7) -> List[int]:
    return [(seed + 13 * i + (i * i) % 11) % V for i in range(n)]


def fresh_rows(n: int, seed: int) -> List[int]:
    return [(seed * 5 + 31 * i + (i * i * i) % 17) % V for i in range(n)]


def ids(cmd: str, rows: Sequence[int]) -> str:
    return f"{cmd} " + " ".join(map(str, rows))


def snap(model: Path, lines: Sequence[str], **env: str) -> Out:
    """One engine (`carthage-native snapshots`, tests/test_q35_grid_snapshots.py) over the lines: one report each."""
    assert EXE.is_file(), "native build missing (make native)"
    p = subprocess.run([str(EXE), "snapshots", str(model), str(LONG), str(R)], input="\n".join(lines) + "\n",
                       capture_output=True, text=True, timeout=300, env=environment(**env))
    assert p.returncode == 0, p.stdout[-1000:] + p.stderr[-2000:]
    out = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
    assert len(out) == len(lines), p.stdout[-1000:]
    return out


A600 = prompt(N)
CASES = {  # name: (env, the lines before the stopped call, its A value, its rows, the group's start)
    # groups of one piece, snapshots on: group 2 starts at 512, where group 1's piece took a grid snapshot
    "grid_snapshot": ({"CARTHAGE_MOE_SHARE": "1"}, ["Q 1"], 1, A600, R),
    # the same with snapshots off: the state copied before the group
    "copy_snapshots_off": ({"CARTHAGE_MOE_SHARE": "1"}, ["Q 0"], 1, A600, R),
    # the default groups of three from row 0: one group of three pieces stopped inside, back to an empty slot
    "three_pieces_from_0": ({}, ["Q 1"], 0, A600, 0),
    # a continuation from 600 (off the grid): its first group, [600, 1024) and [1024, 1536), starts on no snapshot
    "continuation": ({}, ["Q 1", ids("P", A600[:600])], 0, A600[600:], 600),
}


@pytest.mark.parametrize("layer", [1, LAYERS])
@pytest.mark.parametrize("case", CASES)
def test_a_a_stop_inside_a_group_returns_the_slot_to_the_group_start(model, case, layer):
    """The stopped call reports the stop after `layer` layers of the group; the slot's length and state digest equal
    those of the stop between groups at the same group, and the call keeps no snapshot."""
    env, before, n, rows, start = CASES[case]
    lines = [*before, f"A {n}", ids("P", rows), "K"]
    ref = snap(model, lines, **env)
    got = snap(model, lines, CARTHAGE_TEST_FAULT=f"stop_in_group:{layer}", **env)
    p, q = ref[-2], got[-2]
    assert p["stopped"] is True and p["len"] == start and p["stop_layer"] == 0, p
    assert q["msg"] == "ok" and q["stopped"] is True and q["stop_layer"] == layer, q
    assert q["len"] == start and got[-1]["kv"] == ref[-1]["kv"], (q, got[-1], ref[-1])
    assert q["snaps"] == [] and q["pending"] == 0, q


@pytest.mark.parametrize("case", CASES)
def test_a_mutant_no_restore_leaves_the_state_ahead(model, case):
    """Mutant stop_no_restore: the length is the group's start but the DeltaNet state has advanced through the
    group's layers: the digest differs from the stop between groups."""
    env, before, n, rows, start = CASES[case]
    lines = [*before, f"A {n}", ids("P", rows), "K"]
    ref = snap(model, lines, **env)
    got = snap(model, lines, CARTHAGE_TEST_FAULT=f"stop_in_group:{LAYERS},stop_no_restore", **env)
    assert got[-2]["len"] == start and got[-2]["stop_layer"] == LAYERS, got[-2]
    assert got[-1]["kv"] != ref[-1]["kv"], got[-1]


def test_a_the_knob_alone_changes_nothing(model):
    """stop_in_group without a stop requested: the prefill runs whole, its tokens, snapshots and digest those of a
    run without the knob."""
    lines = ["Q 1", ids("P", A600), "K"]
    ref = snap(model, lines)
    got = snap(model, lines, CARTHAGE_TEST_FAULT="stop_in_group:1")
    assert got[1]["stopped"] is False and got[1]["tok"] == ref[1]["tok"], got[1]
    assert got[1]["snaps"] == ref[1]["snaps"] and got[2]["kv"] == ref[2]["kv"]


@pytest.mark.parametrize("snaps", ["1", "0"])
def test_a_the_next_prefill_after_an_in_group_stop_equals_a_fresh_one(model, snaps):
    """After the stop inside group 2, the same slot continues the same prompt from the group's start (512), grid
    snapshots on and off, and ends with the tokens, last-row logits, snapshots and digest of the whole prompt
    prefilled at once on a fresh engine (Codex P4 round 3: the slot is not left marked torn)."""
    env = {"CARTHAGE_MOE_SHARE": "1"}
    ref = snap(model, [f"Q {snaps}", ids("P", A600), "K"], **env)
    got = snap(model, [f"Q {snaps}", "A 1", ids("P", A600), "A off", ids("P", A600[R:]), "K"],
               CARTHAGE_TEST_FAULT="stop_in_group:2", **env)
    assert got[2]["stopped"] is True and got[2]["len"] == R and got[2]["stop_layer"] == 2, got[2]
    again = got[4]
    assert again["msg"] == "ok" and again["stopped"] is False and again["tok"] == ref[1]["tok"], again
    assert again["logits"] == ref[1]["logits"], (again, ref[1])
    assert [s["pos"] for s in again["snaps"]] == ([2 * R, 3 * R] if snaps == "1" else [])
    assert [s["fnv"] for s in again["snaps"]] == [s["fnv"] for s in ref[1]["snaps"][1:]]
    assert got[5]["kv"] == ref[2]["kv"]


# --------------------------------------------------------------- through the serving C ABI, with prefix reuse


def serve(model: Path, ops: Sequence[list], env: Dict[str, str], reuse: bool = True) -> Out:
    ops = [["call", "set_reuse", [R if reuse else 0]], *ops]
    p = subprocess.run([sys.executable, str(CHILD), str(model), str(LONG), json.dumps(ops)], capture_output=True,
                       text=True, timeout=600, env=environment(**env))
    assert p.returncode == 0, p.stdout[-1000:] + p.stderr[-3000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out[0]["error"] is None, out[0]
    return out[1:]


A = prompt(1100)  # its request publishes snapshots at 512 and 1,024
ABI = {  # name: (the stopped request, set_stop_after's n): both restore A's 512 first
    "first_group": (A[:600] + fresh_rows(500, 1), 0),    # [512, 1024) stopped: back to the restored 512 (a copy)
    "second_group": (A[:600] + fresh_rows(1000, 2), 1),  # [1024, 1536) stopped: back to its own 1,024 snapshot
}


@pytest.mark.parametrize("mutant", ["", "stop_no_restore"])
@pytest.mark.parametrize("case", ABI)
def test_b_the_next_request_equals_a_cold_engine_and_reuses_the_rows_before_the_group(model, case, mutant):
    """Groups of one piece (CARTHAGE_MOE_SHARE=1), reuse on. A, then a request stopped inside a group: it returns no
    token (finish callback), its state digest is that of the stop between groups at that group, nothing is published
    (the store keeps A's 512, the entries above the restore point being dropped by the rewrite), and the same request
    next restores 512 and equals a cold engine by tokens, logits and digest. Mutant stop_no_restore: the digest after
    the stop differs."""
    b, n = ABI[case]
    env = {"CARTHAGE_MOE_SHARE": "1"}
    fault = ",".join(x for x in ("stop_in_group:2", mutant) if x)
    ops = [["gen", A, 4], ["call", "set_stop_after", [n]], ["stream", b, 4, -1], ["call", "state_digest", []],
           ["call", "set_stop_after", [-1]], ["snaps"], ["gen", b, 8]]
    between = serve(model, ops, env)
    warm = serve(model, ops, {**env, "CARTHAGE_TEST_FAULT": fault})
    cold = serve(model, [["gen", b, 8]], env, reuse=False)
    stopped, digest, snaps, again = warm[2], warm[3], warm[5], warm[6]
    assert stopped["error"] is None and stopped["finish"] == "callback" and stopped["emitted"] == 0, stopped
    assert stopped["stats"]["published"] == between[2]["stats"]["published"], stopped
    assert [s[0] for s in snaps["snaps"]] == [R], snaps
    assert again["error"] is None and again["k"] == R, again
    assert all(again[k] == cold[0][k] for k in ("tok", "sha", "digest")), (again, cold[0])
    assert (digest["value"] == between[3]["value"]) == (not mutant), (digest, between[3])


# --------------------------------------------------------------- the real flag, set from another thread


@pytest.mark.parametrize("mutant", ["", "stop_knob_only"])
def test_c_the_real_flag_set_during_a_group_returns_the_slot_to_the_group_start(model, mutant):
    """The driver's C ms line: Engine::set_stop on a std::atomic<bool> another thread sets after ms milliseconds of a
    prefill of 1,573 rows (one batched group of three pieces from row 0, then a 37-row tail group), no test knob. Over
    delays across the prefill, some stops land inside the group (stop_layer > 0); each returns the slot to the group's
    start, by length and digest (row 0: the empty slot's). Mutant stop_knob_only: the per-layer check reads only the
    test knob, so every stop waits for the group's end (no stop_layer > 0)."""
    env = {"CARTHAGE_TEST_FAULT": mutant} if mutant else {}
    rows = " ".join(map(str, A600))
    empty = snap(model, ["K"])[0]["kv"]
    whole = snap(model, [f"C 100000 {rows}"], **env)[0]
    assert whole["msg"] == "ok" and whole["stopped"] is False, whole
    delays = [max(1, round(whole["ms"] * f / 20)) for f in range(1, 16)]
    out = snap(model, [ln for d in delays for ln in ("Z", f"C {d} {rows}", "K")], **env)
    calls, kvs = out[1::3], out[2::3]
    inside = [(c, k) for c, k in zip(calls, kvs, strict=True) if c["stopped"] and c["stop_layer"] > 0]
    assert bool(inside) == (not mutant), [(c["stopped"], c.get("stop_layer"), c["len"], c["ms"]) for c in calls]
    for c, k in inside:
        assert 1 <= c["stop_layer"] <= LAYERS and c["len"] == 0 and k["kv"] == empty, (c, k)
