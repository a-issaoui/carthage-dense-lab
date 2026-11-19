"""N35 stage 6 P3 (research/n5/plans/2026-11-18_kat_stage6_snapshots_reuse_cancel.md P3, D2, D4 and review rounds 1
to 4; register G431, G607, G608 d): prefix reuse for a family with recurrent state through the serving C ABI
(native/capi_dense.cpp, native/snapshot_store.h), on the tiny qwen3_5_moe model of tests/q35_dn.py (DeltaNet,
attention, DeltaNet) converted with a RoPE table long enough for three pieces of R = 512 rows.

The rule (round 4 item 1): RestoredState(P) = ColdPrefillState(P) for every prompt P, whatever the slot held before.
A request looks up the deepest grid snapshot mR <= n - 1 whose prefix ids equal P's id for id (never by length),
restores it (Engine::state_load and the K / V length set back), and prefills only [mR, n) cut at absolute multiples
of R; no snapshot: a counted miss (reuse_miss) and a fresh batched prefill from row 0. The snapshots a request's
prefill crosses are published only when the request ends well; a request that rewrites the slot from row k first
drops every entry past k (their K / V rows go). Every case is held against a cold engine by token ids, the bytes of
every step's logits and the full state digest (cdense_state_digest: the committed K / V rows and every DeltaNet
layer's S and window). The cold engine is the same requests with reuse off, each request reset and prefilled from
row 0 (tests/test_q35_serving_state.py holds that equal to a fresh process). Each gate's mutant
(CARTHAGE_TEST_FAULT, native/capi_dense.cpp capi_fault) is run and must fail it.

GPU: run under tools/measuring_lock.py run --."""
import json
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pytest

import q35_dn
from test_native_q35_tiny import environment

ROOT = Path(__file__).resolve().parents[1]
CHILD = ROOT / "tests/q35_serving_child.py"
sys.path.insert(0, str(ROOT / "tools"))
import convert_q35 as cq  # noqa: E402

R = 512
LONG = 1664
STEPS = 8
V = q35_dn.TINY.vocab
Out = List[Dict[str, Any]]


def prompt(n: int, seed: int = 7) -> List[int]:
    return [(seed + 13 * i + (i * i) % 11) % V for i in range(n)]


def fresh_rows(n: int, seed: int) -> List[int]:
    """Rows no prompt above shares (another formula): a diverging message."""
    return [(seed * 5 + 31 * i + (i * i * i) % 17) % V for i in range(n)]


A = prompt(1100)  # snapshots at 512 and 1024


@pytest.fixture(scope="module")
def model(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("q35reuse")
    q35_dn.TINY.write_checkpoint(d / "ckpt")
    cq.convert(str(d / "ckpt"), str(d / "model.cbin"), max_len=LONG, threads=1)
    return d / "model.cbin"


def serve(model: Path, ops: Sequence[list], reuse: bool = True, **env: str) -> Out:
    """One engine in its own process over the operations (tests/q35_serving_child.py), reuse on (512) or off."""
    ops = [["call", "set_reuse", [512 if reuse else 0]], *ops]
    p = subprocess.run([sys.executable, str(CHILD), str(model), str(LONG), json.dumps(ops)], capture_output=True,
                       text=True, timeout=600, env=environment(**env))
    assert p.returncode == 0, p.stdout[-1000:] + p.stderr[-3000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out[0]["error"] is None, out[0]
    return out[1:]


def same(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    return a["error"] is None and b["error"] is None and all(a[k] == b[k] for k in ("tok", "sha", "digest"))


def against_cold(model: Path, ops: Sequence[list], mutant: str = "", **env: str):
    """(warm results, cold results, every generation equal to the cold one: a warm request that fails is unequal)."""
    fault = {"CARTHAGE_TEST_FAULT": mutant} if mutant else {}
    warm = serve(model, ops, True, **env, **fault)
    cold = serve(model, ops, False, **env)
    at = [i for i, op in enumerate(ops) if op[0] in ("gen", "conv")]
    assert all(cold[i]["error"] is None for i in at), cold
    if any(ops[i][0] == "conv" for i in at):
        return warm, cold, all(warm[i]["error"] is None and all(same(a, b) for a, b in zip(
            warm[i]["turns"], cold[i]["turns"], strict=True)) for i in at)
    return warm, cold, all(same(warm[i], cold[i]) for i in at)


def gen(ids: List[int], steps: int = STEPS) -> list:
    return ["gen", ids, steps]


# --------------------------------------------------------------- G431 a: the deepest snapshot at or below the match


@pytest.mark.parametrize("mutant", ["", "reuse_first_found"])
def test_a_the_deepest_snapshot_at_or_below_the_match_is_restored(model, mutant):
    """A (1,100 rows) leaves snapshots at 512 and 1,024; the next prompt shares 1,060 rows: the restore point is 1,024
    (the deepest multiple of R at or below the match), not 512. Mutant: the first snapshot found (the shallowest)."""
    nxt = A[:1060] + fresh_rows(200, 1)
    warm, _, equal = against_cold(model, [gen(A), gen(nxt)], mutant)
    assert equal, warm
    assert warm[0]["k"] == 0 and (warm[1]["k"] == 2 * R) == (not mutant), warm[1]


# --------------------------------------------------------------- G431 b: only the suffix is prefilled


@pytest.mark.parametrize("mutant", ["", "reuse_from_zero"])
def test_b_only_rows_mR_to_n_are_prefilled(model, mutant):
    """The row counter (cdense_reuse_stats last_rows / rows_prefilled): a second turn that grows A to 1,400 rows
    restores 1,024 and prefills 376 rows, the first turn all 1,100. Mutant: the restore found, then a prefill from 0."""
    nxt = A + fresh_rows(300, 2)
    warm, _, equal = against_cold(model, [gen(A), gen(nxt)], mutant)
    assert equal, warm
    s0, s1 = warm[0]["stats"], warm[1]["stats"]
    assert (s0["last_k"], s0["last_rows"]) == (0, 1100)
    ok = (s1["last_k"], s1["last_rows"], s1["rows_prefilled"]) == (2 * R, 1400 - 2 * R, 1100 + 1400 - 2 * R)
    assert ok == (not mutant), s1


# --------------------------------------------------------------- G431 c and round 4: restore + replay = cold prefill

CASES = {  # name: (requests after A, the restore point of the last one)
    "second_turn": ([A + fresh_rows(120, 3)], 2 * R),             # the prefix grows: restore, run the suffix
    "diverging_turn": ([A[:700] + fresh_rows(400, 4)], R),       # it changes: restore at the longest common prefix
    "compaction": ([A[:540] + fresh_rows(60, 5)], R),            # it shrinks to a short prefix: an earlier snapshot
    "below_first": ([A[:300] + fresh_rows(500, 6)], 0),          # below the first snapshot: cold from row 0
}
MUTANTS = {  # the stale-state bugs other engines shipped: the length set back with the state left as it was, and a
    # snapshot found by its length instead of its ids
    "second_turn": ["reuse_keep_state"],
    "diverging_turn": ["reuse_keep_state", "reuse_by_length"],
    "compaction": ["reuse_keep_state"],
    "below_first": ["reuse_by_length"],
}


@pytest.mark.parametrize("case, mutant", [(c, m) for c in CASES for m in ["", *MUTANTS[c]]])
def test_c_restore_and_replay_equals_a_cold_prefill(model, case, mutant):
    """G431 c and round 4's four named cases: the prefix grows, changes, shrinks, and falls below the first snapshot.
    Tokens, every step's logits and the full state digest equal a cold engine's; the restore point is the expected
    one; a request below the first snapshot is a counted miss."""
    reqs, k = CASES[case]
    warm, _, equal = against_cold(model, [gen(A), *map(gen, reqs)], mutant)
    assert equal == (not mutant), (case, warm[-1])
    if not mutant:
        assert warm[-1]["k"] == k, warm[-1]
        assert warm[-1]["stats"]["reuse_miss"] == (2 if k == 0 else 1), warm[-1]["stats"]


# --------------------------------------------------------------- G431 d: a miss is counted and runs batched


@pytest.mark.parametrize("mutant", ["", "reuse_miss_chunk1"])
def test_d_a_miss_counts_and_runs_a_fresh_batched_prefill(model, mutant):
    """No snapshot: reuse_miss + 1 and one fresh prefill of the whole prompt in pieces of R (last_chunk 512), never
    row by row. Mutant: the miss prefills in pieces of 1 row (the silent fall llama.cpp shipped)."""
    p = prompt(600, 9)
    warm, _, equal = against_cold(model, [gen(p)], mutant)
    s = warm[0]["stats"]
    assert s["reuse_miss"] == 1 and s["restores"] == 0 and s["last_rows"] == 600, s
    assert (equal and s["last_chunk"] == R) == (not mutant), s  # row by row is also another kernel class


# --------------------------------------------------------------- G431 e: a stopped or failed pass commits nothing


@pytest.mark.parametrize("mutant", ["", "snap_keep", "snap_keep,reuse_publish_stopped"])
def test_e_a_stopped_prefill_publishes_nothing(model, mutant):
    """With groups of one piece (CARTHAGE_MOE_SHARE=1) B restores 512 and stops after its first group ([512, 1024)):
    A's 1,024 is dropped (its K / V rows are rewritten) and B's own 1,024 is not published, so the store holds 512
    only; B again restores 512 and equals a cold engine. snap_keep (the engine keeps a stopped call's records): the C
    ABI's identity check still publishes nothing. Mutant snap_keep + reuse_publish_stopped: a stop publishes."""
    b = A[:600] + fresh_rows(500, 7)
    ops = [gen(A), ["call", "set_stop_after", [1]], ["stream", b, 4, -1], ["snaps"], ["call", "set_stop_after", [-1]],
           gen(b)]
    warm, _, equal = against_cold(model, ops, mutant, CARTHAGE_MOE_SHARE="1")
    stopped, snaps, again = warm[2], warm[3], warm[5]
    assert stopped["finish"] == "callback" and stopped["emitted"] == 0, stopped
    # Codex r7 #3: the counters hold the rows the stopped prefill committed (one group of one piece after 512)
    st = stopped["stats"]
    assert (st["last_k"], st["last_rows"], st["rows_prefilled"]) == (R, R, 1100 + R), st
    assert equal, warm
    ok = [s[0] for s in snaps["snaps"]] == [R] and again["k"] == R
    assert ok == ("reuse_publish_stopped" not in mutant), (snaps, again["k"])


@pytest.mark.parametrize("mutant", ["", "reuse_keep_on_fail"])
def test_e_a_failed_pass_commits_nothing_and_the_next_request_starts_cold(model, mutant):
    """CARTHAGE_TEST_FAULT=hg1_before_wait:1 throws in the first row-path expert wait: the 4-row tail of a 1,028-row
    prompt that restored A's 512. The request fails; the store is emptied (round 2 item 4: a failure leaves a refused
    slot) and the next request is a counted miss from row 0, equal to a cold engine. Mutant: the store and the
    record kept after the failure."""
    f = A[:600] + fresh_rows(428, 8)
    fault = ",".join(x for x in ("hg1_before_wait:1", mutant) if x)
    warm = serve(model, [gen(A, 0), gen(f), ["snaps"], gen(f)], CARTHAGE_TEST_FAULT=fault)
    cold = serve(model, [gen(f)], False)
    assert warm[0]["error"] is None, warm[0]
    assert "test fault: hg1_before_wait" in (warm[1]["error"] or ""), warm[1]
    assert same(warm[3], cold[0]), warm[3]
    ok = warm[2]["snaps"] == [] and warm[3]["k"] == 0
    assert ok == (not mutant), (warm[2], warm[3]["k"])


# --------------------------------------------------------------- G431 f: a finite read-out after a restore


@pytest.mark.parametrize("mutant", ["", "reuse_nan_state"])
def test_f_the_read_out_after_a_restore_is_finite(model, mutant):
    """After a restore, every logit of every step is finite and so is every float of the state the replay carries on
    (G431 f, vLLM issue 62116's overflow): the snapshot it publishes at 1,536, counted float by float
    (cdense_snapshot_list). Mutant: the restore loads a block of NaN bytes. [measured] The logits stay finite under it
    (the tokens change): the state's own count is the check that sees it."""
    warm = serve(model, [gen(A), gen(A + fresh_rows(500, 9)), ["snaps"]],
                 **({"CARTHAGE_TEST_FAULT": mutant} if mutant else {}))
    assert warm[1]["k"] == 2 * R and warm[1]["error"] is None and warm[1]["finite"], warm[1]
    snaps = warm[2]["snaps"]
    assert [x[0] for x in snaps] == [R, 2 * R, 3 * R], snaps
    assert (all(x[2] == 0 for x in snaps)) == (not mutant), snaps


# --------------------------------------------------------------- G607 b: a 20-turn conversation replayed twice


@pytest.mark.parametrize("mutant", ["", "reuse_keep_state"])
def test_g607b_a_20_turn_conversation_replayed_twice_is_identical(model, mutant):
    """Twenty turns, each the previous prompt + its answer (8 decoded tokens) + 40 new rows, from a 200-row start to
    1,112 rows; the conversation played twice on one engine (the second play starts below the first snapshot again).
    Every turn of both plays equals the cold engine's, and the second play restores at the same points as the first."""
    conv = ["conv", prompt(200, 11), 20, 40, STEPS]
    warm, cold, _ = against_cold(model, [conv, conv], mutant)
    one, two = warm[0]["turns"], warm[1]["turns"]
    ref = cold[0]["turns"]
    assert all(same(a, b) for a, b in zip(cold[1]["turns"], ref, strict=True))
    equal = all(same(a, b) for a, b in zip(one, ref, strict=True)) and all(
        same(a, b) for a, b in zip(two, ref, strict=True))
    assert equal == (not mutant), [(a["k"], same(a, b)) for a, b in zip(one, ref, strict=True)]
    if not mutant:
        assert [t["k"] for t in one] == [t["k"] for t in two] and max(t["k"] for t in one) == 2 * R, [t["k"] for t in one]


# --------------------------------------------------------------- G607 c: a restore from each grid position


def test_g607c_a_restore_from_each_grid_position_continues_correctly(model):
    """A 1,600-row prompt leaves 512, 1,024 and 1,536; then one request per grid position, deepest first, each
    sharing mR + 30 rows: each restores mR and equals the cold engine."""
    a = prompt(1600, 12)
    reqs = [a[:m * R + 30] + fresh_rows(40, m) for m in (3, 2, 1)]
    warm, _, equal = against_cold(model, [gen(a), *map(gen, reqs)])
    assert equal and [r["k"] for r in warm[1:]] == [3 * R, 2 * R, R], [r["k"] for r in warm]


# --------------------------------------------------------------- G607 d: compaction and truncation invalidate


@pytest.mark.parametrize("mutant", ["", "reuse_keep_stale"])
@pytest.mark.parametrize("cut", ["compaction", "truncation"])
def test_g607d_compaction_and_truncation_invalidate(model, cut, mutant):
    """A, then a compaction (A's first 600 rows + 200 new) or a truncation (A's first 700 rows): the request restores
    512 and drops every snapshot past it (1,024: its K / V rows are rewritten); A again then restores 512, not the
    stale 1,024, and equals the cold engine. Mutant: nothing dropped (A again restores 1,024 over rewritten rows)."""
    mid = A[:600] + fresh_rows(200, 13) if cut == "compaction" else A[:700]
    warm, _, equal = against_cold(model, [gen(A), gen(mid), ["snaps"], gen(A)], mutant)
    assert equal == (not mutant), warm
    if not mutant:
        assert warm[1]["k"] == R and [s[0] for s in warm[2]["snaps"]] == [R] and warm[3]["k"] == R, warm


# --------------------------------------------------------------- G607 e: conversations alternating on one slot


B = fresh_rows(1100, 14)  # no row in common with A
SHARED = A[:600] + fresh_rows(500, 15)  # A's first 600 rows (a shared system prompt), then its own


@pytest.mark.parametrize("mutant", ["", "reuse_keep_stale", "reuse_by_length"])
@pytest.mark.parametrize("other", ["distinct", "shared_prefix"])
def test_g607e_two_conversations_alternating(model, other, mutant):
    """A, B, A, B on the one slot: no state of one reaches the other; each request equals the cold engine. With a
    shared 600-row prefix, the switch restores 512 both ways."""
    b = B if other == "distinct" else SHARED
    warm, _, equal = against_cold(model, [gen(A), gen(b), gen(A), gen(b)], mutant)
    assert equal == (not mutant), [r["k"] for r in warm]
    if not mutant:
        assert [r["k"] for r in warm] == ([0, 0, 0, 0] if other == "distinct" else [0, R, R, R])


# (reuse_keep_stale is not a mutant here: the entry it keeps is never matched, A rewrites the same rows)
@pytest.mark.parametrize("mutant", ["", "reuse_by_length"])
def test_g607e_interrupted_switching(model, mutant):
    """A cancelled mid-prefill (stopped after its first group, groups of one piece), then B, then A, then A + more:
    each equal to the cold engine."""
    ops = [["call", "set_stop_after", [1]], ["stream", A, 4, -1], ["call", "set_stop_after", [-1]], gen(SHARED), gen(A),
           gen(A + fresh_rows(100, 16))]
    warm, _, equal = against_cold(model, ops, mutant, CARTHAGE_MOE_SHARE="1")
    assert warm[1]["finish"] == "callback" and warm[1]["emitted"] == 0, warm[1]
    assert equal == (not mutant), [r.get("k") for r in warm]
    if not mutant:
        assert [warm[3]["k"], warm[4]["k"], warm[5]["k"]] == [0, R, 2 * R], warm


# --------------------------------------------------------------- G607 f: eviction never changes an output


def ladder() -> List[list]:
    """A conversation under a cap of three entries (two cells + one entry of copy headroom, Codex r6 #2): 1,100 rows (512 and 1,024), then a turn sharing 600 rows and growing
    to 1,600 (restore 512; its two new cells need room: 1,024 is invalidated, 512 evicted), the same turn grown by 30
    rows (restore 1,536), then a compaction to 700 rows (512 was evicted: a miss from row 0)."""
    a = prompt(1600, 17)
    b = a[:600] + fresh_rows(1000, 18)
    return [gen(a[:1100]), gen(b), gen(b + fresh_rows(30, 19)), gen(a[:700] + fresh_rows(100, 20))]


def test_g607f_eviction_under_a_small_cap_never_changes_an_output(model):
    """The byte ledger's cap lowered to two entries (cdense_set_snapshot_cap): a request's staged cells evict the least
    recently used entries to fit (Codex r2 #1); a request whose snapshot was evicted misses and replays from a
    shallower one or from row 0. Every output equals the cold engine; evictions happened; the ledger and the bytes
    held stayed within the cap. (The store's own tests hold an eviction's index invariant with mutants:
    tests/test_snapshot_store.py evict_keep_index, evict_pinned.)"""
    warm, _, equal = against_cold(model, [["call", "set_snapshot_cap_entries", [3]], *ladder()])
    assert equal, [r.get("k") for r in warm]
    s = warm[-1]["stats"]
    assert s["evicted"] > 0 and s["entries"] <= 2 and s["held_peak"] <= s["cap_bytes"], s
    assert s["ledger_peak"] <= s["cap_bytes"] == 3 * s["slot_bytes"], s
    assert [r["k"] for r in warm[1:]] == [0, R, 3 * R, 0], [r["k"] for r in warm]


def test_g607f_a_pinned_snapshot_survives_the_cap(model):
    """The frozen prefix (cdense_snapshot_pin, P5 passes the end of system + tools): with the cap at two entries and
    512 pinned, the 1,600-row turn cannot evict it, so its two cells are refused (counted; that request takes no
    snapshot, D2's bound on what the engine harvests), and the compaction to 700 rows restores 512; equal to cold."""
    warm, _, equal = against_cold(model, [["call", "set_snapshot_cap_entries", [3]],
                                            ["call", "snapshot_pin", [600]], *ladder()])
    assert equal, warm
    s = warm[-1]["stats"]
    assert warm[-1]["k"] == R and s["refused"] >= 2 and s["evicted"] == 0 and s["held_peak"] <= s["cap_bytes"], warm


# --------------------------------------------------------------- the budget and the key


def test_the_budget_is_d2s_formula(model):
    """cap_bytes = entry_bytes x min(max_len / R + 1, floor((MemAvailable - reserve) / entry_bytes)), the reserve a
    quarter of MemAvailable (a stated bound until O2 measures it); stated in the stats, the ledger under it."""
    out = serve(model, [gen(A, 0)])
    s = out[0]["stats"]
    assert s["entry_bytes"] == 74752, s  # the tiny model's Engine::state_bytes(), 2 DeltaNet layers [calc, P2]
    # Codex r7 #2: an entry is charged its state plus the most its ids (max_len int32) and its key can take
    assert s["slot_bytes"] > s["entry_bytes"] + 4 * LONG, s
    assert s["grid"] == R and s["cap_bytes"] == s["slot_bytes"] * min(LONG // R + 1, s["cap_bytes"] // s["slot_bytes"])
    assert s["cap_bytes"] == s["slot_bytes"] * (LONG // R + 1), s  # this host has the room for the whole grid
    assert s["ledger_bytes"] == 2 * s["slot_bytes"] and s["entries"] == 2, s


def test_reuse_off_takes_no_snapshot_and_publishes_nothing(model):
    out = serve(model, [gen(A), ["snaps"]], False)
    assert out[1]["snaps"] == [] and out[0]["stats"]["published"] == 0 and out[0]["stats"]["reuse_miss"] == 0


# --------------------------------------------------------------- a stop during decode publishes, a stop in the prefill
# does not (Codex P3 review: the commit point is the end of the prompt's prefill, G431 e)


def ids_fnv(rows: Sequence[int]) -> str:
    h = 0xcbf29ce484222325
    for c in struct.pack(f"<{len(rows)}i", *rows):
        h = ((h ^ c) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


@pytest.mark.parametrize("api", ["stream", "stream_ex"])
@pytest.mark.parametrize("end", ["callback_stop", "stop_token"])
def test_a_request_stopped_during_decode_publishes_its_prefill_snapshots(model, api, end):
    """A 1,100-row prompt ended in decode, by the callback after 3 tokens or by a stop token (the first greedy token
    from the third on that has not appeared before), through cdense_stream and cdense_stream_ex: its prefill finished,
    so its grid snapshots are states of the prompt's prefix and are published. They equal a cold engine's (reuse on,
    the prompt prefilled alone) by position, state bytes and prefix ids; the next turn restores 1,024 from them and
    equals the cold engine by tokens, every step's logits and the full state digest."""
    tok = serve(model, [gen(A)], False)[0]["tok"]
    stop = next(t for i, t in enumerate(tok) if i >= 2 and t not in tok[:i])
    keep, kw = (3, {}) if end == "callback_stop" else (-1, {"stop_ids": [stop]})
    nxt = gen(A + fresh_rows(120, 21))
    warm = serve(model, [[api, A, STEPS, keep, kw], ["snaps"], nxt])
    ref = serve(model, [gen(A, 0), ["snaps"]])
    cold = serve(model, [nxt], False)
    assert warm[0]["error"] is None and warm[0]["finish"] == ("callback" if end == "callback_stop" else "stop"), warm[0]
    assert warm[0]["tok"] == tok[:3 if end == "callback_stop" else tok.index(stop)], (warm[0], tok)
    snaps = warm[1]["snaps"]
    assert [s[0] for s in snaps] == [R, 2 * R] and snaps == ref[1]["snaps"], (snaps, ref[1])
    assert [s[3] for s in snaps] == [ids_fnv(A[:R]), ids_fnv(A[:2 * R])]
    assert warm[2]["k"] == 2 * R and same(warm[2], cold[0]), warm[2]


@pytest.mark.parametrize("api", ["stream", "stream_ex"])
@pytest.mark.parametrize("where", ["between_groups", "after_an_in_group_snapshot"])
def test_a_request_stopped_in_its_prefill_publishes_nothing(model, api, where):
    """A cancel in the prefill itself, through both stream calls: groups of one piece (CARTHAGE_MOE_SHARE=1) stopped
    after the first group of a 1,100-row prompt, or the default groups stopped after the first group of a
    1,600-row prompt (two pieces, 1,024 rows), whose snapshots were taken inside that group. Nothing is
    published either way; the same
    prompt next is a counted miss and equals the cold engine. (A cancel at a layer inside a group is stage 6 P4: today
    the flag is read between groups only.)"""
    p, env = (A, {"CARTHAGE_MOE_SHARE": "1"}) if where == "between_groups" else (prompt(1600, 22), {})
    ops = [["call", "set_stop_after", [1]], [api, p, 4, -1], ["snaps"], ["call", "set_stop_after", [-1]], gen(p)]
    warm, _, equal = against_cold(model, ops, **env)
    assert warm[1]["error"] is None and warm[1]["finish"] == "callback" and warm[1]["emitted"] == 0, warm[1]
    assert warm[2]["snaps"] == [] and warm[1]["stats"]["published"] == 0, warm[2]
    # the first group: one piece, or two at the default share [measured: the engine groups 1,600 rows as 2 + 1 pieces]
    done = R if where == "between_groups" else 2 * R  # (Codex r7 #3)
    st = warm[1]["stats"]
    assert (st["last_rows"], st["rows_prefilled"]) == (done, done), st
    assert equal and warm[4]["k"] == 0 and warm[4]["stats"]["reuse_miss"] == 2, warm[4]


# --------------------------------------------------------------- Codex round 2: one ledger, counters that never fall


@pytest.mark.parametrize("mutant", ["", "reuse_stage_uncharged"])
@pytest.mark.parametrize("cap", ["four_entries", "derived"])
def test_the_ledger_holds_staged_snapshots_within_the_cap(model, cap, mutant):
    """Two unrelated max-length prompts (1,648 rows, three grid cells each): the second is a miss that drops the
    first's three entries (spares) while its prefill harvests three more. The staged snapshots are charged to the
    ledger before the prefill, spares freed and old entries evicted to make room, so the ledger's peak and the bytes
    the reuse path really held (store buffers + the harvested vectors, counted apart) stay within the cap; outputs
    equal the cold engine. Mutant: the staged blocks not charged (the spares stay beside the harvested vectors)."""
    a, b = prompt(1648, 31), fresh_rows(1648, 32)
    pre = [["call", "set_snapshot_cap_entries", [4]]] if cap == "four_entries" else []  # 3 cells + 1 copy headroom
    warm, _, equal = against_cold(model, [*pre, gen(a), gen(b)], mutant)
    s = warm[-1]["stats"]
    assert equal and s["published"] == 6 and s["entries"] == 3, s
    assert s["ledger_peak"] <= s["cap_bytes"], s
    assert (s["held_peak"] <= s["cap_bytes"]) == (not mutant), s


def test_the_cumulative_counters_never_fall_across_reuse_off_and_on(model):
    """Evictions, refusals, invalidations and publications are cumulative since creation: turning reuse off and on
    (cdense_set_reuse replaces the store) keeps them; a request after it adds to them."""
    keys = ("published", "evicted", "refused", "invalidated", "restores", "reuse_miss", "ledger_peak", "held_peak")
    ops = [["call", "set_snapshot_cap_entries", [3]], *ladder(), ["call", "reuse_stats", []],
           ["call", "set_reuse", [0]], ["call", "reuse_stats", []], ["call", "set_reuse", [512]],
           ["call", "set_snapshot_cap_entries", [3]], ["call", "reuse_stats", []], gen(prompt(1100, 17))]
    out = serve(model, ops)
    seq = [r["value"] for r in out if isinstance(r.get("value"), dict)] + [out[-1]["stats"]]
    assert seq[0]["evicted"] > 0 and seq[0]["invalidated"] > 0 and seq[0]["published"] > 0, seq[0]
    for x, y in zip(seq, seq[1:], strict=False):
        assert all(y[k] >= x[k] for k in keys), (x, y)
    assert seq[-1]["published"] > seq[-2]["published"], seq


def test_a_cap_below_the_pinned_snapshots_is_refused_by_name(model):
    """Codex r3 #1: the pin holds the frozen prefix (a client's system prompt): a cap below its bytes is refused by
    name, the cap and the pin unchanged, and the ledger never passes the cap; a request after it restores the pin."""
    ops = [["call", "set_snapshot_cap_entries", [3]], ["call", "snapshot_pin", [600]], gen(A),
           ["call", "set_snapshot_cap", [0]], ["call", "reuse_stats", []], gen(A[:700] + fresh_rows(50, 41))]
    warm, _, equal = against_cold(model, ops)
    assert warm[3]["error"] and "pinned" in warm[3]["error"], warm[3]
    s = warm[4]["value"]
    assert s["cap_bytes"] == 3 * s["slot_bytes"] and s["ledger_bytes"] <= s["cap_bytes"], s
    assert equal and warm[5]["k"] == R and warm[5]["stats"]["ledger_peak"] <= warm[5]["stats"]["cap_bytes"], warm[5]


def test_a_failed_metadata_allocation_is_a_refused_snapshot_not_a_failed_request(model):
    """Codex r3 #2: CARTHAGE_TEST_FAULT=store_meta_bad_alloc makes every publication's metadata allocation throw
    std::bad_alloc: the request succeeds, equal to the cold engine, without its snapshots (counted as refused and in
    the store's alloc_failed); the next turn is a miss, equal to cold too."""
    ops = [gen(A), ["snaps"], gen(A + fresh_rows(40, 42))]
    warm, _, equal = against_cold(model, ops, "store_meta_bad_alloc")
    assert equal and warm[0]["error"] is None and warm[1]["snaps"] == [], warm[:2]
    assert warm[0]["stats"]["refused"] == 2 and warm[0]["stats"]["published"] == 0 and warm[2]["k"] == 0, warm[0]


def test_an_invalidation_with_no_spare_capacity_never_fails_the_request(model):
    """Codex r4 #3: CARTHAGE_TEST_FAULT=store_spare_growth_throws makes growing the spares throw std::bad_alloc. A
    request that invalidates both of A's entries (an unrelated prompt) still succeeds, equal to the cold engine, and
    the process lives on (no throw across the C ABI from a catch path); the next request too."""
    ops = [gen(A), gen(B), gen(A)]
    warm, _, equal = against_cold(model, ops, "store_spare_growth_throws")
    assert equal and all(r["error"] is None for r in warm), [r.get("error") for r in warm]


def test_a_prefill_that_publishes_nothing_takes_no_snapshot(model):
    """Codex r4 #2: cdense_prefill_logits (logprobs, not a request) at the cap: with the store full (two entries), a
    1,100-row prefill harvests no grid snapshot (capture off around it: nothing staged beyond the budget, counted in
    the stats as discarded), the ledger stays within the cap; the next request is a miss equal to the cold engine."""
    ops = [["call", "set_snapshot_cap_entries", [2]], gen(A), ["call", "prefill_logits", [B]],
           ["call", "reuse_stats", []], gen(A)]
    warm, _, equal = against_cold(model, ops)
    s = warm[3]["value"]
    assert warm[2]["error"] is None and s["discarded"] == 0, s
    assert s["ledger_bytes"] <= s["cap_bytes"] and s["held_peak"] <= s["cap_bytes"], s
    assert equal and warm[4]["k"] == 0, warm[4]


def test_an_allocation_failure_in_an_exported_call_returns_an_error(model):
    """Codex r5 #2: CARTHAGE_TEST_FAULT=capi_list_bad_alloc makes cdense_snapshot_list's allocation throw
    std::bad_alloc: the exported call returns -1 with the error text (no exception crosses the C ABI, the process lives
    on), and the engine keeps serving equal to the cold engine."""
    ops = [gen(A), ["snaps"], gen(A + fresh_rows(40, 51))]
    p = subprocess.run([sys.executable, str(CHILD), str(model), str(LONG),
                        json.dumps([["call", "set_reuse", [512]], *ops])], capture_output=True, text=True, timeout=600,
                       env=environment(CARTHAGE_TEST_FAULT="capi_list_bad_alloc"))
    assert p.returncode == 0, p.stderr[-1500:]
    out = json.loads(p.stdout.strip().splitlines()[-1])[1:]
    cold = serve(model, ops, False)
    assert out[1]["error"] and "bad_alloc" in out[1]["error"], out[1]
    assert same(out[2], cold[2]) and out[2]["k"] == 2 * R, out[2]


@pytest.mark.parametrize("api", ["stream", "stream_ex"])
def test_a_callback_that_throws_a_non_std_value_returns_an_error(model, api):
    """Codex r6 #1: CARTHAGE_TEST_FAULT=capi_cb_throw_int makes each stream throw an int right after its first
    callback (a callback that throws something that is not a std::exception): the exported call returns -1 with fixed
    error text, no exception crosses the C ABI, the process lives on; the store is emptied (a failed request) and the
    next request is a miss equal to the cold engine."""
    ops = [gen(A, 0), [api, A, 4, -1], ["snaps"], gen(A + fresh_rows(40, 61))]
    p = subprocess.run([sys.executable, str(CHILD), str(model), str(LONG),
                        json.dumps([["call", "set_reuse", [512]], *ops])], capture_output=True, text=True, timeout=600,
                       env=environment(CARTHAGE_TEST_FAULT="capi_cb_throw_int"))
    assert p.returncode == 0, p.stderr[-1500:]
    out = json.loads(p.stdout.strip().splitlines()[-1])[1:]
    cold = serve(model, ops, False)
    assert out[1]["error"] and "not a std::exception" in out[1]["error"], out[1]
    assert out[2]["snaps"] == [] and same(out[3], cold[3]) and out[3]["k"] == 0, out[2:]


def test_the_bytes_held_never_pass_the_cap_while_a_staged_snapshot_is_copied(model):
    """Codex r6 #2: the bytes the reuse path holds are sampled inside every store allocation, the moment a destination
    buffer and its staged source coexist. Under a cap of two entries a 1,100-row prompt's two cells need one more entry
    of copy headroom: refused, no snapshot, nothing held past the cap; under three they fit and the peak stays within."""
    for cap, published in ((2, 0), (3, 2)):
        out = serve(model, [["call", "set_snapshot_cap_entries", [cap]], gen(A), ["call", "reuse_stats", []]])
        s = out[2]["value"]
        assert s["held_peak"] <= s["cap_bytes"] == cap * s["slot_bytes"], (cap, s)
        assert s["published"] == published and s["ledger_peak"] <= s["cap_bytes"], (cap, s)


def test_a_failed_cap_change_keeps_the_previous_override(model):
    """Codex r6 #3: CARTHAGE_TEST_FAULT=capi_cap_bytes_throw makes cdense_set_snapshot_cap fail after it has taken the
    new value: it returns -1 and the previous override (none: the derived cap) stays, so a store made afterwards
    (reuse off and on) has the derived cap, not the failed one."""
    out = serve(model, [["call", "set_snapshot_cap", [100000]], ["call", "set_reuse", [0]], ["call", "set_reuse", [512]],
                        ["call", "reuse_stats", []]], CARTHAGE_TEST_FAULT="capi_cap_bytes_throw")
    s = out[3]["value"]
    assert out[0]["value"] == -1, out[0]
    assert s["cap_bytes"] == s["slot_bytes"] * (LONG // R + 1), s


def test_a_failed_request_leaves_no_harvested_snapshot_behind(model):
    """Codex r7 #1: CARTHAGE_TEST_FAULT=capi_skip_take_once leaves the first request's two harvested grid snapshots in
    the engine, and capi_cb_throw_int fails that request in its first callback. The failure drains them, so the next
    request (two cells under the minimum cap for them, three entries) holds within the cap, all live bytes counted."""
    ops = [["call", "set_snapshot_cap_entries", [3]], ["stream", A, 4, -1], gen(A), ["call", "reuse_stats", []]]
    out = serve(model, ops, CARTHAGE_TEST_FAULT="capi_skip_take_once,capi_cb_throw_int")
    s = out[3]["value"]
    assert out[1]["error"] and out[2]["error"] is None and s["published"] == 2, out[:3]
    assert s["held_peak"] <= s["cap_bytes"], s


def test_the_ledger_counts_every_live_byte_of_an_entry(model):
    """Codex r7 #2: under a cap of three entries (two cells + headroom) the bytes held, sampled at every allocation and
    counting the pinned states, the entries' ids and keys and the staged sources' states and ids, never pass the cap."""
    out = serve(model, [["call", "set_snapshot_cap_entries", [3]], gen(A), ["call", "reuse_stats", []]])
    s = out[2]["value"]
    assert s["published"] == 2 and s["held_peak"] <= s["cap_bytes"], s


def test_snapshot_list_is_one_session_against_a_concurrent_publication(model):
    """Codex r8: snapshot_list holds one session across its two native calls (count, then the list). A generation
    from another thread, started between them (A's first 600 rows + 50: it restores 512 and drops 1,024), waits for the
    list to finish instead of changing the store under it: the list is A's two entries, then the store holds one."""
    out = serve(model, [gen(A), ["race_snaps", A[:600] + fresh_rows(50, 71)]])
    r = out[1]
    assert r["error"] is None and [x[0] for x in r["snaps"]] == [R, 2 * R], r
    assert [x[0] for x in r["after"]] == [R], r
