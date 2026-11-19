"""N35 stage 6, package P2 (research/n5/plans/2026-11-18_kat_stage6_snapshots_reuse_cancel.md P2, D3, and its review
rounds 1 to 4): snapshots of the recurrent state at the grid positions a prefill crosses, taken inside a group of
batched pieces, on the tiny model of tests/q35_dn.py (DeltaNet, attention, DeltaNet) converted with a RoPE table long
enough for three pieces of R = 512 rows (the engine's max_rows, the C ABI's FRESH_CHUNK).

While a group runs, each piece that completes a whole grid cell [kR, (k + 1)R) of a slot whose rows below were all
written that way (the cold-prefill partition) has every DeltaNet layer's S and conv window copied to pinned host
staging right after its mixer on that layer, before the next piece's mixer there; an event recorded after the last
copy owns the staging buffer, and the host takes the bytes after the group's existing syncs. Each record keeps its
identity: position, slot generation, K / V epoch, the prefix-token hash, the token ids and the grid. Publication is
P3's; a failed or stopped call keeps none of its records. `build/carthage-native snapshots` (tests/test_q35_snapshots.py)
drives it: Q turns the snapshots on, A stops after n groups, P reports the records a call produced, X writes one.

  (a) a 3-piece group yields three snapshots, each equal byte for byte to the state block after a separate prefill
      of that many rows; mutant CARTHAGE_TEST_FAULT=snap_after_next (a piece's copy queued after the next piece's
      mixer).
  (b) [nsys] the group's launches and syncs are those of the same pass without snapshots, plus exactly 4 copies per
      snapshot (S and window of 2 DeltaNet layers; 60 on KAT [calc]), no wait taken by the host; mutant
      snap_extra_sync (a sync per snapshot). The copy durations give the time a snapshot adds.
  (c) no snapshot off the grid: not at a tail, not at a cut of a continuation, not with pieces smaller than R, not
      past rows decoded; mutant snap_off_grid (every piece end).
  (d) round 2 item 5, the transaction is the logical request: the same prompt in one call, in calls cut on the grid,
      and in groups of 1, 2 and 3 pieces yields the same snapshots, by positions and bytes; mutant snap_group_only
      (the last piece of a group not copied).
  (e) a failed pass (CARTHAGE_TEST_FAULT's hg1 site, in the row-class tail after the group) or a stopped one (between
      groups) leaves no snapshot of its call, and the next call is clean; mutant snap_keep (the records kept).
  Identity (round 1 item 1): the generation moves on a reset, the K / V epoch on a reset and on a rollback below the
  length; the hash and the ids are the prefix's. Staging (round 1 item 2, round 2): 2g whole cudaMallocHost buffers
  of one block each, stated in the load log, 0 device bytes.
  Codex review of P2: (f) item 1, a pass that throws between its first and its last DeltaNet snapshot layer returns
  with no copy outstanding (mutant snap_discard_event); (g) item 2, a copy no host sync has covered at the harvest
  adds no wait: the snapshot is taken later (mutant snap_block); item 3, a continuation cut off the grid yielding the
  unsplit prompt's snapshots, is P3's: it runs through the serving C ABI (stage 6 P3's reuse rule restores the last
  multiple of R and replays), test_a_continuation_cut_off_the_grid_yields_the_unsplit_snapshots. Rounds 2 to 4: (h) a
  take never waits; (i) the next prefill plans from free staging without waiting; (j) a request failing after its
  prefill publishes nothing; (k) a failed harvest keeps its snapshot pending and its block owned; (l) snapshots are
  refused on a model without MoE on every layer; (m) a load failing in the staging frees what it allocated.

Fails, not skips, without the native build or nsys. GPU: run under tools/measuring_lock.py run --."""
import importlib.util
import json
import shutil
import sqlite3
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pytest

import q35_dn
from test_native_q35_tiny import EXE, environment, moe_streams

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import convert_q35 as cq  # noqa: E402

R = 512  # the grid: the engine's max_rows_ (the snapshots driver builds its engine with 512)
LONG = 1664  # the RoPE table and max_len: three pieces of R, a tail and a few decoded rows
N = 3 * R + 37  # three batched pieces (one group of 3 at the default share) and a 37-row mid-class tail
V = q35_dn.TINY.vocab
T = q35_dn.TINY
S_BYTES = 4 * T.value_heads * T.key_dim * T.value_dim  # one DeltaNet layer's S, one slot, fp32 [calc]
W_BYTES = 4 * (2 * T.key_heads * T.key_dim + T.value_heads * T.value_dim) * (T.conv - 1)  # its conv window
BLOCK = 2 * (S_BYTES + W_BYTES)  # 2 DeltaNet layers: 74,752 B, Engine::state_bytes()
COPIES = 4  # per snapshot on the tiny model; KAT: 30 layers x 2 = 60 [calc]
Out = List[Dict[str, Any]]


@pytest.fixture(scope="module")
def model(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("q35grid")
    T.write_checkpoint(d / "ckpt")
    cq.convert(str(d / "ckpt"), str(d / "model.cbin"), max_len=LONG, threads=1)
    return d / "model.cbin"


def prompt(n: int = N, seed: int = 7) -> List[int]:
    return [(seed + 13 * i + (i * i) % 11) % V for i in range(n)]


def ids(cmd: str, rows: Sequence[int]) -> str:
    return f"{cmd} " + " ".join(map(str, rows))


def fnv64(b: bytes) -> str:
    h = 0xcbf29ce484222325
    for c in b:
        h = ((h ^ c) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def ids_hash(rows: Sequence[int]) -> str:
    return fnv64(struct.pack(f"<{len(rows)}i", *rows))


def snap(model: Path, lines: Sequence[str], chunk: int = R, err: Optional[List[str]] = None,
         env: Optional[Dict[str, str]] = None) -> Out:
    """One engine (tests/test_q35_snapshots.py's driver) over the lines: one JSON report per line."""
    assert EXE.is_file(), "native build missing (make native)"
    p = subprocess.run([str(EXE), "snapshots", str(model), str(LONG), str(chunk)], input="\n".join(lines) + "\n",
                       capture_output=True, text=True, timeout=300, env=environment(**(env or {})))
    assert p.returncode == 0, p.stdout[-1000:] + p.stderr[-2000:]
    if err is not None:
        err.append(p.stderr)
    out = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
    assert len(out) == len(lines), p.stdout[-1000:]
    return out


def positions(out: Out) -> List[List[int]]:
    """Per P line, the positions of the snapshots that call produced."""
    return [[s["pos"] for s in r["snaps"]] for r in out if r["cmd"] == "P"]


def written(model: Path, tmp: Path, lines: Sequence[str], chunk: int = R,
            env: Optional[Dict[str, str]] = None) -> Dict[int, bytes]:
    """The lines, then every record the run produced written out: {position: block bytes}."""
    out = snap(model, lines, chunk, env=env)
    recs = [s for r in out if r["cmd"] == "P" for s in r["snaps"]]
    assert len({s["pos"] for s in recs}) == len(recs), recs
    return snap_x(model, tmp, lines, recs, chunk, env) if recs else {}


def snap_x(model: Path, tmp: Path, lines: Sequence[str], recs: List[Dict[str, Any]], chunk: int = R,
           env: Optional[Dict[str, str]] = None) -> Dict[int, bytes]:
    tag = abs(hash(tuple(lines))) % 10 ** 9
    files = {s["pos"]: tmp / f"x{tag}_{s['i']}.bin" for s in recs}
    out = snap(model, [*lines, *(f"X {s['i']} {files[s['pos']]}" for s in recs)], chunk, env=env)
    for r in out[len(lines):]:
        assert r["msg"] == "ok", r
    return {p: f.read_bytes() for p, f in files.items()}


# --------------------------------------------------------------- staging: the load log and the byte count


def test_the_staging_is_2g_pinned_blocks_stated_at_load(model):
    """g = the pieces of a group (CARTHAGE_MOE_SHARE, 3 by default): 2g whole blocks of host staging (a group takes at
    most g; the blocks still owned when it is planned are at most the previous group's g, review item 2), no device
    byte, stated once in the load log; snapshots are off until Q 1."""
    for share, g in (("3", 3), ("1", 1)):
        err: List[str] = []
        out = snap(model, ["B", ids("P", prompt(R))], err=err, env={"CARTHAGE_MOE_SHARE": share})
        n = 2 * g
        assert out[0]["bytes"] == BLOCK == 74752 and out[0]["staging"] == n * BLOCK, out[0]
        assert (f"grid snapshots: {n} x {BLOCK} B = {n * BLOCK} B ({n * BLOCK / 2 ** 20:.1f} MiB) pinned host "
                "staging, 0 device bytes") in err[0], err[0][-2000:]
        assert out[1]["snaps"] == []


# --------------------------------------------------------------- (a) inside a group, equal to separate prefills


@pytest.mark.parametrize("mutant", ["", "snap_after_next"])
def test_a_three_piece_group_yields_the_states_of_separate_prefills(model, tmp_path, mutant):
    rows = prompt()
    env = {"CARTHAGE_TEST_FAULT": mutant} if mutant else {}
    err: List[str] = []
    out = snap(model, ["Q 1", ids("P", rows)], err=err, env=env)
    assert moe_streams(err[0]) == (3, 1), err[0][-500:]  # the three pieces ran as one group
    recs = out[1]["snaps"]
    assert [s["pos"] for s in recs] == [R, 2 * R, 3 * R], recs
    got = snap_x(model, tmp_path, ["Q 1", ids("P", rows)], recs, env=env)
    refs = {}
    for m in (1, 2, 3):
        f = tmp_path / f"ref{m}.bin"
        o = snap(model, [ids("P", rows[:m * R]), f"S 1 {f}"])
        assert o[1]["msg"] == "ok" and o[1]["len"] == m * R
        refs[m * R] = f.read_bytes()
    assert len(set(refs.values())) == 3 and all(len(b) == BLOCK for b in refs.values())
    same = {p: got[p] == refs[p] for p in refs}
    print("snapshot equals the separate prefill:", same)
    if mutant:  # the first two pieces' copies took the next piece's state; the group's last piece has no next
        assert not same[R] and not same[2 * R] and same[3 * R]
    else:
        assert all(same.values())


def test_a_record_carries_its_identity(model):
    """Round 1 item 1, round 2 item 8: position, the prefix's hash and ids (written by X), the grid, the slot's
    generation and K / V epoch: the generation moves on a reset; the epoch on a reset and on a rollback below the
    length (rows below the old length are rewritten after it)."""
    rows = prompt(3 * R)
    out = snap(model, ["Q 1", ids("P", rows[:2 * R]), "X 1 -", "S 1", ids("P", rows[2 * R:]), "X 2 -", "L 1",
                       ids("P", rows[2 * R:]), "X 3 -", "Z", ids("P", rows[:R]), "X 4 -", "X 0 -"])
    assert [r["msg"] for r in out] == ["ok"] * len(out), out
    x = {int(r["i"]): r for r in out if r["cmd"] == "X"}
    for i, pos in ((0, R), (1, 2 * R), (2, 3 * R), (3, 3 * R), (4, R)):
        assert x[i]["pos"] == pos and x[i]["grid"] == R and x[i]["slot"] == 0 and x[i]["n_ids"] == pos, x[i]
        assert x[i]["hash"] == x[i]["ids_fnv"] == ids_hash(rows[:pos]), x[i]
    assert x[0]["gen"] == x[1]["gen"] == x[2]["gen"] == x[3]["gen"] == x[4]["gen"] - 1
    assert x[0]["epoch"] == x[1]["epoch"] == x[2]["epoch"] == x[3]["epoch"] - 1 == x[4]["epoch"] - 2


# --------------------------------------------------------------- (b) launches, syncs and copies [nsys]


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


COUNTED = ("launches", "kernel_instances", "stream_syncs", "event_syncs", "memcpy_async")


def traced(model: Path, tmp: Path, name: str, lines: Sequence[str], **env: str) -> Dict[str, Any]:
    """research/n5/results/n35/p12/nsys_counts.py's commands on one snapshots run; with the D2H copies of a snapshot's
    sizes (S, window) from the trace's CUPTI rows: their count and summed duration (ns)."""
    assert shutil.which("nsys"), "nsys not found"  # fail, not skip
    nc = _load("p12_nsys_counts_s6p2", ROOT / "research/n5/results/n35/p12/nsys_counts.py")
    rep = str(tmp / name)
    cmd = [str(EXE), "snapshots", str(model), str(LONG), str(R)]
    p = subprocess.run(nc.profile_argv(rep, cmd), input="".join(ln + "\n" for ln in lines), capture_output=True,
                       text=True, env=environment(**env), timeout=600)
    assert p.returncode == 0 and '"msg": "ok"' in p.stdout, p.stdout[-1000:] + p.stderr[-2000:]
    assert nc.gemv_tune_calc(p.stderr)["timed_shapes"] == 0, "the GEMV cache was cold in a traced run (N5 G589)"
    c = nc.count_report(rep + ".nsys-rep")
    db = sqlite3.connect(rep + ".sqlite")  # nsys stats exported it
    n, ns = db.execute("SELECT count(*), coalesce(sum(end - start), 0) FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                       "WHERE copyKind = 2 AND bytes IN (?, ?)", (S_BYTES, W_BYTES)).fetchone()
    db.close()
    rep_out = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
    return {**c, "snap_copies": n, "snap_copy_ns": ns, "out": rep_out}


@pytest.fixture(scope="module")
def gemv_cache(model, tmp_path_factory) -> Dict[str, str]:
    """A GEMV choice cache of the module's own, warmed by one untraced load (N5 G589)."""
    env = {"XDG_CACHE_HOME": str(tmp_path_factory.mktemp("gemvcache"))}
    snap(model, ["B"], env=env)
    return env


@pytest.mark.parametrize("mutant", ["", "snap_extra_sync"])
def test_b_a_snapshot_adds_four_copies_and_nothing_else(model, tmp_path, gemv_cache, mutant):
    rows = prompt()
    env = {**gemv_cache, **({"CARTHAGE_TEST_FAULT": mutant} if mutant else {})}
    off = traced(model, tmp_path, "off", ["Q 0", ids("P", rows), "B"], **env)
    on = traced(model, tmp_path, "on", ["Q 1", ids("P", rows), "B"], **env)
    snaps = len(on["out"][1]["snaps"])
    assert snaps == 3 and off["out"][1]["snaps"] == [] and on["out"][2]["waits"] == 0, on["out"]
    diff = {k: on[k] - off[k] for k in COUNTED}
    per = on["snap_copy_ns"] - off["snap_copy_ns"]
    measured = {"per_snapshot": {k: diff[k] / snaps for k in COUNTED}, "copies_traced": on["snap_copies"],
                "copy_us_per_snapshot": per / snaps / 1e3, "bytes_per_snapshot": BLOCK,
                "gb_per_s": BLOCK * snaps / per if per > 0 else None}
    print("per snapshot [measured, nsys]:", json.dumps(measured))
    want = {"launches": 0, "kernel_instances": 0, "stream_syncs": 0, "event_syncs": 0, "memcpy_async": COPIES * snaps}
    assert on["snap_copies"] - off["snap_copies"] == COPIES * snaps
    assert (diff == want) == (not mutant), diff


# --------------------------------------------------------------- (c) nothing off the grid


OFF_GRID = {  # name: (chunk, lines after Q 1, the positions per P line)
    "tail": (R, [ids("P", prompt())], [[R, 2 * R, 3 * R]]),
    "cut_on_grid": (R, [ids("P", prompt()[:R]), ids("P", prompt()[R:])], [[R], [2 * R, 3 * R]]),
    "pieces_below_r": (256, [ids("P", prompt())], [[]]),
    "after_decode": (R, [ids("P", prompt()[:R]), "D 3", ids("P", prompt()[:2 * R])], [[R], []]),
}


@pytest.mark.parametrize("mutant", ["", "snap_off_grid"])
@pytest.mark.parametrize("case", OFF_GRID.values(), ids=OFF_GRID.keys())
def test_c_no_snapshot_off_the_grid(model, case, mutant):
    """A snapshot is taken only where a piece completes a whole cell of the grid on cold rows: not at the 37-row
    tail, not with 256-row pieces, not on rows past decoded ones. (A continuation cut off the grid is P3's, through
    the C ABI: test_a_continuation_cut_off_the_grid_yields_the_unsplit_snapshots.)"""
    chunk, lines, want = case
    env = {"CARTHAGE_TEST_FAULT": mutant} if mutant else {}
    out = snap(model, ["Q 1", *lines], chunk, env=env)
    assert [r["msg"] for r in out] == ["ok"] * len(out), out
    got = positions(out)
    assert (got == want) == (not mutant), got


# --------------------------------------------------------------- (d) the transaction is the logical request


SPLITS = {  # name: (extra environment, the calls' cuts)
    "one_call_share3": ({}, []),
    "one_call_share2": ({"CARTHAGE_MOE_SHARE": "2"}, []),
    "one_call_share1": ({"CARTHAGE_MOE_SHARE": "1"}, []),
    "calls_at_512_1024": ({}, [R, 2 * R]),
    "calls_at_1024": ({}, [2 * R]),
    "calls_at_1536": ({}, [3 * R]),
}


@pytest.mark.parametrize("mutant", ["", "snap_group_only"])
def test_d_the_same_snapshots_whatever_the_calls_and_groups(model, tmp_path, mutant):
    rows = prompt()
    got = {}
    for name, (env, cuts) in SPLITS.items():
        bounds = [0, *cuts, len(rows)]
        lines = ["Q 1", *(ids("P", rows[a:b]) for a, b in zip(bounds, bounds[1:], strict=False))]
        full = {**env, **({"CARTHAGE_TEST_FAULT": mutant} if mutant else {})}
        got[name] = written(model, tmp_path, lines, env=full)
    print("positions per split:", {k: sorted(v) for k, v in got.items()})
    first = got["one_call_share3"]
    same = all(v == first for v in got.values()) and sorted(first) == [R, 2 * R, 3 * R]
    assert same == (not mutant), {k: sorted(v) for k, v in got.items()}


# --------------------------------------------------------------- (e) a failed or stopped call keeps nothing


@pytest.mark.parametrize("mutant", ["", "snap_keep"])
@pytest.mark.parametrize("how", ["fault", "stop"])
def test_e_a_failed_or_stopped_call_leaves_no_snapshot(model, how, mutant):
    """1,540 rows: the group of three pieces (three snapshots taken and harvested), then a 4-row tail on the row path.
    fault: CARTHAGE_TEST_FAULT=hg1_before_wait:1 throws in the tail's first expert wait (the batched path has no fault
    site); stop: Engine::set_stop_after(1) stops before the tail's group. Either way the call keeps no record; after a
    reset the same rows give the three snapshots of a clean run."""
    rows = prompt(3 * R + 4)
    clean = snap(model, ["Q 1", ids("P", rows), "K"])
    fault = "hg1_before_wait:1" if how == "fault" else ""
    env = {"CARTHAGE_TEST_FAULT": ",".join(f for f in (fault, mutant) if f)} if fault or mutant else {}
    stop = ["A 1"] if how == "stop" else []
    out = snap(model, ["Q 1", *stop, ids("P", rows), "Z", "A off", ids("P", rows), "K"], env=env)
    p = out[1 + len(stop)]
    if how == "fault":
        assert "test fault: hg1_before_wait" in p["msg"], p
    else:
        assert p["msg"] == "ok" and p["stopped"] is True and p["len"] == 3 * R, p
    assert ([s["pos"] for s in p["snaps"]] == []) == (not mutant), p
    again = out[-2]
    assert again["msg"] == "ok" and [s["pos"] for s in again["snaps"]] == [R, 2 * R, 3 * R], again
    assert [s["fnv"] for s in again["snaps"]] == [s["fnv"] for s in clean[1]["snaps"]]
    assert again["tok"] == clean[1]["tok"] and out[-1]["kv"] == clean[2]["kv"]


def served(model: Path, ops: List[list]) -> Out:
    """The serving C ABI (tests/q35_serving_child.py) with reuse on, one engine over the operations."""
    child = ROOT / "tests/q35_serving_child.py"
    p = subprocess.run([sys.executable, str(child), str(model), str(LONG), json.dumps([["call", "set_reuse", [512]], *ops])],
                       capture_output=True, text=True, timeout=300, env=environment())
    assert p.returncode == 0, p.stdout[-1000:] + p.stderr[-2000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert all(r["error"] is None for r in out), out
    return out[1:]


def test_a_continuation_cut_off_the_grid_yields_the_unsplit_snapshots(model):
    """The prompt as one request, and as a request of its first 600 rows followed by the whole prompt (a
    continuation): the store holds the unsplit prompt's snapshots, by positions and bytes. The second request does not
    continue in place from 600 (its pieces would not be the cold partition, P2's engine took only 512 then): stage 6
    P3's rule restores the last multiple of R at or below the match, 512, and replays [512, 1573) in the cold cut."""
    rows = prompt()
    one = served(model, [["gen", rows, 0], ["snaps"]])
    cut = served(model, [["gen", rows[:600], 0], ["gen", rows, 0], ["snaps"]])
    assert [s[0] for s in one[1]["snaps"]] == [R, 2 * R, 3 * R]
    assert cut[1]["k"] == R and cut[1]["stats"]["last_rows"] == len(rows) - R, cut[1]
    assert cut[2]["snaps"] == one[1]["snaps"], (cut[2], one[1])
    assert cut[1]["digest"] == one[0]["digest"] and cut[1]["sha"] == one[0]["sha"]


# --------------------------------------------------------------- review items 1 and 2: failure cleanup, no wait


@pytest.mark.parametrize("mutant", ["", "snap_discard_event"])
def test_f_a_failure_between_snapshot_layers_leaves_no_copy_outstanding(model, mutant):
    """CARTHAGE_TEST_FAULT=snap_copy_throw:1: the first piece's copies on the first DeltaNet layer are queued behind a
    300 ms host sleep, then the pass throws, before the last DeltaNet layer records the staging's event. The call
    returns with the compute stream idle (cudaStreamQuery, P1's check), and after a reset the same rows give the
    clean snapshots. Mutant snap_discard_event: the cleanup waits on the (unrecorded) events only."""
    rows = prompt()
    clean = snap(model, ["Q 1", ids("P", rows), "K"])
    fault = ",".join(f for f in ("snap_copy_throw:1", mutant) if f)
    out = snap(model, ["Q 1", ids("P", rows), "Z", ids("P", rows), "K"], env={"CARTHAGE_TEST_FAULT": fault})
    assert "test fault: snap_copy_throw" in out[1]["msg"] and out[1]["snaps"] == [], out[1]
    assert out[1]["idle"] == (not mutant), out[1]
    again = out[3]
    assert again["msg"] == "ok" and [s["fnv"] for s in again["snaps"]] == [s["fnv"] for s in clean[1]["snaps"]]
    assert again["tok"] == clean[1]["tok"] and out[4]["kv"] == clean[2]["kv"]


@pytest.mark.parametrize("mutant", ["", "snap_block"])
def test_g_a_copy_unfinished_at_the_harvest_adds_no_wait(model, tmp_path, gemv_cache, mutant):
    """CARTHAGE_TEST_FAULT=snap_hold:200: the staging's events are recorded at the end of each group behind a 200 ms
    host sleep, so no host sync follows them before the next group (the case the group's routing syncs hide
    otherwise). The harvest never blocks: a snapshot is taken from staging once its event has completed, at the
    latest after the request's own end-of-prefill sync. Against the same prompt with snapshots off [nsys]: no added
    stream or event sync, no host wait, 4 copies per snapshot; the snapshots equal a run without the hold. Mutant
    snap_block: the harvest waits for an unfinished event (the first version)."""
    rows = prompt()
    clean = snap(model, ["Q 1", ids("P", rows)])
    env = {**gemv_cache, "CARTHAGE_TEST_FAULT": ",".join(f for f in ("snap_hold:200", mutant) if f)}
    off = traced(model, tmp_path, "hold_off", ["Q 0", ids("P", rows), "B"], **env)
    on = traced(model, tmp_path, "hold_on", ["Q 1", ids("P", rows), "B"], **env)
    snaps = on["out"][1]["snaps"]
    assert [s["fnv"] for s in snaps] == [s["fnv"] for s in clean[1]["snaps"]] and len(snaps) == 3, on["out"][1]
    diff = {k: on[k] - off[k] for k in COUNTED}
    print("hold, on - off [measured, nsys]:", json.dumps(diff), "waits:", on["out"][2]["waits"])
    want = {"launches": 0, "kernel_instances": 0, "stream_syncs": 0, "event_syncs": 0, "memcpy_async": COPIES * 3}
    assert (diff == want and on["out"][2]["waits"] == 0) == (not mutant), (diff, on["out"][2])


@pytest.mark.parametrize("mutant", ["", "snap_take_wait"])
def test_h_take_after_prefill_kv_does_not_wait(model, mutant):
    """Codex round 2 item 1: three snapshots whose events are recorded behind a 200 ms host sleep each (snap_hold),
    taken by a prefill_kv (F: no logits read-back, so no sync at the request's end). The take right after returns
    without waiting: no snapshot, 3 pending, still staged; after a stream sync (J) a plain take (E) returns all three,
    equal to a clean run; no wait is ever counted. Mutant snap_take_wait: take waits for them (the round 1 version)."""
    rows = prompt(3 * R)
    clean = snap(model, ["Q 1", ids("P", rows)])
    fault = ",".join(f for f in ("snap_hold:200", mutant) if f)
    out = snap(model, ["Q 1", ids("F", rows), "J", "E", "B"], env={"CARTHAGE_TEST_FAULT": fault})
    first, later, b = out[1], out[3], out[4]
    print("take after prefill_kv:", {"snaps": len(first["snaps"]), "pending": first["pending"]}, "waits:", b["waits"])
    ok = first["snaps"] == [] and first["pending"] == 3 and b["waits"] == 0
    assert ok == (not mutant), (first, b)
    got = first["snaps"] + later["snaps"]
    assert [s["fnv"] for s in got] == [s["fnv"] for s in clean[1]["snaps"]] and later["pending"] == 0


@pytest.mark.parametrize("mutant", ["", "snap_start_wait"])
def test_i_the_next_prefill_plans_from_free_staging_without_waiting(model, mutant):
    """Codex round 2 item 2: a prefill_kv leaves three snapshots staged behind delayed events; the next request (a
    reset, then 512 rows: one grid snapshot) keeps those blocks owned and plans from the free ones (6 blocks, 3
    owned): it proceeds with no wait, and every snapshot, the earlier request's three and its own, is delivered with
    its own ids and generation. Mutant snap_start_wait: the next prefill waits for the earlier events first."""
    rows = prompt(3 * R)
    fault = ",".join(f for f in ("snap_hold:200", mutant) if f)
    out = snap(model, ["Q 1", ids("F", rows), "Z", ids("P", rows[:R]), "J", "E", "B", "X 2 -", "X 3 -"],
               env={"CARTHAGE_TEST_FAULT": fault})
    assert [r["msg"] for r in out] == ["ok"] * len(out), out
    print("next prefill:", {"pending_before": out[1]["pending"], "waits": out[6]["waits"]})
    assert (out[1]["pending"] == 3 and out[6]["waits"] == 0) == (not mutant), (out[1], out[6])
    got = [s["pos"] for r in out if r["cmd"] in "PFE" for s in r["snaps"]]
    assert sorted(got) == [R, R, 2 * R, 3 * R], got
    x = {int(r["i"]): r for r in out if r["cmd"] == "X"}
    old = next(r for r in x.values() if r["pos"] == 3 * R)
    new = next(r for r in x.values() if r["gen"] != old["gen"])
    assert old["hash"] == ids_hash(rows[:3 * R]) and new["hash"] == ids_hash(rows[:R]) and new["gen"] == old["gen"] + 1


@pytest.mark.parametrize("mutant", ["", "snap_publish_failed"])
def test_j_a_request_that_fails_after_its_prefill_publishes_nothing(model, mutant):
    """Codex round 3 item 1: CARTHAGE_TEST_FAULT=prefill_readback_throw:1 throws in Engine::prefill's logits read-back,
    after prefill_rows has taken its three snapshots from staging. The request failed, so none is published and every
    staging block is free; after a reset the same rows give the clean snapshots. Mutant snap_publish_failed: the
    snapshots taken before the failure are kept (round 2)."""
    rows = prompt(3 * R)
    clean = snap(model, ["Q 1", ids("P", rows)])
    fault = ",".join(f for f in ("prefill_readback_throw:1", mutant) if f)
    out = snap(model, ["Q 1", ids("P", rows), "B", "Z", ids("P", rows)], env={"CARTHAGE_TEST_FAULT": fault})
    failed, b = out[1], out[2]
    assert "test fault: prefill_readback_throw" in failed["msg"], failed
    ok = failed["snaps"] == [] and failed["pending"] == 0 and b["free"] == 6
    assert ok == (not mutant), (failed, b)
    assert [s["fnv"] for s in out[4]["snaps"]] == [s["fnv"] for s in clean[1]["snaps"]]


@pytest.mark.parametrize("mutant", ["", "snap_harvest_eager"])
def test_k_a_failed_harvest_keeps_its_pending_snapshot_owned(model, mutant):
    """Codex round 3 item 2: two snapshots staged behind delayed events (snap_hold, prefill_kv), then
    CARTHAGE_TEST_FAULT=snap_assign_throw:2 fails the second one's copy out of staging. The harvest is transactional
    per snapshot: the first is taken and its block freed together with its pending record; the second stays pending,
    its block owned. A retried take returns it once, with its identity, and a later request's snapshot neither reuses
    an owned block nor takes an earlier identity. Mutant snap_harvest_eager: the round 2 order (a block freed before
    its copy, the pending records erased only at the end)."""
    rows = prompt(2 * R)
    clean = snap(model, ["Q 1", ids("P", rows)])
    fault = ",".join(f for f in ("snap_hold:200", "snap_assign_throw:2", mutant) if f)
    out = snap(model, ["Q 1", ids("F", rows), "J", "E", "B", "E", "B", "Z", ids("P", rows[:R]), "J", "E", "B",
                       "X 0 -", "X 1 -", "X 2 -"], env={"CARTHAGE_TEST_FAULT": fault})
    failed, b1, retry, b2, x = out[3], out[4], out[5], out[6], [r for r in out if r["cmd"] == "X"]
    assert "bad_alloc" in failed["msg"], failed
    taken = [s["pos"] for r in out if r["cmd"] in ("P", "F", "E") for s in r["snaps"]]
    print("failed harvest:", {"pending": failed["pending"], "free": b1["free"], "retry": retry["snaps"],
                              "taken": taken})
    ok = (failed["pending"] == 1 and b1["free"] == 5 and [s["pos"] for s in retry["snaps"]] == [R, 2 * R]
          and b2["free"] == 6 and sorted(taken) == [R, R, 2 * R] and out[11]["free"] == 6)
    assert ok == (not mutant), (failed, b1, retry, b2, taken)
    if not mutant:
        assert [s["fnv"] for s in retry["snaps"]] == [s["fnv"] for s in clean[1]["snaps"]]
        assert [r["pos"] for r in x] == [R, 2 * R, R] and x[2]["gen"] == x[0]["gen"] + 1
        assert x[0]["hash"] == ids_hash(rows[:R]) == x[2]["hash"] and x[1]["hash"] == ids_hash(rows)


@pytest.mark.parametrize("mutant", ["", "snap_no_moe_check"])
def test_l_snapshots_are_refused_on_a_model_without_moe_layers(model, mutant):
    """Codex round 4 item 1: the 2g staging bound relies on each MoE layer's routing sync, so set_grid_snapshots(true)
    refuses by name on a model with a layer without MoE. tests/q35_dn.py cannot build one (the converter fails on zero
    experts), so CARTHAGE_TEST_FAULT=snap_no_moe makes the check see none; Q 0 stays accepted and the prefill runs.
    Mutant snap_no_moe_check: the check skipped (round 3)."""
    fault = ",".join(f for f in ("snap_no_moe", mutant) if f)
    out = snap(model, ["Q 1", ids("P", prompt(R)), "Q 0"], env={"CARTHAGE_TEST_FAULT": fault})
    refused = "every layer has MoE" in out[0]["msg"]
    assert refused == (not mutant), out[0]
    assert out[1]["msg"] == "ok" and (out[1]["snaps"] == []) == (not mutant) and out[2]["msg"] == "ok"


@pytest.mark.parametrize("mutant", ["", "snap_alloc_leak"])
def test_m_a_load_that_fails_in_the_staging_frees_what_it_allocated(model, mutant):
    """Codex round 4 item 3: CARTHAGE_TEST_FAULT=snap_alloc_throw:3 throws in place of the third staging block's
    cudaMallocHost. The constructor's cleanup (release) frees the two blocks and events already made: no staging block
    is live after the failed load (Engine::live_snapshot_blocks, the driver's load_error line). Mutant snap_alloc_leak:
    release leaves the staging."""
    fault = ",".join(f for f in ("snap_alloc_throw:3", mutant) if f)
    p = subprocess.run([str(EXE), "snapshots", str(model), str(LONG), str(R)], input="B\n", capture_output=True,
                       text=True, timeout=120, env=environment(CARTHAGE_TEST_FAULT=fault))
    lines = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
    assert p.returncode != 0 and len(lines) == 1 and "test fault: snap_alloc_throw" in lines[0]["load_error"], p.stdout
    assert (lines[0]["live_staging"] == 0) == (not mutant), lines[0]


def test_snapshots_off_change_nothing(model):
    """Q 0 (the default) and Q 1 give the same tokens and state digest: a snapshot is a copy (byte_identical)."""
    rows = prompt()
    a = snap(model, [ids("P", rows), "D 9", "K"])
    b = snap(model, ["Q 1", ids("P", rows), "D 9", "K"])
    assert a[0]["tok"] == b[1]["tok"] and a[1]["tok"] == b[2]["tok"] and a[2]["kv"] == b[3]["kv"]
    assert len(b[1]["snaps"]) == 3 and len(set(a[1]["tok"])) > 1
