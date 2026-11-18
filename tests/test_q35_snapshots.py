"""N35 stage 6, package P1 (research/n5/plans/2026-11-18_kat_stage6_snapshots_reuse_cancel.md, with its review
rounds 1 and 2): the recurrent state block of a qwen3_5_moe slot, saved and restored whole, on the tiny model of
tests/q35_dn.py (DeltaNet, attention, DeltaNet).

`build/carthage-native snapshots` drives slot 0 one command a line and reports every command, refusals included, as
one JSON line. Engine::state_save / state_load copy every DeltaNet layer's S and conv window on the compute stream
with one sync (G580); dn_get / dn_set go through the same copy; Engine::rollback(slot, n, src) restores a state
taken at length n <= the slot's length, the K / V rows below n being untouched by anything written above it.

  (a) save, 40 more rows, restore, decode: tokens and the state digest equal a run that never went further;
      mutant CARTHAGE_TEST_FAULT=state_skip_window (the windows not restored) differs.
  (b) the saved block after n rows equals the dn_get buffers byte for byte, in state order; mutant state_skip_layer
      (one layer not saved) differs.
  (c) rollback(slot, n) without a state still throws for 0 < n < length, and a restore above the length is refused.
  (d) a restore into a slot a failed pass tore clears the mark (after its final sync) and the next pass runs, equal
      to a run that never failed; mutant state_keep_torn (the mark left set) is refused.
  (e) round 2 item 4: state_load_throw:K fails the restore at its Kth step (every copy, then the sync): the slot is
      refused by name with its length unchanged, and a reset recovers.
  Round 2 item 5: the saved block depends on the rows, not on how the calls split them (on the canonical grid).
Review round (Codex on the staged diff): the block's host memory must be page-locked (a pageable buffer is refused by
name: a copy to pageable memory is synchronous to the host); two slots, a restore of slot 1 leaving slot 0's bytes
(mutant state_slot0: every whole copy on slot 0); a load that throws returns with the compute stream idle, a sleeping
host function queued ahead of it (mutant state_no_cleanup); the copies, syncs, launches and bytes of a save and a load
asserted from an nsys trace against the calc (mutant state_extra_sync: a sync per buffer).

Fails, not skips, without the native build. GPU: run under tools/measuring_lock.py run --."""
import importlib.util
import json
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pytest

import q35_dn
from q35_tiny import Cbin
from test_native_q35_tiny import EXE, MAX_LEN, PROMPTS, environment

V = q35_dn.TINY.vocab
PROMPT = PROMPTS[1]  # 20 rows: the mixers' linears on the GEMM
MORE = [(5 + 11 * i) % V for i in range(40)]  # the 40 rows a restore undoes
NEXT = [(2 + 7 * i) % V for i in range(4)]
TOKENS = 33
REFUSED = "a pass failed midway"  # stage_rows' refusal of a torn slot
Out = List[Dict[str, Any]]


def snap(model: Path, lines: Sequence[str], chunk: int = 512, slots: int = 1, **env: str) -> Out:
    """One engine over the lines (slot 0 until a T line selects another): one report per line, in order."""
    assert EXE.is_file(), "native build missing (make native)"
    p = subprocess.run([str(EXE), "snapshots", str(model), str(MAX_LEN), str(chunk), str(slots)],
                       input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=120,
                       env=environment(**env))
    assert p.returncode == 0, p.stdout[-1000:] + p.stderr[-2000:]
    out = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
    assert len(out) == len(lines), p.stdout[-1000:]
    return out


def ids(cmd: str, rows: Sequence[int]) -> str:
    return f"{cmd} " + " ".join(map(str, rows))


@pytest.fixture(scope="module")
def model(tmp_path_factory) -> Path:
    return q35_dn.build(tmp_path_factory.mktemp("q35snap"))


def block_bytes(model: Path) -> int:
    """Every DeltaNet layer's S [value heads, key dim, value dim] and window [qkv, conv - 1], fp32, one slot [calc]."""
    c = Cbin(model).config
    t = q35_dn.TINY
    qkv = 2 * t.key_heads * t.key_dim + t.value_heads * t.value_dim
    per = t.value_heads * t.key_dim * t.value_dim + qkv * (t.conv - 1)
    return 4 * per * c["layer_types"].count("deltanet")


def test_the_block_is_every_deltanet_layers_state_and_window(model):
    out = snap(model, ["B"])
    assert out[0]["msg"] == "ok" and out[0]["bytes"] == block_bytes(model) == 74752


@pytest.mark.parametrize("mutant", ["", "state_skip_window"])
def test_a_restore_equals_a_run_that_never_went_further(model, mutant):
    """(a) The prompt, then 33 tokens; against the prompt, a save, 40 more rows, the restore, then 33 tokens."""
    never = snap(model, [ids("P", PROMPT), f"D {TOKENS}", "K"])
    env = {"CARTHAGE_TEST_FAULT": mutant} if mutant else {}
    back = snap(model, [ids("P", PROMPT), "S 1", ids("P", MORE), "L 1", f"D {TOKENS}", "K"], **env)
    assert [r["msg"] for r in back] == ["ok"] * 6
    assert back[2]["len"] == len(PROMPT) + len(MORE) and back[3]["len"] == len(PROMPT)
    assert len(set(never[1]["tok"])) > 1
    same = back[4]["tok"] == never[1]["tok"] and back[5]["kv"] == never[2]["kv"]
    assert same == (not mutant), (mutant, back[4]["tok"], never[1]["tok"])
    if mutant:
        assert back[5]["kv"] != never[2]["kv"]


@pytest.mark.parametrize("mutant", ["", "state_skip_layer"])
def test_the_saved_block_equals_the_dn_get_buffers(model, tmp_path, mutant):
    """(b) After 20 rows: the block state_save writes equals the dn_get buffers (layer by layer, S then window)."""
    env = {"CARTHAGE_TEST_FAULT": mutant} if mutant else {}
    out = snap(model, [ids("P", PROMPT), f"S 1 {tmp_path / 'save.bin'}", f"W {tmp_path / 'get.bin'}"], **env)
    assert [r["msg"] for r in out] == ["ok"] * 3
    save, get = (tmp_path / "save.bin").read_bytes(), (tmp_path / "get.bin").read_bytes()
    assert len(save) == len(get) == block_bytes(model) and any(get)
    assert (save == get) == (not mutant)


def test_rollback_without_a_state_still_refuses_a_partial_length(model):
    """(c) 0 < n < length without a state: refused by name, length unchanged; a restore above the length (its K / V
    rows not written) is refused; rollback to the length and to 0 stay accepted."""
    out = snap(model, [ids("P", PROMPT), "S 1", "R 7", "R 20", "R 0", "L 1"])
    assert "goes back to 0 only" in out[2]["msg"] and out[2]["len"] == 20
    assert out[3]["msg"] == "ok" and out[3]["len"] == 20
    assert out[4]["msg"] == "ok" and out[4]["len"] == 0
    assert "bad rollback" in out[5]["msg"] and out[5]["len"] == 0


def torn_run(model: Path, fault: str = "hg1_before_wait:5") -> Out:
    """3 rows, a save, 4 rows that a pass fault (hg1_before_wait:5: layer 1's expert block of the second pass) stops
    midway, the next rows, the restore, the next rows again, the digest."""
    return snap(model, [ids("P", PROMPTS[2][:3]), "S 1", ids("P", MORE[:4]), ids("P", NEXT), "L 1", ids("P", NEXT),
                        "K"], CARTHAGE_TEST_FAULT=fault)


@pytest.mark.parametrize("mutant", ["", "state_keep_torn"])
def test_a_restore_into_a_torn_slot_clears_the_mark_and_the_next_pass_runs(model, mutant):
    """(d) The restore is the recovery a reset is: the pass after it runs, equal to one that never failed."""
    clean = snap(model, [ids("P", PROMPTS[2][:3]), ids("P", NEXT), "K"])
    out = torn_run(model, fault="hg1_before_wait:5" + ("," + mutant if mutant else ""))
    assert "test fault: hg1_before_wait" in out[2]["msg"], out[2]
    assert REFUSED in out[3]["msg"] and out[4]["msg"] == "ok" and out[4]["len"] == 3
    if mutant:
        assert REFUSED in out[5]["msg"], out[5]
    else:
        assert out[5]["msg"] == "ok" and out[5]["tok"] == clean[1]["tok"] and out[6]["kv"] == clean[2]["kv"]


STEPS = 2 * 2 + 1  # a restore's steps on the tiny model: S and window of 2 DeltaNet layers, then the sync


@pytest.mark.parametrize("step", range(1, STEPS + 1))
def test_a_failed_restore_leaves_a_refused_slot_and_a_reset_recovers(model, step):
    """(e) The fault at every copy and at the sync: the slot is marked before the first copy and cleared only after
    the sync, so each leaves the slot refused by name, its length the one before the restore; a reset and the same
    rows give the clean bytes."""
    clean = snap(model, [ids("P", PROMPTS[2][:3]), ids("P", NEXT), "K"])
    out = snap(model, [ids("P", PROMPTS[2][:3]), "S 1", ids("P", MORE[:4]), "L 1", ids("P", NEXT), "Z",
                       ids("P", PROMPTS[2][:3]), ids("P", NEXT), "K"], CARTHAGE_TEST_FAULT=f"state_load_throw:{step}")
    assert "test fault: state_load_throw" in out[3]["msg"] and out[3]["len"] == 7, out[3]
    assert REFUSED in out[4]["msg"] and out[4]["len"] == 7
    assert [r["msg"] for r in out[5:]] == ["ok"] * 4
    assert out[7]["tok"] == clean[1]["tok"] and out[8]["kv"] == clean[2]["kv"]


def test_a_fault_past_the_last_step_restores(model):
    """The fault's count is exact: one step more than a restore has never fires within it."""
    out = snap(model, [ids("P", PROMPTS[2][:3]), "S 1", ids("P", MORE[:4]), "L 1", ids("P", NEXT)],
               CARTHAGE_TEST_FAULT=f"state_load_throw:{STEPS + 1}")
    assert [r["msg"] for r in out] == ["ok"] * 5 and out[3]["len"] == 3


def test_the_block_depends_on_the_rows_not_on_the_calls(model, tmp_path):
    """Round 2 item 5: 40 rows in one call or in two at the grid (chunk 20, pieces of 20 on the GEMM): the same
    block and the same state digest."""
    rows = PROMPT + MORE[:20]
    one = snap(model, [ids("P", rows), f"S 1 {tmp_path / 'one.bin'}", "K"], chunk=20)
    two = snap(model, [ids("P", rows[:20]), ids("P", rows[20:]), f"S 1 {tmp_path / 'two.bin'}", "K"], chunk=20)
    assert one[0]["tok"] == two[1]["tok"] and one[-1]["kv"] == two[-1]["kv"]
    assert (tmp_path / "one.bin").read_bytes() == (tmp_path / "two.bin").read_bytes()


def test_a_pageable_buffer_is_refused_by_name(model):
    """The one-sync contract holds only for page-locked memory: state_save / state_load refuse pageable bytes."""
    out = snap(model, [ids("P", PROMPT), "N save", "N load", "K"])
    for r in out[1:3]:
        assert "not page-locked" in r["msg"], r
    assert out[2]["len"] == len(PROMPT) and out[3]["msg"] == "ok"


@pytest.mark.parametrize("mutant", ["", "state_slot0"])
def test_a_restore_of_one_slot_leaves_the_other(model, tmp_path, mutant):
    """Two slots with different states: slot 1 saved, slot 0 saved after more rows; slot 1 runs on, then is restored
    from its own snapshot: slot 1 equals that snapshot and slot 0 is byte for byte as before."""
    f = {k: tmp_path / f"{k}.bin" for k in ("one", "zero", "zero_after", "one_after")}
    env = {"CARTHAGE_TEST_FAULT": mutant} if mutant else {}
    out = snap(model, ["T 0", ids("P", PROMPTS[2]), "T 1", ids("P", PROMPT), f"S 1 {f['one']}", "T 0", ids("P", NEXT),
                       f"S 2 {f['zero']}", "T 1", ids("P", MORE[:8]), "L 1", "T 0", f"S 3 {f['zero_after']}", "T 1",
                       f"S 4 {f['one_after']}"], slots=2, **env)
    assert [r["msg"] for r in out] == ["ok"] * len(out)
    assert out[10]["len"] == len(PROMPT)
    b = {k: v.read_bytes() for k, v in f.items()}
    ok = b["one"] != b["zero"] and b["zero_after"] == b["zero"] and b["one_after"] == b["one"]
    assert ok == (not mutant)


@pytest.mark.parametrize("mutant", ["", ",state_no_cleanup"])
@pytest.mark.parametrize("step", [1, STEPS])
def test_a_failed_load_returns_with_no_copy_outstanding(model, mutant, step):
    """A host function sleeping 300 ms is queued on the compute stream ahead of the restore, so its copies are still
    queued when the fault throws: the load waits for them before it returns (cudaStreamQuery right after the catch)."""
    out = snap(model, [ids("P", PROMPTS[2][:3]), "S 1", ids("P", MORE[:4]), "H 300", "L 1"],
               CARTHAGE_TEST_FAULT=f"state_load_throw:{step}{mutant}")
    assert "test fault: state_load_throw" in out[4]["msg"], out[4]
    assert out[4]["idle"] == (not mutant)


def test_a_restore_returns_with_its_copies_done(model):
    out = snap(model, [ids("P", PROMPTS[2][:3]), "S 1", ids("P", MORE[:4]), "H 300", "L 1"])
    assert out[4]["msg"] == "ok" and out[4]["idle"] is True


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


COUNTED = ("launches", "memcpy_async", "stream_syncs", "event_syncs")
CALC = {"launches": 0, "memcpy_async": 4, "stream_syncs": 1, "event_syncs": 0, "bytes": 74752}  # tiny, per call [calc]


def traced_block(model: Path, out: Path, **env: str) -> Dict[str, Any]:
    """[measured, nsys] per save and per load on the tiny model: (10 saves - none) / 10 and (10 loads - none - one
    save) / 10, with research/n5/results/n35/p12/nsys_counts.py; bytes from the trace's CUPTI memcpy rows. One
    untraced load first warms the GEMV autotune cache (each traced run must then find every shape cached)."""
    nc = _load("p12_nsys_counts", EXE.parents[1] / "research/n5/results/n35/p12/nsys_counts.py")
    cmd = [str(EXE), "snapshots", str(model), str(MAX_LEN)]
    full = environment(**env)
    warm = subprocess.run(cmd, input="B\n", capture_output=True, text=True, env=full, timeout=120)
    assert warm.returncode == 0, warm.stderr[-2000:]
    runs = {"base": [ids("P", PROMPT)], "save10": [ids("P", PROMPT)] + ["S 1"] * 10,
            "load10": [ids("P", PROMPT), "S 1"] + ["L 1"] * 10}
    got: Dict[str, Dict[str, Any]] = {}
    for name, lines in runs.items():
        rep = str(out / name)
        p = subprocess.run(nc.profile_argv(rep, cmd), input="".join(ln + "\n" for ln in lines), capture_output=True,
                           text=True, env=full, timeout=300)
        assert p.returncode == 0 and '"msg": "ok"' in p.stdout, p.stdout[-1000:] + p.stderr[-2000:]
        assert nc.gemv_tune_calc(p.stderr)["timed_shapes"] == 0, "the GEMV cache was cold in a traced run"
        c = nc.count_report(rep + ".nsys-rep")
        db = sqlite3.connect(rep + ".sqlite")  # nsys stats exported it
        c["bytes"] = dict(db.execute("SELECT copyKind, sum(bytes) FROM CUPTI_ACTIVITY_KIND_MEMCPY GROUP BY copyKind"))
        db.close()
        got[name] = c
    base, s10, l10 = got["base"], got["save10"], got["load10"]
    save = {k: (s10[k] - base[k]) / 10 for k in COUNTED}
    load = {k: (l10[k] - base[k] - save[k]) / 10 for k in COUNTED}
    save["bytes"] = (s10["bytes"].get(2, 0) - base["bytes"].get(2, 0)) / 10  # copyKind 2: device to host
    load["bytes"] = (l10["bytes"].get(1, 0) - base["bytes"].get(1, 0)) / 10  # 1: host to device
    return {"per_save": save, "per_load": load, "calc_tiny": CALC, "runs": got}


@pytest.mark.parametrize("mutant", ["", "state_extra_sync"])
def test_a_save_and_a_load_issue_what_the_calc_counts(model, tmp_path, mutant):
    """P1's prediction on the tiny model: per save and per load 4 copies (S and window of 2 DeltaNet layers), 1 stream
    sync, no launch, no event wait, 74,752 B; KAT's 30 layers make it 60 copies, 1 sync, 65,863,680 B [calc]."""
    env = {"CARTHAGE_TEST_FAULT": mutant} if mutant else {}
    m = traced_block(model, tmp_path, **env)
    print("per call [measured]:", json.dumps({k: m[k] for k in ("per_save", "per_load")}))
    for k in ("per_save", "per_load"):
        assert (m[k] == CALC) == (not mutant), (k, m[k])


def test_a_save_of_a_torn_slot_is_refused_and_a_reset_recovers(model):
    """Codex round 2: a failed pass left the state ahead of the length; a save would publish that mixed state (and a
    load of it would clear the mark): refused by name. After a reset the slot saves and runs as one never torn."""
    clean = snap(model, [ids("P", PROMPTS[2][:3]), ids("P", NEXT), "K"])
    out = snap(model, [ids("P", PROMPTS[2][:3]), ids("P", MORE[:4]), "S 1", "Z", ids("P", PROMPTS[2][:3]), "S 2",
                       ids("P", NEXT), "K"], CARTHAGE_TEST_FAULT="hg1_before_wait:5")
    assert "test fault: hg1_before_wait" in out[1]["msg"], out[1]
    assert "torn" in out[2]["msg"] and "state_save" in out[2]["msg"], out[2]
    assert [r["msg"] for r in out[3:]] == ["ok"] * 5
    assert out[6]["tok"] == clean[1]["tok"] and out[7]["kv"] == clean[2]["kv"]


def test_a_block_pinned_on_its_first_page_only_is_refused(model):
    """Codex round 2: cudaHostRegister on the block's first page only passes a first-byte check and would fail
    mid-copy with the slot already marked; the last byte is checked too, before the mark: refused, slot usable."""
    clean = snap(model, [ids("P", PROMPTS[2][:3]), ids("P", NEXT), "K"])
    out = snap(model, [ids("P", PROMPTS[2][:3]), "U save", "U load", ids("P", NEXT), "K"])
    for r in out[1:3]:
        assert "not page-locked" in r["msg"], r
    assert out[3]["msg"] == "ok" and out[3]["tok"] == clean[1]["tok"] and out[4]["kv"] == clean[2]["kv"]


def test_queued_holds_keep_their_own_durations(model):
    """Codex round 2: each H callback owns its duration. 300, 400 and 100 ms queued back to back: the sync after
    them waits about 800 ms (a shared duration would make the last two read 100: about 500)."""
    out = snap(model, ["H 300", "H 400", "H 100", "J"])
    assert [r["msg"] for r in out] == ["ok"] * 4
    assert 720 <= out[3]["waited_ms"] < 2000, out[3]
