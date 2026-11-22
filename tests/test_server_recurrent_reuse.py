"""N5 G585, N35 stage 6 P3: carthage-server's reuse follows the model. A family with recurrent state (the tiny
qwen3_5_moe model, tests/q35_dn.py: Gated DeltaNet, attention, Gated DeltaNet) reuses its prefix on the snapshot grid
(native/capi_dense.cpp prepare_recurrent, R = 512): with no flag, the default --reuse 64, and an explicit --reuse 64 or
512 all serve with reuse "snapshot512", asked before the 64-row validation (G602: an unvalidated 64 is not rewritten or
named as 512); the idle warm is off by default with one stderr line, and an explicit --warm is refused by name. An
attention-only model of the same family keeps align64 and the warm. Loopback only, a throwaway port.

N35 stage 6 P5: on a recurrent family the reuse line also states the grid R, the snapshot store's capacity in bytes
and the disk prefix (off: P6), and /metrics reports the store's counters (cdense_reuse_stats, read after each request):
snapshots taken (published), restores, reuse_miss, the store's bytes (the byte ledger), refused and evicted.

GPU: run under tools/measuring_lock.py run --."""
import dataclasses
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

import q35_dn
from test_native_q35_tiny import environment
from test_server_native import BIN, MODEL, PDEATH, free_port

httpx = pytest.importorskip("httpx")

DEFAULT_LINE = "carthage-server: --warm defaults to off for this model"
NAME = "recurrent state (Gated DeltaNet)"
pytestmark = pytest.mark.skipif(not BIN.exists() or not (MODEL / "tokenizer.json").exists(),
                                reason="needs build/carthage-server and the Qwen3-0.6B tokenizer")


def start(cbin: Path, *args: str, **env: str) -> Tuple[Dict, List[str], int]:
    """The server on the tiny model up to its startup line: (that line's json, the stderr lines before it, the exit
    code if it exited, else 0 after a terminate)."""
    p = subprocess.Popen([*PDEATH, str(BIN), "--model-dir", str(MODEL), "--cbin", str(cbin), "--max-len",
                          str(q35_dn.MAX_LEN), "--vram-cap-mib", "0", "--insecure-local", "--host", "127.0.0.1", "--port",
                          str(free_port()), *args], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                         env=environment(**env))
    timer = threading.Timer(120, p.terminate)  # a server that never prints the line ends the read
    timer.start()
    lines: List[str] = []
    try:
        assert p.stderr is not None
        for line in p.stderr:
            if line.startswith("carthage-server: startup {"):
                break
            lines.append(line)
        else:
            raise AssertionError("no startup line: " + "".join(lines)[-2000:])
        su = json.loads(line.split(" ", 2)[2])
        if su["decision"] == "refused":
            return su, lines, p.wait(30)
        return su, lines, 0
    finally:
        timer.cancel()
        if p.poll() is None:
            p.terminate()
        p.wait(30)


@pytest.fixture(scope="module")
def recurrent(tmp_path_factory) -> Path:
    return q35_dn.build(tmp_path_factory.mktemp("q35reuse"))


def reuse_line(lines: List[str]) -> Dict:
    said = [x for x in lines if x.startswith("carthage-server: reuse {")]
    assert len(said) == 1, lines
    return json.loads(said[0].split(" ", 2)[2])


def test_a_recurrent_family_defaults_to_snapshot_reuse(recurrent):
    su, lines, _ = start(recurrent)
    assert su["decision"] == "serving", su
    assert (su["reuse"], su["warm"]) == ("snapshot512", False), su
    line = reuse_line(lines)
    cap = line.pop("store_cap_bytes")
    assert line == {"reuse": "snapshot512", "warm": False, "warm_delay_ms": None, "grid": 512,
                    "disk_prefix": False}, lines
    assert isinstance(cap, int) and cap >= BLOCK, lines  # derived from the host's memory (D2): at least one entry
    said = [x for x in lines if x.startswith(DEFAULT_LINE)]
    assert len(said) == 1 and NAME in said[0] and "grid snapshots" in said[0], lines
    assert not any("UNVALIDATED" in x or "--reuse 64" in x for x in lines), lines  # no 64 was tried and validated


@pytest.mark.parametrize("args", [("--reuse", "64"), ("--reuse", "512"), ("--reuse", "64", "--no-warm")])
def test_an_explicit_reuse_on_a_recurrent_family_serves_on_the_snapshot_grid(recurrent, args):
    """G602: --reuse 64 is not validated, rewritten or named as 512 on this family: the grid is R whatever the value."""
    su, lines, rc = start(recurrent, *args)
    assert su["decision"] == "serving" and rc == 0, (args, su)
    assert (su["reuse"], su["warm"]) == ("snapshot512", False), (args, su)
    assert not any("--reuse 64:" in x or "UNVALIDATED" in x for x in lines), (args, lines)
    assert sum(x.startswith(DEFAULT_LINE) for x in lines) == (0 if "--no-warm" in args else 1), (args, lines)


def test_an_explicit_warm_on_a_recurrent_family_is_refused_by_name(recurrent):
    for args in (("--warm",), ("--reuse", "512", "--warm")):
        su, lines, rc = start(recurrent, *args)
        assert su["decision"] == "refused" and rc == 2, (args, su)
        assert NAME in su["reason"] and "--warm" in su["reason"] and "drop --warm" in su["reason"], (args, su)
        assert not any(x.startswith(DEFAULT_LINE) for x in lines), (args, lines)


def test_reuse_0_on_a_recurrent_family_serves_without_reuse(recurrent):
    su, lines, rc = start(recurrent, "--reuse", "0")
    assert su["decision"] == "serving" and (su["reuse"], su["warm"]) == ("off", False), su
    assert reuse_line(lines) == {"reuse": "off", "warm": False, "warm_delay_ms": None}, lines
    assert not any(x.startswith(DEFAULT_LINE) for x in lines), lines


def test_a_model_without_recurrent_state_keeps_the_default(tmp_path):
    flat = q35_dn.build(tmp_path, dataclasses.replace(q35_dn.TINY, types=("full_attention",) * 3))
    su, lines, _ = start(flat, CARTHAGE_TEST_REUSE64_UNVALIDATED="1")  # 64 as asked, not its unvalidated 512
    assert su["decision"] == "serving", su
    assert (su["reuse"], su["warm"]) == ("align64", True), su
    assert not any(x.startswith(DEFAULT_LINE) for x in lines), lines
    assert reuse_line(lines) == {"reuse": "align64", "warm": True, "warm_delay_ms": 200}, lines


# --------------------------------------------------------------- N35 stage 6 P5: the store's counters on /metrics

BLOCK = 74752  # Engine::state_bytes() of the tiny model: 2 DeltaNet layers' S and conv window [calc]
LONG = 1664
SNAP_METRICS = ("carthage_snapshot_taken_total", "carthage_snapshot_restores_total", "carthage_reuse_miss_total",
                "carthage_snapshot_store_bytes", "carthage_snapshot_refused_total", "carthage_snapshot_evicted_total")


@pytest.fixture(scope="module")
def long_model(tmp_path_factory) -> Path:
    """The tiny model with a RoPE table for three pieces of R (tests/test_q35_reuse.py)."""
    d = tmp_path_factory.mktemp("q35metrics")
    q35_dn.TINY.write_checkpoint(d / "ckpt")
    q35_dn.cq.convert(str(d / "ckpt"), str(d / "model.cbin"), max_len=LONG, threads=1)
    return d / "model.cbin"


def digits(n: int, seed: int) -> str:
    """n prompt tokens, all inside the tiny model's 96 ids: Qwen3's pre-tokenizer splits digits one per token."""
    return "".join(str((seed + 7 * i + (i * i) % 5) % 10) for i in range(n))


def served_metrics(cbin: Path, tmp: Path, prompts: List[str], *args: str) -> Dict[str, float]:
    port = free_port()
    log = tmp / f"server{port}.log"
    with open(log, "w") as err:
        p = subprocess.Popen([*PDEATH, str(BIN), "--model-dir", str(MODEL), "--cbin", str(cbin), "--max-len", str(LONG),
                              "--vram-cap-mib", "0", "--insecure-local", "--host", "127.0.0.1", "--port", str(port),
                              "--model-id", "tiny", "--rate-per-minute", "0", *args], stdout=subprocess.DEVNULL,
                             stderr=err, env=environment())
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(600):
            try:
                if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.2)
        for pr in prompts:
            r = httpx.post(url + "/v1/completions", json={"model": "tiny", "prompt": pr, "max_tokens": 2,
                                                          "temperature": 0}, timeout=120)
            assert r.status_code == 200, (r.text, log.read_text()[-2000:])
            assert r.json()["usage"]["prompt_tokens"] == len(pr), r.json()
        text = httpx.get(url + "/metrics", timeout=10).text
    finally:
        p.terminate()
        p.wait(30)
    return {ln.split()[0]: float(ln.split()[-1]) for ln in text.splitlines() if ln and not ln.startswith("#")}


def test_metrics_after_two_turns_report_the_store(long_model, tmp_path):
    """Turn 1 (1,100 rows) misses and publishes the snapshots at 512 and 1,024; turn 2 (its 1,100 rows + 200) restores
    1,024 and publishes none (no new cell below 1,300). The store's byte ledger holds at least the two entries,
    nothing refused or evicted."""
    first = digits(1100, 3)
    m = served_metrics(long_model, tmp_path, [first, first + digits(200, 4)])
    assert all(k in m for k in SNAP_METRICS), sorted(m)
    got = {k: m[k] for k in SNAP_METRICS}
    want = {"carthage_snapshot_taken_total": 2, "carthage_snapshot_restores_total": 1, "carthage_reuse_miss_total": 1,
            "carthage_snapshot_refused_total": 0, "carthage_snapshot_evicted_total": 0}
    assert {k: got[k] for k in want} == want, got
    assert got["carthage_snapshot_store_bytes"] >= 2 * BLOCK, got
    assert m["carthage_prompt_reused_tokens_total"] == 1024, m


def test_metrics_without_recurrent_reuse_have_no_store_lines(long_model, tmp_path):
    m = served_metrics(long_model, tmp_path, [digits(600, 5)], "--reuse", "0")
    assert not any(k in m for k in SNAP_METRICS), sorted(m)


def counted(cbin: Path, tmp: Path, *args: str) -> Tuple[Dict, int]:
    """The native server on the tiny model: its startup line and /v1/messages/count_tokens of what Claude Code sends
    (`thinking: adaptive`). count_tokens renders and encodes the prompt and runs no engine: the chat template's ids
    lie outside the tiny model's 96, so a generation would be refused before the engine."""
    port = free_port()
    log = tmp / f"server{port}.log"
    with open(log, "w") as err:
        p = subprocess.Popen([*PDEATH, str(BIN), "--model-dir", str(MODEL), "--cbin", str(cbin), "--max-len",
                              str(q35_dn.MAX_LEN), "--vram-cap-mib", "0", "--insecure-local", "--host", "127.0.0.1",
                              "--port", str(port), "--model-id", "tiny", "--rate-per-minute", "0", *args],
                             stdout=subprocess.DEVNULL, stderr=err, env=environment())
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(600):
            try:
                if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                if p.poll() is not None:
                    raise AssertionError(log.read_text()[-2000:]) from None
                time.sleep(0.2)
        r = httpx.post(url + "/v1/messages/count_tokens", json={
            "model": "tiny", "thinking": {"type": "adaptive"}, "messages": [{"role": "user", "content": "12345"}]},
            timeout=60)
        assert r.status_code == 200, (r.text, log.read_text()[-2000:])
    finally:
        p.terminate()
        p.wait(30)
    su = [ln for ln in log.read_text().splitlines() if ln.startswith("carthage-server: startup {")]
    assert len(su) == 1, log.read_text()[-2000:]
    return json.loads(su[0].split(" ", 2)[2]), r.json()["input_tokens"]


def test_g621_thinking_off_renders_the_disabled_prompt_on_the_gpu_server(recurrent, tmp_path):
    """N5 G621 c on the native engine: Qwen3-0.6B's template reads enable_thinking, so under --thinking off a request
    with `thinking: adaptive` renders the closed block (`<think>\\n\\n</think>\\n\\n`, 4 more ids), as the llama.cpp
    reference rows' `--chat-template-kwargs {"enable_thinking":false}` did; the startup line names the setting."""
    su_req, n_req = counted(recurrent, tmp_path)
    su_off, n_off = counted(recurrent, tmp_path, "--thinking", "off", "--repeat-turn-unedited", "end",
                            "--edit-tools", "Write,Patch", "--dup-calls", "keep", "--tool-result-order", "call",
                            "--truncated-call", "raw", "--stagnation-note", "off", "--readonly-tools", "View,Read",
                            "--pre-stop-review", "contract", "--edit-evidence", "followup")
    # N5 G731, G735: the rule after an edit and the edit evidence, the defaults and an override
    assert (su_req["repeat_edited"], su_req["edit_evidence"], su_off["edit_evidence"]) == ("end", "tool", "followup"), (su_req, su_off)
    assert su_req["repeat_results"] == "ignore", su_req  # N5 G771
    assert (su_req["dup_calls"], su_off["dup_calls"]) == ("drop", "keep"), (su_req, su_off)  # N5 G695 a
    # --truncated-call: the rule and its bound, the default and raw
    assert (su_req["truncated_call"], su_off["truncated_call"]) == ("note:2", "raw"), (su_req, su_off)
    # N5 G629: the tool-result order, the default (client since G700 a) and the override
    assert (su_req["tool_result_order"], su_off["tool_result_order"]) == ("client", "call"), (su_req, su_off)
    # N5 G695: the no-edit rule and its tool set, the default and an override, named in the startup line
    # N5 G719: the default is hold, named with its cap
    assert (su_req["repeat_unedited"], su_req["edit_tools"]) == ("hold:5", "Edit,MultiEdit,NotebookEdit,Write"), su_req
    assert (su_off["repeat_unedited"], su_off["edit_tools"]) == ("end", "Patch,Write"), su_off
    # N5 G707: the stagnation note (on by default since the T2 rows of G739) and its readonly tools, and an override
    assert (su_req["stagnation_note"], su_req["readonly_tools"]) == ("on", "Glob,Grep,Read"), su_req
    assert (su_off["stagnation_note"], su_off["readonly_tools"]) == ("off", "Read,View"), su_off
    assert (su_req["pre_stop_review"], su_off["pre_stop_review"]) == ("off", "contract"), (su_req, su_off)  # N5 G723, G734
    assert (su_req["decision"], su_req["thinking"]) == ("serving", "request"), su_req
    assert su_req["reply_repeat"] == "stop:4:256:2048", su_req  # N5 G640: the default, named in the startup line
    assert (su_off["decision"], su_off["thinking"]) == ("serving", "off"), su_off
    assert n_off == n_req + 4, (n_req, n_off)
