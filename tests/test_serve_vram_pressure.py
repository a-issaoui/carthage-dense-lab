"""X5 runtime VRAM pressure on carthage-server: another process (research/x5/vram_hog.cu) takes ALL free device memory
after the server started - between requests, and while a streamed request decodes. OPT-IN (CARTHAGE_TEST_VRAM_PRESSURE=1):
filling the device crosses this machine's VRAM watchdog line (~/.local/bin/vram-watchdog.sh kills the largest
non-protected GPU process above 3,600 MiB, to keep the desktop alive), so the default suite does not run them; their
own file keeps this pytest process free of a CUDA context (never the watchdog's bystander). The measurements behind
them: research/x5/vram_pressure.py, research/x5/vram_pressure_active.py. GPU: run under tools/measuring_lock.py run --."""
import json
import os
import subprocess
import threading
import time

import pytest

from test_serve_gpu import PDEATH, ROOT, httpx, plan_server, write_plan

pytestmark = pytest.mark.skipif(os.environ.get("CARTHAGE_TEST_VRAM_PRESSURE") != "1",
                                reason="opt-in: fills the device past the VRAM watchdog's line (CARTHAGE_TEST_VRAM_PRESSURE=1)")


def test_native_server_vram_taken_after_startup_fails_requests_explicitly(tmp_path):
    """X5: another process takes all free device memory after the server started, before its first request (no CUDA
    graph built yet: research/x5/vram_pressure.py). Every request returns either a fresh unpressured server's answer or
    the generic 500 with the engine's reason on stderr only - never another answer - the server stays up, and after the
    release every answer is that reference again. The attempt counts only if the hog outlived the pressure phase (the
    watchdog may kill it); else it is retried, up to 3 times."""
    hog_bin = tmp_path / "vram_hog"
    subprocess.run(["nvcc", "-O2", "-o", str(hog_bin), str(ROOT / "research/x5/vram_hog.cu")], check=True,
                   capture_output=True)
    plan = write_plan(tmp_path, "pressure", args=["--max-len", "1024", "--slots", "2"])
    msgs = [[{"role": "user", "content": q}] for q in ("Name three rivers in Africa.", "Give one fact about 7.",
                                                       "Name a city starting with K.")]

    def ask_all(url):  # two concurrent (a batched round) then one alone
        res: list = [None] * 3

        def go(i):
            r = httpx.post(url + "/v1/chat/completions", timeout=600,
                           json={"model": "q7", "messages": msgs[i], "max_tokens": 24, "temperature": 0,
                                 "repetition_penalty": 1})
            res[i] = (r.status_code, r.json()["choices"][0]["message"]["content"] if r.status_code == 200 else r.json())
        th = [threading.Thread(target=go, args=(i,)) for i in (0, 1)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        go(2)
        return res

    def ready(p, url, lines):
        for _ in range(240):
            try:
                if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                assert p.poll() is None, "".join(lines)
                time.sleep(0.5)

    def start():
        p, port = plan_server(plan, "--reuse", "64")
        lines, out = [], p.stdout
        assert out is not None
        threading.Thread(target=lambda: lines.extend(out), daemon=True).start()
        url = f"http://127.0.0.1:{port}"
        ready(p, url, lines)
        return p, url, lines
    p, url, lines = start()  # the reference: a fresh server, no pressure
    try:
        ref = ask_all(url)
    finally:
        p.terminate()
        p.wait(timeout=60)
    assert all(s == 200 for s, _ in ref), ref
    generic = {"error": {"message": "internal server error", "type": "server_error", "param": None, "code": None}}
    for _attempt in range(3):  # the pressure counts only if the hog outlived the phase (the VRAM watchdog kills it)
        p, url, lines = start()
        try:
            hog = subprocess.Popen([*PDEATH, str(hog_bin), "0"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   text=True)
            assert hog.stdout is not None and hog.stdin is not None
            held = hog.stdout.readline()
            assert held.startswith("HELD"), held
            try:
                under = ask_all(url)
                survived = hog.poll() is None
            finally:
                hog.stdin.close()
                hog.wait(timeout=60)
            assert p.poll() is None, "".join(lines)
            after = ask_all(url)
        finally:
            p.terminate()
            p.wait(timeout=60)
        assert after == ref, (after, ref)  # the invariants hold on every attempt, pressured throughout or not
        for (s, got), (_, want) in zip(under, ref, strict=True):
            assert (s == 200 and got == want) or (s == 500 and got == generic), (s, got, want)
        failed = sum(s == 500 for s, _ in under)
        reasons = [ln for ln in lines if ln.startswith("carthage-server: request failed in the engine: ")]
        assert len(reasons) == failed, (failed, reasons)
        if survived:
            return
    pytest.fail("the hog never outlived the pressure phase in 3 attempts (the VRAM watchdog kills it above 3,600 MiB)")


def test_native_server_vram_taken_during_a_request(tmp_path):
    """X5: another process takes all free device memory while streamed request A decodes (at its first token, on a
    cold server); B then joins A's rounds (batch size 2: a draft graph not built yet - instantiating it fails for lack
    of memory, and the engine drafts without it: research/x5/vram_pressure_active.py). Each stream ends with a
    finish_reason and a fresh unpressured server's text, or with the generic "generation failed" event over a prefix of
    it (one logged reason each); the server stays up; after the release both answers are exact. The attempt counts only
    if the hog was alive at B's second token (the watchdog may kill it); else it is retried, up to 3 times."""
    hog_bin = tmp_path / "vram_hog"
    subprocess.run(["nvcc", "-O2", "-o", str(hog_bin), str(ROOT / "research/x5/vram_hog.cu")], check=True,
                   capture_output=True)
    plan = write_plan(tmp_path, "inflight", args=["--max-len", "1024", "--slots", "2"])
    msgs = {"A": "Write a short story about a lighthouse keeper.", "B": "Describe how a bicycle gear works."}
    generic = {"error": {"message": "generation failed", "type": "server_error", "param": None, "code": None}}

    def stream(url, q, n, on_first=None, on_second=None):
        res = {"text": "", "finish": None, "error": None}
        seen = 0
        with httpx.stream("POST", url + "/v1/chat/completions", timeout=600,
                          json={"model": "q7", "messages": [{"role": "user", "content": q}], "max_tokens": n,
                                "temperature": 0, "repetition_penalty": 1, "stream": True}) as r:
            assert r.status_code == 200, r.read()
            for line in r.iter_lines():
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if "error" in d:
                    res["error"] = d
                    continue
                for ch in d.get("choices") or []:
                    c = (ch.get("delta") or {}).get("content")
                    if c:
                        res["text"] += c
                        seen += 1
                        if on_first:
                            on_first()
                            on_first = None
                        if seen == 2 and on_second:
                            on_second()
                    res["finish"] = ch.get("finish_reason") or res["finish"]
        return res

    def start():
        p, port = plan_server(plan, "--reuse", "64")
        lines, out = [], p.stdout
        assert out is not None
        threading.Thread(target=lambda: lines.extend(out), daemon=True).start()
        url = f"http://127.0.0.1:{port}"
        for _ in range(240):
            try:
                if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                assert p.poll() is None, "".join(lines)
                time.sleep(0.5)
        return p, url, lines

    def pair(url, on_first=None, held=None, hog_alive=None):
        res, a_done = {}, threading.Event()

        def b():
            if held:
                held.wait(timeout=60)
            res["a_done_when_b_started"] = a_done.is_set()  # B must join A's rounds, not run after A
            alive = hog_alive

            def second():
                if alive is not None:
                    res["pressured"] = alive()
            res["B"] = stream(url, msgs["B"], 64, on_second=second)
        tb = threading.Thread(target=b)
        tb.start()
        res["A"] = stream(url, msgs["A"], 128, on_first)
        a_done.set()
        tb.join()
        return res
    p, url, lines = start()
    try:
        ref = pair(url)
    finally:
        p.terminate()
        p.wait(timeout=60)
    assert all(r["finish"] and r["error"] is None for k, r in ref.items() if k in msgs), ref
    for _attempt in range(3):  # counts only if the hog was alive at B's second token (B's first shared round)
        p, url, lines = start()
        hold = threading.Event()
        # spawned HERE (setpriv --pdeathsig follows the spawning thread: a short-lived thread would kill it at once);
        # it takes the memory when A's first token writes a line to it
        h = subprocess.Popen([*PDEATH, str(hog_bin), "0", "wait"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             text=True)
        assert h.stdout is not None and h.stdin is not None
        assert h.stdout.readline().startswith("READY")
        hogs = []

        def take(h=h, hogs=hogs, hold=hold):
            assert h.stdout is not None and h.stdin is not None
            h.stdin.write("go\n")
            h.stdin.flush()
            hogs.append((h, h.stdout.readline()))
            hold.set()
        try:
            under = pair(url, on_first=lambda take=take: threading.Thread(target=take, daemon=True).start(), held=hold,
                         hog_alive=lambda hogs=hogs: bool(hogs) and hogs[0][0].poll() is None)
            for h, _ in hogs:
                assert h.stdin is not None
                h.stdin.close()
                h.wait(timeout=60)
            assert hogs and hogs[0][1].startswith("HELD"), hogs
            assert under["a_done_when_b_started"] is False, under  # B joined A's decode under the pressure
            assert p.poll() is None, "".join(lines)
            after = pair(url)
        finally:
            p.terminate()
            p.wait(timeout=60)
        assert {k: after[k] for k in msgs} == {k: ref[k] for k in msgs}, (after, ref)
        failed = 0
        for k in msgs:
            r = under[k]
            exact = r["error"] is None and r["finish"] and r["text"] == ref[k]["text"]
            explicit = r["error"] == generic and r["finish"] is None and ref[k]["text"].startswith(r["text"])
            assert exact or explicit, (k, r, ref[k])
            failed += not exact
        reasons = [ln for ln in lines if ln.startswith("carthage-server: request failed in the engine: ")]
        assert len(reasons) == failed, (failed, reasons)
        if under.get("pressured"):
            return
    pytest.fail("the hog was never alive at B's second token in 3 attempts (the VRAM watchdog kills it)")
