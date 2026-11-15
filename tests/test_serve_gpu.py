"""ROADMAP P1 end to end on the GPU: tools/serve.py on a real artifact; a greedy chat request returns exactly the text of
the engine's own greedy stream for the same prompt ids, streamed and not. Needs the GPU (run under the measuring lock)."""
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime import native_dense  # noqa: E402

MODEL = ROOT / "models/hf/Qwen3-0.6B"
CBIN = ROOT / "models/cbin/qwen3-0.6b-c4a5.cbin"
pytestmark = pytest.mark.skipif(not (native_dense.available() and CBIN.exists()), reason="needs the library and c4a5")
httpx = pytest.importorskip("httpx")


# spawned servers die with this pytest process (setpriv --pdeathsig): a killed run must not leave a 7B holding the GPU for
# the files after it (X5 queue 48: the VRAM watchdog killed this file's pytest; its orphaned server failed 3 later files)
PDEATH = ["setpriv", "--pdeathsig", "TERM"]


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def startup(out):
    """carthage-server's one startup summary (X5): the JSON object of its "startup" stderr line."""
    lines = [ln for ln in out.splitlines() if ln.startswith("carthage-server: startup {")]
    assert len(lines) == 1, out
    return json.loads(lines[0].split("startup ", 1)[1])


def test_served_greedy_equals_the_engine():
    from runtime.native_tokenizer import NativeTokenizer
    tok = NativeTokenizer(str(MODEL))
    messages = [{"role": "user", "content": "Name three rivers in Africa."}]
    ids = tok.chat_ids(messages)
    eng = native_dense.NativeDense(str(CBIN), max_len=1024)
    got = []
    eng.stream(ids, 48, stop_ids=[151645, 151643], temperature=0.0, on_token=lambda t: got.append(t) or True)
    eng.close()
    want = tok.decode(got, skip_special_tokens=True)

    port = free_port()
    p = subprocess.Popen([*PDEATH, sys.executable, str(ROOT / "tools/serve.py"), "--model-dir", str(MODEL), "--cbin", str(CBIN),
                          "--max-len", "1024", "--insecure-local", "--port", str(port), "--model-id", "qwen3"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ))
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(240):
            try:
                if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.5)
        body = {"model": "qwen3", "messages": messages, "temperature": 0, "max_tokens": 48}
        r = httpx.post(url + "/v1/chat/completions", json=body, timeout=120).json()
        assert r["choices"][0]["message"]["content"] == want, (r, want)
        assert r["usage"]["prompt_tokens"] == len(ids) and r["usage"]["completion_tokens"] == len(got)
        text = ""
        with httpx.stream("POST", url + "/v1/chat/completions", json=dict(body, stream=True), timeout=120) as s:
            for line in s.iter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    ev = json.loads(line[6:])
                    text += "".join(c["delta"].get("content", "") for c in ev["choices"])
        assert text == want
        # P2 on the real engine: a seeded top_k request is reproducible and the seed matters; greedy logprobs are
        # self-consistent (each token is its own top-1 alternative)
        samp = dict(body, temperature=0.8, top_k=20, top_p=0.95, repetition_penalty=1.1, max_tokens=40)
        a1 = httpx.post(url + "/v1/chat/completions", json=dict(samp, seed=11), timeout=120).json()
        a2 = httpx.post(url + "/v1/chat/completions", json=dict(samp, seed=11), timeout=120).json()
        b1 = httpx.post(url + "/v1/chat/completions", json=dict(samp, seed=12), timeout=120).json()
        assert a1["choices"][0]["message"]["content"] == a2["choices"][0]["message"]["content"]
        assert a1["choices"][0]["message"]["content"] != b1["choices"][0]["message"]["content"]
        g = httpx.post(url + "/v1/chat/completions", json=dict(body, logprobs=True, top_logprobs=3), timeout=120).json()
        content = g["choices"][0]["logprobs"]["content"]
        assert g["choices"][0]["message"]["content"] == want and len(content) == len(got)
        assert all(e["top_logprobs"][0]["token"] == e["token"] and abs(e["top_logprobs"][0]["logprob"] - e["logprob"]) < 1e-6
                   for e in content)
    finally:
        p.terminate()
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            p.kill()



def test_python_server_vram_admission():
    """X5: tools/serve.py admits as carthage-server: the cap of this GPU's hardware profile by default (serving), a cap
    below its after-load memory + reserve refuses after load, an invalid VRAM_KILL_MB refuses before load, and
    --vram-cap-mib 0 serves unenforced - each with one "serve: startup" summary."""
    def start(*flags, env_extra=None):
        env = {k: v for k, v in os.environ.items() if k != "VRAM_KILL_MB"}
        env.update(env_extra or {})
        port = free_port()
        return subprocess.Popen([*PDEATH, sys.executable, str(ROOT / "tools/serve.py"), "--model-dir", str(MODEL), "--cbin",
                                 str(CBIN), "--max-len", "1024", "--insecure-local", "--port", str(port), *flags],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env), port

    def summary(out):
        lines = [ln for ln in out.splitlines() if ln.startswith("serve: startup {")]
        assert len(lines) == 1, out
        return json.loads(lines[0].split("startup ", 1)[1])

    def serving(*flags):
        p, port = start(*flags)
        lines = []
        out_ = p.stdout
        assert out_ is not None
        try:
            for line in out_:
                lines.append(line)
                if line.startswith("serve: startup {"):
                    break
            su = summary("".join(lines))
            if su["decision"] == "serving":
                for _ in range(240):
                    try:
                        if httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=1).status_code == 200:
                            break
                    except httpx.HTTPError:
                        assert p.poll() is None, "".join(lines)
                        time.sleep(0.5)
        finally:
            p.terminate()
            p.wait(timeout=60)
        return su
    su = serving()
    assert su["decision"] == "serving" and "hardware_profiles" in su["cap_source"] and su["cap_mib"] == 3400, su
    assert su["device_after_load_mib"] + su["reserve_mib"] <= su["cap_mib"], su
    p, _ = start("--vram-cap-mib", str(int(su["device_after_load_mib"]) + 10))  # below after-load + the 16 reserve
    out, _ = p.communicate(timeout=300)
    r = summary(out)
    assert p.returncode == 2 and r["stage"] == "post-load" and "VRAM admission refused" in r["reason"], out
    p, _ = start(env_extra={"VRAM_KILL_MB": "3400junk"})
    out, _ = p.communicate(timeout=300)
    r = summary(out)
    assert p.returncode == 2 and r["stage"] == "cap" and "VRAM_KILL_MB must be a positive" in r["reason"], out
    su = serving("--vram-cap-mib", "0")
    assert su["decision"] == "serving" and su["cap_mib"] == 0 and "not enforced" in su["cap_source"], su
    p, _ = start("--vram-cap-mib", "-1")
    out, _ = p.communicate(timeout=300)
    assert p.returncode == 2 and summary(out)["stage"] == "cap", out


def test_native_server_greedy_equals_the_engine():
    """R2a: build/carthage-server on the real artifact answers exactly what the engine generates."""
    binary = ROOT / "build/carthage-server"
    if not binary.exists():
        pytest.skip("needs build/carthage-server")
    from runtime.native_tokenizer import NativeTokenizer
    tok = NativeTokenizer(str(MODEL))
    messages = [{"role": "user", "content": "Name three rivers in Africa."}]
    ids = tok.chat_ids(messages)
    eng = native_dense.NativeDense(str(CBIN), max_len=1024)
    got = []
    eng.stream(ids, 48, stop_ids=[151645, 151643], temperature=0.0, on_token=lambda t: got.append(t) or True)
    eng.close()
    want = tok.decode(got, skip_special_tokens=True)
    port = free_port()
    p = subprocess.Popen([*PDEATH, str(binary), "--model-dir", str(MODEL), "--cbin", str(CBIN), "--max-len", "1024",
                          "--insecure-local", "--port", str(port), "--model-id", "qwen3"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(240):
            try:
                if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.5)
        body = {"model": "qwen3", "messages": messages, "temperature": 0, "max_tokens": 48}
        r = httpx.post(url + "/v1/chat/completions", json=body, timeout=120).json()
        assert r["choices"][0]["message"]["content"] == want and r["usage"]["completion_tokens"] == len(got)
        text = ""
        with httpx.stream("POST", url + "/v1/chat/completions", json=dict(body, stream=True), timeout=120) as s:
            for line in s.iter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    text += "".join(c["delta"].get("content", "") for c in json.loads(line[6:])["choices"])
        assert text == want
        g = httpx.post(url + "/v1/chat/completions", json=dict(body, logprobs=True, top_logprobs=2), timeout=120).json()
        content = g["choices"][0]["logprobs"]["content"]
        assert all(e["top_logprobs"][0]["token"] == e["token"] for e in content) and len(content) == len(got)
        samp = dict(body, temperature=0.8, top_k=20, seed=5, max_tokens=30)
        a1 = httpx.post(url + "/v1/chat/completions", json=samp, timeout=120).json()
        a2 = httpx.post(url + "/v1/chat/completions", json=samp, timeout=120).json()
        assert a1["choices"][0]["message"]["content"] == a2["choices"][0]["message"]["content"]
    finally:
        p.terminate()
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            p.kill()


@pytest.mark.parametrize("model,cbin", [("models/hf/Qwen2.5-1.5B-Instruct", "models/cbin/qwen2.5-1.5b-m0.cbin"),
                                        ("models/hf/Qwen3-0.6B", "models/cbin/qwen3-0.6b-c4a5.cbin")])
def test_native_server_reuse_and_warm_keep_greedy_answers(model, cbin):
    """X5 H03 through build/carthage-server: a 3-turn greedy chat with --reuse 64 --warm (each turn's history re-prefilled
    while idle, as the next request's template renders it: H03-T) answers exactly as --reuse 0, with no failed warm, and
    reuses more prompt rows than --reuse 64 alone (the previous answers' rows; Codex H03 r1 #5). Qwen2.5 renders an
    earlier answer as generated; Qwen3 re-renders it (the think block), the case H03-T exists for."""
    binary = ROOT / "build/carthage-server"
    assert binary.exists(), "make build/carthage-server"
    model, cbin = ROOT / model, ROOT / cbin
    turns = ["Name three rivers in Africa.", "Which is the longest?", "Give one fact about it."]

    def chat(flags, pace=0.6):
        port = free_port()
        p = subprocess.Popen([*PDEATH, str(binary), "--model-dir", str(model), "--cbin", str(cbin), "--max-len", "1024",
                              "--insecure-local", "--port", str(port), "--model-id", "qwen3", "--rate-per-minute", "0",
                              *flags], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env=dict(os.environ, CARTHAGE_TEST_REUSE64_UNVALIDATED="1"))  # this test validates 64
        try:
            url = f"http://127.0.0.1:{port}"
            for _ in range(240):
                try:
                    if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(0.5)
            # a system prompt long enough that each turn crosses 64-row boundaries (short Qwen3 turns re-rendered without
            # their think block otherwise never reach the next boundary, and warm vs plain reuse tie at 64)
            msgs, answers = [{"role": "system", "content": "You are a careful geography tutor. " * 24}], []
            for t in turns:
                msgs.append({"role": "user", "content": t})
                r = httpx.post(url + "/v1/chat/completions", timeout=300,
                               json={"model": "qwen3", "messages": msgs, "max_tokens": 80, "temperature": 0})
                assert r.status_code == 200, r.text
                answers.append(r.json()["choices"][0]["message"]["content"])
                msgs.append({"role": "assistant", "content": answers[-1]})
                time.sleep(pace)  # a human-paced turn: the warm starts after --warm-delay-ms of idle time
            m = httpx.get(url + "/metrics").text
            reused = [float(ln.split()[-1]) for ln in m.splitlines() if ln.startswith("carthage_prompt_reused_tokens_total ")]
            time.sleep(1)  # the last warm finishes before shutdown
            return answers, (reused or [None])[0]
        finally:
            p.terminate()
            out, _ = p.communicate(timeout=30)
            assert "warm failed" not in out, out

    warm, warm_rows = chat(["--reuse", "64", "--warm"])
    plain, plain_rows = chat(["--reuse", "64", "--no-warm"])  # warm is on by default since N5 G271
    off, off_rows = chat(["--reuse", "0"])  # reuse is on by default since N5 G271
    tight, tight_rows = chat(["--reuse", "64", "--warm"], pace=0)  # back-to-back turns: the delay skips every warm
    assert warm == plain == off == tight
    assert tight_rows == plain_rows, (tight_rows, plain_rows)
    assert off_rows is None and warm_rows is not None and plain_rows is not None and warm_rows > plain_rows, \
        (warm_rows, plain_rows)


def test_native_server_7b_reuse_and_warm_keep_greedy_answers():
    """X5 Track L 1 + 2: build/carthage-server --bpts serves the 7B engine; a 3-turn greedy chat with --reuse --warm
    (whole 256-row chunks, the history re-prefilled while idle) answers exactly as without reuse and reuses more prompt
    rows than --reuse alone; a request the 7B engine cannot serve exactly (top_k) is refused, not approximated."""
    binary, cbin = ROOT / "build/carthage-server", ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin"
    model = ROOT / "models/hf/Qwen2.5-1.5B-Instruct"  # the Qwen2.5 tokenizer and chat template (shared by the 7B)
    assert binary.exists() and cbin.exists()
    turns = ["Name three rivers in Africa.", "Which is the longest?", "Give one fact about it."]

    def chat(flags):
        port = free_port()
        env = dict(os.environ, CARTHAGE_DRAFT_TAU="0.4", OMP_WAIT_POLICY="ACTIVE", OMP_NUM_THREADS="10", VRAM_KILL_MB="3600")
        p = subprocess.Popen([*PDEATH, str(binary), "--model-dir", str(model), "--cbin", str(cbin), "--bpts", "--max-len", "2048",
                              "--insecure-local", "--port", str(port), "--model-id", "q7", "--rate-per-minute", "0",
                              *flags], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        try:
            url = f"http://127.0.0.1:{port}"
            for _ in range(240):
                try:
                    if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(0.5)
            msgs, answers = [{"role": "system", "content": "You are a careful geography tutor. " * 60}], []
            for t in turns:
                msgs.append({"role": "user", "content": t})
                r = httpx.post(url + "/v1/chat/completions", timeout=600,
                               json={"model": "q7", "messages": msgs, "max_tokens": 80, "temperature": 0,
                                     "repetition_penalty": 1})  # Qwen2.5's generation_config sets 1.1: not exact here
                assert r.status_code == 200, r.text
                answers.append(r.json()["choices"][0]["message"]["content"])
                msgs.append({"role": "assistant", "content": answers[-1]})
                time.sleep(0.6)  # human-paced: the warm starts after --warm-delay-ms of idle time
            refused = httpx.post(url + "/v1/chat/completions", timeout=600,
                                 json={"model": "q7", "messages": msgs[:2], "max_tokens": 4, "top_k": 5,
                                       "repetition_penalty": 1})
            m = httpx.get(url + "/metrics").text
            reused = [float(ln.split()[-1]) for ln in m.splitlines() if ln.startswith("carthage_prompt_reused_tokens_total ")]
            time.sleep(1)
            return answers, (reused or [None])[0], refused.status_code
        finally:
            p.terminate()
            out, _ = p.communicate(timeout=60)
            assert "warm failed" not in out, out

    warm, warm_rows, refused = chat(["--reuse", "512", "--warm"])
    plain, plain_rows, _ = chat(["--reuse", "512", "--no-warm"])  # warm is on by default since N5 G271
    cr1, cr1_rows, _ = chat(["--reuse", "64", "--warm"])  # X5 CR1: class-preserving reuse
    off, off_rows, _ = chat(["--reuse", "0"])  # reuse is on by default since N5 G271
    assert warm == plain == cr1 == off
    assert off_rows is None and warm_rows is not None and plain_rows is not None and warm_rows > plain_rows, \
        (warm_rows, plain_rows)
    assert cr1_rows is not None and cr1_rows > warm_rows, (cr1_rows, warm_rows)
    assert refused >= 400


def test_native_server_7b_batched_requests_equal_single_slot():
    """X5 P3: carthage-server --bpts --bpts-slots 3 serves 4 concurrent greedy chats (one queues) in shared verification
    rounds; every answer equals the 1-slot server's answer to the same request served alone."""
    binary, cbin = ROOT / "build/carthage-server", ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin"
    model = ROOT / "models/hf/Qwen2.5-1.5B-Instruct"  # the Qwen2.5 tokenizer and chat template (shared by the 7B)
    assert binary.exists() and cbin.exists()
    asks = ["Name three rivers in Africa.", "Write a Python function that reverses a string.",
            "What is 17 times 23? Answer with the number.", "Give two synonyms of quick."]

    def serve(flags, concurrent):
        port = free_port()
        env = dict(os.environ, CARTHAGE_DRAFT_TAU="0.4", OMP_WAIT_POLICY="ACTIVE", OMP_NUM_THREADS="10", VRAM_KILL_MB="3600")
        p = subprocess.Popen([*PDEATH, str(binary), "--model-dir", str(model), "--cbin", str(cbin), "--bpts", "--max-len", "1024",
                              "--insecure-local", "--port", str(port), "--model-id", "q7", "--rate-per-minute", "0",
                              *flags], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        try:
            url = f"http://127.0.0.1:{port}"
            for _ in range(240):
                try:
                    if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(0.5)
            out = [None] * len(asks)

            def ask(i):
                r = httpx.post(url + "/v1/chat/completions", timeout=600,
                               json={"model": "q7", "messages": [{"role": "user", "content": asks[i]}], "max_tokens": 48,
                                     "temperature": 0, "repetition_penalty": 1})
                assert r.status_code == 200, r.text
                out[i] = r.json()["choices"][0]["message"]["content"]
            if concurrent:
                th = [threading.Thread(target=ask, args=(i,)) for i in range(len(asks))]
                for t in th:
                    t.start()
                for t in th:
                    t.join()
            else:
                for i in range(len(asks)):
                    ask(i)
            return out
        finally:
            p.terminate()
            p.communicate(timeout=60)

    single = serve([], False)
    batched = serve(["--bpts-slots", "3", "--reuse", "64"], True)
    assert None not in batched and batched == single, (batched, single)


def test_native_server_vram_admission():
    """X5: carthage-server refuses to serve when the device memory in use after load + its runtime reserve exceeds
    --vram-cap-mib, and serves when it fits. Device-wide memory (other processes count), so the boundary is taken from
    the server's own startup summary: a cap 5 MiB below after-load + reserve refuses, 5 MiB above serves; 7B 4 x 1024
    slots at LO 240 (~3,500 MiB on an idle GPU) is refused at the 3,400 MiB comparison cap."""
    binary, cbin = ROOT / "build/carthage-server", ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin"
    model = ROOT / "models/hf/Qwen2.5-1.5B-Instruct"
    env = dict(os.environ, OMP_WAIT_POLICY="ACTIVE", OMP_NUM_THREADS="10")
    env.pop("VRAM_KILL_MB", None)
    env.pop("CARTHAGE_DRAFT_TAU", None)  # N5 G117: the server itself serves the measured tau 0.4

    def start(lo, cap=None):
        port = free_port()
        args = [str(binary), "--model-dir", str(model), "--cbin", str(cbin), "--bpts", "--max-len", "1024",
                "--bpts-slots", "4", "--lo-cache-mb", str(lo), "--insecure-local", "--port", str(port), "--model-id", "q7",
                "--rate-per-minute", "0"] + (["--vram-cap-mib", str(cap)] if cap is not None else [])
        p = subprocess.Popen([*PDEATH, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        return p, f"http://127.0.0.1:{port}"

    def serve_one(p, url):
        try:
            for _ in range(240):
                try:
                    if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                        break
                except httpx.HTTPError:
                    assert p.poll() is None, p.communicate()[0]
                    time.sleep(0.5)
            r = httpx.post(url + "/v1/chat/completions", timeout=600,
                           json={"model": "q7", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4,
                                 "temperature": 0, "repetition_penalty": 1})
            assert r.status_code == 200, r.text
        finally:
            p.terminate()
            out, _ = p.communicate(timeout=60)
        return out

    p, _ = start(240, 3400)
    out, _ = p.communicate(timeout=300)
    su = startup(out)
    assert p.returncode == 2 and su["stage"] == "post-load" and "VRAM admission refused" in su["reason"], out
    su = startup(serve_one(*start(120, 0)))  # --vram-cap-mib 0: not enforced, the summary names the memory in use
    assert su["decision"] == "serving" and su["cap_mib"] == 0 and "not enforced" in su["cap_source"], su
    assert su["draft_tau"] == 0.4, su  # N5 G117 (the 7B server; queue 14 found it misplaced in the Python one)
    need = round(su["device_after_load_mib"] + su["reserve_mib"])
    p, _ = start(120, need - 5)
    out, _ = p.communicate(timeout=300)
    assert p.returncode == 2 and "VRAM admission refused" in startup(out)["reason"], out
    su = startup(serve_one(*start(120, need + 5)))
    assert su["decision"] == "serving" and su["cap_mib"] == need + 5 and su["cap_source"] == "--vram-cap-mib", su
    p, _ = start(240)  # no flag, no VRAM_KILL_MB: the cap of this GPU's hardware profile (enforced by default)
    out, _ = p.communicate(timeout=300)
    su = startup(out)
    assert p.returncode == 2 and "hardware_profiles" in su["cap_source"] and "VRAM admission refused" in su["reason"], out


PLAN_CBIN = ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin"


def plan_server(plan, *flags, env_extra=None, binary=None, cbin=None):
    """carthage-server on the 7B with --plan PLAN (no VRAM_KILL_MB: the cap comes from the hardware profile)."""
    env = {k: v for k, v in os.environ.items() if k not in ("VRAM_KILL_MB", "CARTHAGE_BATCH_PIECE",
                                                            "CARTHAGE_PREBUILD_GRAPHS")}
    env.update(CARTHAGE_DRAFT_TAU="0.4", OMP_WAIT_POLICY="ACTIVE", OMP_NUM_THREADS="10", **(env_extra or {}))
    port = free_port()
    args = [str(binary or ROOT / "build/carthage-server"), "--model-dir", str(ROOT / "models/hf/Qwen2.5-1.5B-Instruct"),
            "--cbin", str(cbin or PLAN_CBIN), "--bpts", "--insecure-local", "--port", str(port), "--model-id", "q7",
            "--rate-per-minute", "0"] + (["--plan", str(plan)] if plan else []) + list(flags)
    return subprocess.Popen([*PDEATH, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env), port


def write_plan(tmp_path, name, preset="long-smooth", edit=None, args=None):
    """A plan from tools/serve_plan.py (the launcher's path), optionally edited to make it stale or malformed. A preset
    is planned for an idle device (--idle-mib 4: the checks under test come before the live-device one; this pytest
    process may hold a CUDA context of its own, ~60 MiB, from the file's in-process tests); args plan for the live one."""
    env = dict(os.environ)
    env.pop("VRAM_KILL_MB", None)
    out = tmp_path / f"{name}.json"
    r = subprocess.run([sys.executable, str(ROOT / "tools/serve_plan.py"), "--cbin", str(PLAN_CBIN),
                        *(args or ["--preset", preset, "--idle-mib", "4"]), "-o", str(out)], env=env, capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr
    if edit:
        d = json.loads(out.read_text())
        edit(d)
        out.write_text(json.dumps(d))
    return out


def test_native_server_refuses_stale_or_mismatched_plans_before_load(tmp_path):
    """X5 plan-to-launch: a plan made for another model header, GPU or cap, a flag or CARTHAGE_BATCH_PIECE /
    CARTHAGE_PREBUILD_GRAPHS that contradicts it, an unenforced cap, a malformed file, or a plan the live device no longer fits is refused before the
    7B loads, with one startup summary naming the stage and the reason."""
    def bump(path, value):
        def f(d):
            *keys, last = path
            for k in keys:
                d = d[k]
            d[last] = value(d[last]) if callable(value) else value
        return f
    cases = [  # (plan edit, flags, env, stage, reason fragment)
        (bump(["format"], "carthage-serve-plan/0"), [], None, "plan", "not a carthage-serve-plan/1 file"),
        (bump(["config", "slots"], 99), [], None, "plan", "out of range"),
        (bump(["model", "header_fnv1a64"], "0" * 16), [], None, "plan", "is not the planned model"),
        (bump(["model", "bytes"], lambda b: b + 1), [], None, "plan", "is not the planned model"),
        (None, ["--max-len", "2048"], None, "plan", "--max-len 2048 contradicts the plan's 1024"),
        (None, ["--bpts-slots", "2"], None, "plan", "--bpts-slots 2 contradicts the plan's 4"),
        (None, [], {"CARTHAGE_BATCH_PIECE": "128"}, "plan", "CARTHAGE_BATCH_PIECE=128 contradicts the plan's batch_piece 256"),
        (None, [], {"CARTHAGE_PREBUILD_GRAPHS": "1"}, "plan",
         "CARTHAGE_PREBUILD_GRAPHS=1 contradicts the plan's prebuild_graphs false"),
        (bump(["config", "prebuild_graphs"], True), [], {"CARTHAGE_PREBUILD_GRAPHS": "0"}, "plan",
         "CARTHAGE_PREBUILD_GRAPHS=0 contradicts the plan's prebuild_graphs true"),
        (bump(["config", "prebuild_graphs"], "yes"), [], None, "plan", "not a bool"),
        (bump(["gpu_uuid"], "GPU-00000000-0000-0000-0000-000000000000"), [], None, "cap", "made for GPU"),
        (bump(["cap_mib"], 3600.0), [], None, "cap", "made for a 3600 MiB cap, this server's cap is 3400"),
        (bump(["cap_mib"], 3400.4), [], None, "cap", "made for a 3400.4 MiB cap, this server's cap is 3400"),
        (bump(["memory", "margin_mib"], float("inf")), [], None, "plan", "out of range"),
        (None, [], {"VRAM_KILL_MB": "inf"}, "cap", "VRAM_KILL_MB must be a positive number"),
        (None, [], {"VRAM_KILL_MB": "3400junk"}, "cap", "VRAM_KILL_MB must be a positive number"),
        (None, ["--vram-reserve-mib", "0"], None, "plan", "--vram-reserve-mib 0 contradicts the plan's 16"),
        (None, ["--fake-engine", "hi"], None, "plan", "--plan is for the 7B BPTS engine"),
        (None, ["--vram-cap-mib", "0"], None, "cap", "--plan needs an enforced cap"),
        (None, ["--vram-cap-mib", "3500"], None, "cap", "this server's cap is 3500 MiB (--vram-cap-mib)"),
        (bump(["memory", "pred_engine_mib"], 3390.0), [], None, "pre-load", "the plan no longer fits the live device"),
    ]
    for i, (edit, flags, env, stage, why) in enumerate(cases):
        p, _ = plan_server(write_plan(tmp_path, f"c{i}", edit=edit), *flags, env_extra=env)
        out, _ = p.communicate(timeout=120)
        su = startup(out)
        assert p.returncode == 2 and su["decision"] == "refused" and su["stage"] == stage and why in su["reason"], (i, out)
        assert su["device_after_load_mib"] is None, (i, su)  # refused before the engine loaded
    p, _ = plan_server(tmp_path / "missing.json")
    out, _ = p.communicate(timeout=120)
    assert p.returncode == 2 and "cannot read the file" in startup(out)["reason"], out
    p, _ = plan_server(None, "--plan", "")  # an empty path (an unset shell variable) is not "no plan"
    out, _ = p.communicate(timeout=120)
    assert p.returncode == 2 and "--plan: an empty path" in out and "startup {" not in out, out


def test_native_server_engine_load_failure_reports_the_summary(tmp_path):
    """X5: an engine that fails to load after admission started (here a dense .cbin given to --bpts), or a tokenizer
    that does not parse, is refused with the one startup summary (stage load / tokenizer), like every other refusal."""
    env = {k: v for k, v in os.environ.items() if k != "VRAM_KILL_MB"}
    r = subprocess.run([*PDEATH, str(ROOT / "build/carthage-server"), "--model-dir", str(ROOT / "models/hf/Qwen2.5-1.5B-Instruct"),
                        "--cbin", str(ROOT / "models/cbin/qwen2.5-1.5b-m0.cbin"), "--bpts", "--insecure-local", "--port",
                        str(free_port()), "--vram-cap-mib", "3400"], capture_output=True, text=True, env=env, timeout=300)
    su = startup(r.stderr)
    assert r.returncode == 2 and su["stage"] == "load" and su["reason"].startswith("engine: "), r.stderr
    assert su["cap_mib"] == 3400 and su["device_before_load_mib"] is not None and su["device_after_load_mib"] is None
    import shutil
    bad = tmp_path / "model"  # a model directory whose tokenizer does not parse
    bad.mkdir()
    shutil.copy2(ROOT / "models/hf/Qwen2.5-1.5B-Instruct/generation_config.json", bad)
    (bad / "tokenizer.json").write_text("{")
    r = subprocess.run([*PDEATH, str(ROOT / "build/carthage-server"), "--model-dir", str(bad), "--cbin", str(PLAN_CBIN), "--bpts",
                        "--insecure-local", "--port", str(free_port()), "--vram-cap-mib", "3400"], capture_output=True,
                       text=True, env=env, timeout=300)
    su = startup(r.stderr)
    assert r.returncode == 2 and su["stage"] == "tokenizer" and su["reason"].startswith("tokenizer: "), r.stderr
    assert su["cap_mib"] is None and su["device_before_load_mib"] is None, su  # refused before the cap and the GPU


def test_native_server_no_cap_fails_closed(tmp_path):
    """X5: with no --vram-cap-mib, no VRAM_KILL_MB and no hardware profile for this GPU (a copy of the server whose tree
    has none), the server refuses to start before loading, with or without a plan."""
    import shutil
    (tmp_path / "build").mkdir()
    binary = tmp_path / "build/carthage-server"
    shutil.copy2(ROOT / "build/carthage-server", binary)
    for plan in (None, write_plan(tmp_path, "general", preset="general")):
        p, _ = plan_server(plan, binary=binary)
        out, _ = p.communicate(timeout=120)
        su = startup(out)
        assert p.returncode == 2 and su["stage"] == "cap" and "no cap for this GPU" in su["reason"], out
        assert su["cap_mib"] is None and su["device_before_load_mib"] is None, su
    # a profile for this GPU whose cap is 0 is skipped (said), never read as "unenforced"
    prof = json.loads((ROOT / "tools/hardware_profiles/gtx1650_i7-10750H.v2.json").read_text())
    prof["policy"]["vram_cap_bytes"] = 0
    (tmp_path / "tools/hardware_profiles").mkdir(parents=True)
    (tmp_path / "tools/hardware_profiles/zero.v2.json").write_text(json.dumps(prof))
    p, _ = plan_server(None, binary=binary)
    out, _ = p.communicate(timeout=120)
    assert p.returncode == 2 and "no cap for this GPU" in startup(out)["reason"], out
    assert "skipping hardware profile zero.v2.json: vram_cap_bytes not positive" in out, out


def test_native_server_serves_a_plan_and_refuses_a_stale_prediction(tmp_path):
    """X5 plan-to-launch: a budget plan for the live device (tools/serve_plan.py --max-len 1024 --slots auto
    --batch-piece 256) starts the server with its slots, context, LO cache and prefill piece (a flag repeating a planned
    value is accepted), the summary's measured engine allocation is within the plan's margin of the prediction, and a
    request is served; the same plan with a prediction 50 MiB below the engine's real allocation is refused after load
    (the VRAM model no longer mirroring the build); a plan with --prebuild-graphs serves, its measured allocation
    (graphs built at load) within the margin of a prediction that counts them."""
    args = ["--max-len", "1024", "--slots", "auto", "--batch-piece", "256"]
    plan = write_plan(tmp_path, "smooth", args=args)
    slots = json.loads(plan.read_text())["config"]["slots"]
    p, port = plan_server(plan, "--max-len", "1024")
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(240):
            try:
                if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                assert p.poll() is None, p.communicate()[0]
                time.sleep(0.5)
        r = httpx.post(url + "/v1/chat/completions", timeout=600,
                       json={"model": "q7", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4,
                             "temperature": 0, "repetition_penalty": 1})
        assert r.status_code == 200, r.text
    finally:
        p.terminate()
        out, _ = p.communicate(timeout=60)
    su = startup(out)
    assert su["decision"] == "serving" and su["preset"] is None and "hardware_profiles" in su["cap_source"], su
    assert (su["slots"], su["max_len"], su["lo_cache_mb"], su["stream_layers"], su["batch_piece"]) == (slots, 1024, 120, 0, 256)
    assert slots >= 2, su  # 4 on an idle device; fewer beside a CUDA context this process holds
    assert abs(su["engine_measured_mib"] - su["engine_predicted_mib"]) <= su["margin_mib"], su
    assert su["device_after_load_mib"] + su["reserve_mib"] <= su["cap_mib"], su
    p, _ = plan_server(write_plan(tmp_path, "low", args=args, edit=lambda d: d["memory"].update(
        pred_engine_mib=d["memory"]["pred_engine_mib"] - 50)))
    out, _ = p.communicate(timeout=300)
    su = startup(out)
    assert p.returncode == 2 and su["stage"] == "post-load" and "stale plan: the engine allocated" in su["reason"], out
    # a prebuild plan (serve_plan.py --prebuild-graphs): the server builds every draft graph at load and the measured
    # allocation matches the prediction that counts them (without them it would be 16 MiB short: outside the margin)
    plan = write_plan(tmp_path, "pre", args=["--max-len", "1024", "--slots", "2", "--prebuild-graphs"])
    assert json.loads(plan.read_text())["memory"]["graph_mib"] == 16.0
    p, port = plan_server(plan)
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(240):
            try:
                if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                assert p.poll() is None, p.communicate()[0]
                time.sleep(0.5)
    finally:
        p.terminate()
        out, _ = p.communicate(timeout=60)
    su = startup(out)
    assert su["decision"] == "serving" and abs(su["engine_measured_mib"] - su["engine_predicted_mib"]) <= su["margin_mib"], su


def test_native_server_long_context_plan_holds_with_any_sidecar(tmp_path):
    """X5 cap policy: beyond the stored 4,096-row RoPE table the engine uploads only max_len rows of the
    CARTHAGE_ROPE_TABLE sidecar, which tools/vram_model_bpts.py counts - so a long-context plan's prediction holds
    whichever sidecar is given (a 16,384-row one here: uploading every row cost 4 MiB more at 4,608 positions, unseen by
    the model, so the engine allocated 2 MiB MORE than predicted; with max_len rows it allocates 2 MiB less - the same
    with an 8,192-row sidecar, research/x5/results/rope_rows_mem.jsonl: the model is conservative there, never short).
    Planned and served at a 3,600 MiB cap (--vram-cap-mib: this pytest process may hold a CUDA context of its own)."""
    rope = tmp_path / "rope16384.bin"
    r = subprocess.run([sys.executable, str(ROOT / "tools/rope_extend.py"), str(PLAN_CBIN), "16384", str(rope)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    plan = write_plan(tmp_path, "long", args=["--max-len", "4608", "--slots", "1", "--lo-cache-mb", "0", "--cap-mib", "3600"])
    p, port = plan_server(plan, "--vram-cap-mib", "3600", env_extra={"CARTHAGE_ROPE_TABLE": str(rope)})
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(240):
            try:
                if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                assert p.poll() is None, p.communicate()[0]
                time.sleep(0.5)
    finally:
        p.terminate()
        out, _ = p.communicate(timeout=60)
    su = startup(out)
    assert su["decision"] == "serving" and su["max_len"] == 4608, su
    assert -su["margin_mib"] <= su["engine_measured_mib"] - su["engine_predicted_mib"] <= 1.0, su  # never short


def test_native_server_loads_the_model_file_it_checked(tmp_path):
    """X5: with a plan, the engine loads the file whose header was checked (one open file, /proc/self/fd/N), not what
    the --cbin path names later: the path (a symlink) is swapped to another model (the 1.5B dense .cbin, which the BPTS
    engine cannot load) inside a test-only window before the load; the server still serves the planned 7B, and the
    path's current target is never consulted again."""
    link = tmp_path / "model.cbin"
    link.symlink_to(PLAN_CBIN)
    plan = write_plan(tmp_path, "pinned", preset="long-median")
    p, port = plan_server(plan, cbin=link, env_extra={"CARTHAGE_TEST_LOAD_DELAY_MS": "3000"})
    lines = []
    out = p.stdout
    assert out is not None
    try:
        for line in out:  # wait for the window: the plan (and the header) were checked before it opens
            lines.append(line)
            if "TEST load delay" in line:
                break
        swap = tmp_path / "swap.cbin"
        swap.symlink_to(ROOT / "models/cbin/qwen2.5-1.5b-m0.cbin")
        os.replace(swap, link)  # atomic: the path now names another model
        threading.Thread(target=lambda: lines.extend(out), daemon=True).start()
        url = f"http://127.0.0.1:{port}"
        for _ in range(240):
            try:
                if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                assert p.poll() is None, "".join(lines)
                time.sleep(0.5)
        r = httpx.post(url + "/v1/chat/completions", timeout=600,
                       json={"model": "q7", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4,
                             "temperature": 0, "repetition_penalty": 1})
        assert r.status_code == 200, r.text
    finally:
        p.terminate()
        p.wait(timeout=60)
    su = startup("".join(lines))
    assert su["decision"] == "serving" and su["slots"] == 2, su


def test_native_server_draft_graphs_stay_within_the_cap():
    """X5: the draft graphs built while serving (~4 MiB each, up to 2 per slot: research/x5/post_load_growth.py) are kept
    only while the device stays within the server's VRAM cap; past it the chain launches the same kernels itself. With
    6 MiB of room (reserve 0, cap = after-load + 6) the device never goes past the cap, a graph is refused (said once),
    and every answer - greedy single and batched, sampled - equals the unlimited server's."""
    def run(*flags):
        env = {k: v for k, v in os.environ.items() if k not in ("VRAM_KILL_MB", "CARTHAGE_BATCH_PIECE")}
        env.update(CARTHAGE_DRAFT_TAU="0.4", OMP_WAIT_POLICY="ACTIVE", OMP_NUM_THREADS="10")
        port = free_port()
        p = subprocess.Popen([*PDEATH, str(ROOT / "build/carthage-server"), "--model-dir",
                              str(ROOT / "models/hf/Qwen2.5-1.5B-Instruct"), "--cbin", str(PLAN_CBIN), "--bpts",
                              "--bpts-slots", "2", "--max-len", "1024", "--lo-cache-mb", "120", "--insecure-local",
                              "--port", str(port), "--model-id", "q7", "--rate-per-minute", "0", *flags],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        lines, out = [], p.stdout
        assert out is not None
        threading.Thread(target=lambda: lines.extend(out), daemon=True).start()
        url = f"http://127.0.0.1:{port}"
        peak = [0.0]
        stop = []

        def ask(q, n, t=0.0):
            r = httpx.post(url + "/v1/chat/completions", timeout=600,
                           json={"model": "q7", "messages": [{"role": "user", "content": q}], "max_tokens": n,
                                 "temperature": t, "top_p": 0.9, "top_k": 0, "seed": 7, "repetition_penalty": 1})
            assert r.status_code == 200, r.text
            return r.json()["choices"][0]["message"]["content"]

        def sample():
            while not stop:
                q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True).stdout.split()
                peak[0] = max(peak[0], float(q[0]))
                time.sleep(0.1)
        try:
            for _ in range(240):
                try:
                    if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                        break
                except httpx.HTTPError:
                    assert p.poll() is None, "".join(lines)
                    time.sleep(0.5)
            ts = threading.Thread(target=sample, daemon=True)
            ts.start()
            res = [""] * 2

            def go(i):
                res[i] = ask(f"Count from one to {10 * (i + 1)} in words.", 16 * (i + 1))
            th = [threading.Thread(target=go, args=(i,)) for i in range(2)]
            for t in th:
                t.start()
            for t in th:
                t.join()
            answers = res + [ask("Name three rivers in Africa.", 24), ask("Write a haiku about the sea.", 24, 0.7)]
            stop.append(1)
            ts.join()
        finally:
            p.terminate()
            p.wait(timeout=60)
        return answers, startup("".join(lines)), peak[0], "".join(lines)
    ref, su, _, _ = run("--vram-cap-mib", "0")
    cap = int(su["device_after_load_mib"]) + 6
    got, su2, peak, log = run("--vram-cap-mib", str(cap), "--vram-reserve-mib", "0")
    assert su2["decision"] == "serving" and su2["cap_mib"] == cap, su2
    assert got == ref, (got, ref)
    assert peak <= cap, (peak, cap)
    assert "a draft graph would take the device past the" in log, log


def test_native_server_lookup_keeps_greedy_answers(tmp_path):
    """X5: carthage-server --lookup -16 --lookup-ngram 0 (P1, exact prompt-lookup drafts) answers a copy-heavy greedy
    request exactly as without lookup. N5 G387: CARTHAGE_LOOKUP_TRACE writes each lookup request's ids and steps."""
    binary = ROOT / "build/carthage-server"
    model, cbin = ROOT / "models/hf/Qwen2.5-1.5B-Instruct", ROOT / "models/cbin/qwen2.5-1.5b-m0.cbin"
    code = (ROOT / "research/x5/agent_bench.py").read_text()[:1500]
    msgs = [{"role": "user", "content": "Repeat this code exactly, then stop:\n" + code}]

    def ask(flags):
        port = free_port()
        p = subprocess.Popen([*PDEATH, str(binary), "--model-dir", str(model), "--cbin", str(cbin), "--max-len", "2048",
                              "--insecure-local", "--port", str(port), "--model-id", "q", "--rate-per-minute", "0",
                              *flags], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env={**os.environ, "CARTHAGE_LOOKUP_TRACE": str(tmp_path / f"trace{len(passes)}.jsonl")})
        try:
            url = f"http://127.0.0.1:{port}"
            for _ in range(240):
                try:
                    if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(0.5)
            r = httpx.post(url + "/v1/chat/completions", timeout=600,
                           json={"model": "q", "messages": msgs, "max_tokens": 160, "temperature": 0,
                                 "repetition_penalty": 1})
            assert r.status_code == 200, r.text
            passes.append({(int(m[1]), int(m[2])): float(m[3]) for m in re.finditer(
                r'carthage_lookup_passes_total\{drafted="(\d+)",accepted="(\d+)"\} (\S+)',
                httpx.get(url + "/metrics", timeout=5).text)})
            return r.json()["choices"][0]["message"]["content"]
        finally:
            p.terminate()
            p.communicate(timeout=30)

    passes = []
    assert ask(["--lookup", "-16", "--lookup-ngram", "0"]) == ask([])
    # N5 G374: /metrics carries the verify passes by drafted and accepted tokens (none without lookup)
    look, plain = passes
    assert plain == {} and look and all(1 <= d <= 15 and 0 <= a <= d and n > 0 for (d, a), n in look.items())
    # N5 G387: the trace of the lookup server holds the request's token stream and every step: a pass of d drafts is
    # [d + 1, accepted, match length, ms], a plain step [1, 0, 0, ms]; the steps account for every token after the first
    assert not (tmp_path / "trace1.jsonl").exists()
    (req,) = [json.loads(ln) for ln in (tmp_path / "trace0.jsonl").read_text().splitlines()]
    ev = req["events"]
    assert len(req["prompt"]) > 300 and 0 <= sum(a + 1 for _, a, _, _ in ev) - (len(req["out"]) - 1) <= 15
    assert len(req["out"]) > 1  # one event per step: only the last pass may verify tokens the request did not emit
    assert all(ms > 0 and (rows == 1 and (a, m) == (0, 0) or 2 <= rows <= 16 and a < rows and 2 <= m <= 16)
               for rows, a, m, ms in ev)
    got: dict = {}
    for rows, a, _, _ in ev:
        if rows > 1:
            got[(rows - 1, a)] = got.get((rows - 1, a), 0) + 1
    assert got == look


def test_native_server_spec_policy_keeps_greedy_answers(tmp_path):
    """N5 G163: carthage-server --spec-policy picks this GPU's recorded 3B policy (lookup -7:0 + the 0.5B draft at K 3,
    loaded with the model: the post-load admission counts it) and answers chat and completions requests exactly as
    plain greedy; an entry for another GPU gives no speculation; a stale draft identity, a K whose verify pass would
    leave the CUDA graphs (K + 1 > GRAPH_MAX_ROWS) and a draft that is not a regular file are refused before load."""
    binary = ROOT / "build/carthage-server"
    model, cbin = ROOT / "models/hf/Qwen2.5-3B-Instruct", ROOT / "models/cbin/qwen2.5-3b-m0.cbin"
    policy = ROOT / "tools/hardware_profiles/spec_policy.json"
    code = (ROOT / "research/x5/agent_bench.py").read_text()[:1200]
    msgs = [{"role": "user", "content": "Repeat this code exactly, then stop:\n" + code}]

    def run(flags, serve=True, cbin=cbin):
        port = free_port()
        p = subprocess.Popen([*PDEATH, str(binary), "--model-dir", str(model), "--cbin", str(cbin), "--max-len", "2048",
                              "--insecure-local", "--port", str(port), "--model-id", "q", "--rate-per-minute", "0",
                              *flags], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        answers = []
        try:
            url = f"http://127.0.0.1:{port}"
            for _ in range(240):
                if p.poll() is not None:
                    break
                try:
                    if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(0.5)
            if serve:
                r = httpx.post(url + "/v1/chat/completions", timeout=600,
                               json={"model": "q", "messages": msgs, "max_tokens": 128, "temperature": 0,
                                     "repetition_penalty": 1})
                assert r.status_code == 200, r.text
                answers.append(r.json()["choices"][0]["message"]["content"])
                r = httpx.post(url + "/v1/completions", timeout=600,
                               json={"model": "q", "prompt": "def fib(n):\n", "max_tokens": 96, "temperature": 0,
                                     "repetition_penalty": 1})
                assert r.status_code == 200, r.text
                answers.append(r.json()["choices"][0]["text"])
        finally:
            if p.poll() is None:
                p.terminate()
            out = p.communicate(timeout=60)[0]
        # N5 G398: a stopped server reports the KV's layout and its growths (none in the fixed layout)
        down = [ln for ln in out.splitlines() if ln.startswith("carthage-server: shutdown {")]
        assert len(down) == 1 if serve else len(down) <= 1, out[-2000:]  # a refused server never serves
        if down:
            kv = json.loads(down[0].split("shutdown ", 1)[1])
            assert (kv["kv_mode"], kv["kv_cap"], kv["kv_growths"], kv["kv_shrinks"]) == ("fixed", 2048, 0, 0), kv
        return answers, startup(out), p.returncode

    plain, su, _ = run([])
    assert su["lookup"] is None and su["draft"] is None and su["spec_policy"] is None, su
    # N5 G271 / G341: the default (reuse 64 + warm 200 ms); this binary has no 64-row validation record, so 512 (G337)
    assert su["reuse"] in ("align64", "align512") and su["warm"] is True and su["warm_delay_ms"] == 200, su
    assert su["expert_cache_blocks"] in (0, None), su  # N5 G360: a dense model has no expert cache (None: no cap)
    assert su["kv_mode"] == "fixed" and su["kv_cap"] == 2048, su  # N5 G380 b: the elastic KV is the MoE cache's
    got, su, _ = run(["--spec-policy", str(policy)])
    assert got == plain
    assert su["decision"] == "serving" and su["lookup"] == [-7, 0] and su["draft_k"] == 3, su
    assert su["draft"].endswith("/qwen2.5-0.5b-rtn-w4g64.cbin") and "queue 35b" in su["spec_policy"], su
    v = json.loads(policy.read_text())
    other = tmp_path / "other.json"
    other.write_text(json.dumps({**v, "policies": [{**e, "gpu": {**e["gpu"], "name": "another GPU"}} for e in v["policies"]]}))
    _, su, _ = run(["--spec-policy", str(other)], serve=False)
    assert su["lookup"] is None and su["draft_k"] == 0 and su["spec_policy"].startswith("no entry for"), su
    stale = tmp_path / "stale.json"
    stale.write_text(json.dumps({**v, "policies": [{**e, "draft": e["draft"] and {**e["draft"], "bytes": 1}}
                                                   for e in v["policies"]]}))
    _, su, rc = run(["--spec-policy", str(stale)], serve=False)
    assert rc == 2 and su["decision"] == "refused" and su["stage"] == "plan" and "stale entry" in su["reason"], su
    m = re.search(r"GRAPH_MAX_ROWS\s*=\s*(\d+)", (ROOT / "native/engine_internal.h").read_text())
    assert m, "GRAPH_MAX_ROWS not found in native/engine_internal.h"
    gmax = int(m[1])
    for k in (gmax, -gmax):  # Codex G163 round 2: a K + 1 > GRAPH_MAX_ROWS pass would run eager
        wide = tmp_path / f"wide{k}.json"
        wide.write_text(json.dumps({**v, "policies": [{**e, "lookup": {**e["lookup"], "k": k}} for e in v["policies"]]}))
        _, su, rc = run(["--spec-policy", str(wide)], serve=False)
        assert rc == 2 and su["stage"] == "plan" and "lookup out of range" in su["reason"], su
    wide = tmp_path / "wide_draft.json"
    wide.write_text(json.dumps({**v, "policies": [{**e, "draft": e["draft"] and {**e["draft"], "k": gmax}}
                                                  for e in v["policies"]]}))
    _, su, rc = run(["--spec-policy", str(wide)], serve=False)
    assert rc == 2 and su["stage"] == "plan" and "draft: a plain file name" in su["reason"], su
    side = tmp_path / "side"  # a FIFO named as the draft: refused, not a startup blocked in open()
    side.mkdir()
    (side / cbin.name).symlink_to(cbin.resolve())
    os.mkfifo(side / "qwen2.5-0.5b-rtn-w4g64.cbin")
    _, su, rc = run(["--spec-policy", str(policy)], serve=False, cbin=side / cbin.name)
    assert rc == 2 and su["stage"] == "plan" and "not a regular file" in su["reason"], su
