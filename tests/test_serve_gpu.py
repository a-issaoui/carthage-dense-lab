"""ROADMAP P1 end to end on the GPU: tools/serve.py on a real artifact; a greedy chat request returns exactly the text of
the engine's own greedy stream for the same prompt ids, streamed and not. Needs the GPU (run under the measuring lock)."""
import json
import os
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


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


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
    p = subprocess.Popen([sys.executable, str(ROOT / "tools/serve.py"), "--model-dir", str(MODEL), "--cbin", str(CBIN),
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
    p = subprocess.Popen([str(binary), "--model-dir", str(MODEL), "--cbin", str(CBIN), "--max-len", "1024",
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
        p = subprocess.Popen([str(binary), "--model-dir", str(model), "--cbin", str(cbin), "--max-len", "1024",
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
    plain, plain_rows = chat(["--reuse", "64"])
    off, off_rows = chat([])
    tight, tight_rows = chat(["--reuse", "64", "--warm"], pace=0)  # back-to-back turns: the delay skips every warm
    assert warm == plain == off == tight
    assert tight_rows == plain_rows, (tight_rows, plain_rows)
    assert off_rows is None and warm_rows is not None and plain_rows is not None and warm_rows > plain_rows, \
        (warm_rows, plain_rows)


def test_native_server_7b_reuse_and_warm_keep_greedy_answers():
    """X5 Track L 1 + 2: build/carthage-server --bpts serves the 7B engine; a 3-turn greedy chat with --reuse --warm
    (whole 256-row chunks, the history re-prefilled while idle) answers exactly as without reuse and reuses more prompt
    rows than --reuse alone; a request the 7B engine cannot serve exactly (top_k) is refused, not approximated."""
    binary, cbin = ROOT / "build/carthage-server", ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin"
    model = ROOT / "models/hf/Qwen2.5-1.5B-Instruct"  # the Qwen2.5 tokenizer and chat template (shared by the 7B)
    assert binary.exists() and cbin.exists()
    turns = ["Name three rivers in Africa.", "Which is the longest?", "Give one fact about it."]

    def chat(flags):
        port = free_port()
        env = dict(os.environ, CARTHAGE_DRAFT_TAU="0.4", OMP_WAIT_POLICY="ACTIVE", OMP_NUM_THREADS="10", VRAM_KILL_MB="3600")
        p = subprocess.Popen([str(binary), "--model-dir", str(model), "--cbin", str(cbin), "--bpts", "--max-len", "2048",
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
    plain, plain_rows, _ = chat(["--reuse", "512"])
    cr1, cr1_rows, _ = chat(["--reuse", "64", "--warm"])  # X5 CR1: class-preserving reuse
    off, off_rows, _ = chat([])
    assert warm == plain == cr1 == off
    assert off_rows is None and warm_rows is not None and plain_rows is not None and warm_rows > plain_rows, \
        (warm_rows, plain_rows)
    assert cr1_rows is not None and cr1_rows > warm_rows, (cr1_rows, warm_rows)
    assert refused >= 400


def test_native_server_7b_batched_requests_equal_single_slot():
    """X5 P3: carthage-server --bpts --bpts-slots 3 serves 4 concurrent greedy chats (one queues) in shared verification
    rounds; every answer equals the 1-slot server's answer to the same request served alone."""
    binary, cbin = ROOT / "build/carthage-server", ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin"
    model = ROOT / "models/hf/Qwen2.5-1.5B-Instruct"  # the Qwen2.5 tokenizer and chat template (shared by the 7B)
    assert binary.exists() and cbin.exists()
    asks = ["Name three rivers in Africa.", "Write a Python function that reverses a string.",
            "What is 17 times 23? Answer with the number.", "Give two synonyms of quick."]

    def serve(flags, concurrent):
        port = free_port()
        env = dict(os.environ, CARTHAGE_DRAFT_TAU="0.4", OMP_WAIT_POLICY="ACTIVE", OMP_NUM_THREADS="10", VRAM_KILL_MB="3600")
        p = subprocess.Popen([str(binary), "--model-dir", str(model), "--cbin", str(cbin), "--bpts", "--max-len", "1024",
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
    the server's own after-load line: a cap 5 MiB below that + reserve refuses, 5 MiB above serves; 7B 4 x 1024 slots
    at LO 240 (~3,500 MiB on an idle GPU) is refused at the 3,400 MiB comparison cap."""
    import re
    binary, cbin = ROOT / "build/carthage-server", ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin"
    model = ROOT / "models/hf/Qwen2.5-1.5B-Instruct"
    env = dict(os.environ, CARTHAGE_DRAFT_TAU="0.4", OMP_WAIT_POLICY="ACTIVE", OMP_NUM_THREADS="10")
    env.pop("VRAM_KILL_MB", None)

    def start(lo, cap=None):
        port = free_port()
        args = [str(binary), "--model-dir", str(model), "--cbin", str(cbin), "--bpts", "--max-len", "1024",
                "--bpts-slots", "4", "--lo-cache-mb", str(lo), "--insecure-local", "--port", str(port), "--model-id", "q7",
                "--rate-per-minute", "0"] + (["--vram-cap-mib", str(cap)] if cap is not None else [])
        p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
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
    assert p.returncode == 2 and "VRAM admission refused" in out, out
    out = serve_one(*start(120, 0))  # --vram-cap-mib 0: not enforced, the after-load line names the memory in use
    m = re.search(r"VRAM after load (\d+) MiB in use on the device \+ (\d+) MiB runtime reserve; cap none", out)
    assert m, out
    need = int(m.group(1)) + int(m.group(2))
    p, _ = start(120, need - 5)
    out, _ = p.communicate(timeout=300)
    assert p.returncode == 2 and "VRAM admission refused" in out, out
    out = serve_one(*start(120, need + 5))
    assert f"cap {need + 5} MiB" in out, out
    p, _ = start(240)  # no flag, no VRAM_KILL_MB: the cap of this GPU's hardware profile (enforced by default)
    out, _ = p.communicate(timeout=300)
    assert "hardware_profiles" in out and p.returncode == 2 and "VRAM admission refused" in out, out


def test_native_server_lookup_keeps_greedy_answers():
    """X5: carthage-server --lookup -16 --lookup-ngram 0 (P1, exact prompt-lookup drafts) answers a copy-heavy greedy
    request exactly as without lookup."""
    binary = ROOT / "build/carthage-server"
    model, cbin = ROOT / "models/hf/Qwen2.5-1.5B-Instruct", ROOT / "models/cbin/qwen2.5-1.5b-m0.cbin"
    code = (ROOT / "research/x5/agent_bench.py").read_text()[:1500]
    msgs = [{"role": "user", "content": "Repeat this code exactly, then stop:\n" + code}]

    def ask(flags):
        port = free_port()
        p = subprocess.Popen([str(binary), "--model-dir", str(model), "--cbin", str(cbin), "--max-len", "2048",
                              "--insecure-local", "--port", str(port), "--model-id", "q", "--rate-per-minute", "0",
                              *flags], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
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
            return r.json()["choices"][0]["message"]["content"]
        finally:
            p.terminate()
            p.communicate(timeout=30)

    assert ask(["--lookup", "-16", "--lookup-ngram", "0"]) == ask([])
