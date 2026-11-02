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
    the server's own startup summary: a cap 5 MiB below after-load + reserve refuses, 5 MiB above serves; 7B 4 x 1024
    slots at LO 240 (~3,500 MiB on an idle GPU) is refused at the 3,400 MiB comparison cap."""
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
    su = startup(out)
    assert p.returncode == 2 and su["stage"] == "post-load" and "VRAM admission refused" in su["reason"], out
    su = startup(serve_one(*start(120, 0)))  # --vram-cap-mib 0: not enforced, the summary names the memory in use
    assert su["decision"] == "serving" and su["cap_mib"] == 0 and "not enforced" in su["cap_source"], su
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


PLAN_CBIN = ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin"


def plan_server(plan, *flags, env_extra=None, binary=None, cbin=None):
    """carthage-server on the 7B with --plan PLAN (no VRAM_KILL_MB: the cap comes from the hardware profile)."""
    env = {k: v for k, v in os.environ.items() if k not in ("VRAM_KILL_MB", "CARTHAGE_BATCH_PIECE")}
    env.update(CARTHAGE_DRAFT_TAU="0.4", OMP_WAIT_POLICY="ACTIVE", OMP_NUM_THREADS="10", **(env_extra or {}))
    port = free_port()
    args = [str(binary or ROOT / "build/carthage-server"), "--model-dir", str(ROOT / "models/hf/Qwen2.5-1.5B-Instruct"),
            "--cbin", str(cbin or PLAN_CBIN), "--bpts", "--insecure-local", "--port", str(port), "--model-id", "q7",
            "--rate-per-minute", "0"] + (["--plan", str(plan)] if plan else []) + list(flags)
    return subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env), port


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
    """X5 plan-to-launch: a plan made for another model header, GPU or cap, a flag or CARTHAGE_BATCH_PIECE that
    contradicts it, an unenforced cap, a malformed file, or a plan the live device no longer fits is refused before the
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
    r = subprocess.run([str(ROOT / "build/carthage-server"), "--model-dir", str(ROOT / "models/hf/Qwen2.5-1.5B-Instruct"),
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
    r = subprocess.run([str(ROOT / "build/carthage-server"), "--model-dir", str(bad), "--cbin", str(PLAN_CBIN), "--bpts",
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
    (the VRAM model no longer mirroring the build)."""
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


def test_native_server_vram_taken_after_startup_fails_requests_explicitly(tmp_path):
    """X5: another process takes all free device memory after the server started, before its first request (no CUDA
    graph built yet: research/x5/vram_pressure.py, 1-5 of 10 requests then fail; how many varies). Every request
    returns either a fresh unpressured server's answer or the generic 500 with the engine's reason on stderr only -
    never another answer - the server stays up, and after the release every answer is that reference again."""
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
    p, url, lines = start()
    try:
        hog = subprocess.Popen([str(hog_bin), "0"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert hog.stdout is not None and hog.stdin is not None
        held = hog.stdout.readline()
        assert held.startswith("HELD"), held
        try:
            under = ask_all(url)
        finally:
            hog.stdin.close()
            hog.wait(timeout=60)
        assert p.poll() is None, "".join(lines)
        after = ask_all(url)
    finally:
        p.terminate()
        p.wait(timeout=60)
    assert after == ref, (after, ref)
    generic = {"error": {"message": "internal server error", "type": "server_error", "param": None, "code": None}}
    for (s, got), (_, want) in zip(under, ref, strict=True):
        assert (s == 200 and got == want) or (s == 500 and got == generic), (s, got, want)
    failed = sum(s == 500 for s, _ in under)
    reasons = [ln for ln in lines if ln.startswith("carthage-server: request failed in the engine: ")]
    assert len(reasons) == failed, (failed, reasons)


def test_native_server_vram_taken_during_a_request(tmp_path):
    """X5: another process takes all free device memory while streamed request A decodes (at its first token, on a
    cold server); B then joins A's rounds (batch size 2: a draft graph not built yet - instantiating it fails for lack
    of memory, and the engine drafts without it: research/x5/vram_pressure_active.py, 0 failures in 6 runs; before
    the fallback 4 / 6 runs had failures). Each stream ends with a finish_reason and a fresh unpressured server's text, or with the
    generic "generation failed" event over a prefix of it (one logged reason each); the server stays up; after the
    release both answers are exact."""
    hog_bin = tmp_path / "vram_hog"
    subprocess.run(["nvcc", "-O2", "-o", str(hog_bin), str(ROOT / "research/x5/vram_hog.cu")], check=True,
                   capture_output=True)
    plan = write_plan(tmp_path, "inflight", args=["--max-len", "1024", "--slots", "2"])
    msgs = {"A": "Write a short story about a lighthouse keeper.", "B": "Describe how a bicycle gear works."}
    generic = {"error": {"message": "generation failed", "type": "server_error", "param": None, "code": None}}

    def stream(url, q, n, on_first=None):
        res = {"text": "", "finish": None, "error": None}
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
                        if on_first:
                            on_first()
                            on_first = None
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

    def pair(url, on_first=None, held=None):
        res, a_done = {}, threading.Event()

        def b():
            if held:
                held.wait(timeout=60)
            res["a_done_when_b_started"] = a_done.is_set()  # B must join A's rounds, not run after A
            res["B"] = stream(url, msgs["B"], 64)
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
    p, url, lines = start()
    hold = threading.Event()
    hogs = []

    def take():
        h = subprocess.Popen([str(hog_bin), "0"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert h.stdout is not None
        hogs.append((h, h.stdout.readline()))
        hold.set()
    try:
        under = pair(url, on_first=lambda: threading.Thread(target=take, daemon=True).start(), held=hold)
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
