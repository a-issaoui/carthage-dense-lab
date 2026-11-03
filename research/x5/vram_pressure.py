"""X5 runtime VRAM pressure: another process takes all free device memory AFTER carthage-server started (build/
vram_hog, research/x5/vram_hog.cu). Every request of a fixed set must then either return the reference answer or fail
explicitly - never a different answer with 200 (silent corruption) - and after the memory is released the server must
answer exactly again (or have stopped with a stated reason).

  python3 tools/measuring_lock.py run -- python3 research/x5/vram_pressure.py OUT.jsonl
Server: the general plan for the live device (tools/serve_plan.py --max-len 1024 --slots 4), --reuse 64, greedy.
Variants: cold (memory taken before the first request: no CUDA graph built yet) and warm (after one pass of the set).
Phases per variant: [warm], pressure, released, again. Reference: a separate fresh server, no pressure.
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CBIN = ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin"
MODEL = ROOT / "models/hf/Qwen2.5-1.5B-Instruct"
DOC = (ROOT / "docs/ROADMAP.md").read_text()[4000:5600]
A = [{"role": "user", "content": "Name three rivers in Africa."}]


def request_set(first_answer):
    """(label, [messages per concurrent request], max_tokens): single, 4 concurrent, a long prompt, a reuse follow-up
    (the reference first answer, so every phase sends the same text), 3 concurrent (another batch size)."""
    follow = A + [{"role": "assistant", "content": first_answer}, {"role": "user", "content": "And three in Asia?"}]
    return [("single", [A], 48),
            ("batch4", [[{"role": "user", "content": f"Give one fact about the number {n}."}] for n in (7, 12, 31, 64)], 40),
            ("long", [[{"role": "user", "content": DOC + "\nSummarise the text above in one sentence."}]], 32),
            ("followup", [follow], 40),
            ("batch3", [[{"role": "user", "content": f"Name a city starting with {c}."}] for c in "BKT"], 24)]


def ask(url, messages, max_tokens):
    body = json.dumps({"model": "m", "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                       "repetition_penalty": 1}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.loads(r.read())["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:300]
    except Exception as e:  # noqa: BLE001 - a hang / reset is a result here
        return -1, repr(e)[:300]


def run_set(url, first_answer):
    out = []
    for label, msgs, n in request_set(first_answer):
        res: list = [None] * len(msgs)

        def go(i, m=msgs, res=res, n=n):
            res[i] = ask(url, m[i], n)
        th = [threading.Thread(target=go, args=(i,)) for i in range(len(msgs))]
        for t in th:
            t.start()
        for t in th:
            t.join()
        out += [(f"{label}[{i}]", s, txt) for i, (s, txt) in enumerate(res)]
    return out


def server(plan):
    env = {k: v for k, v in os.environ.items() if k not in ("VRAM_KILL_MB", "CARTHAGE_BATCH_PIECE")}
    env.update(CARTHAGE_DRAFT_TAU="0.4", OMP_WAIT_POLICY="ACTIVE", OMP_NUM_THREADS="10")
    port = 18800 + os.getpid() % 100
    log = open(plan.with_suffix(".server.log"), "a")
    p = subprocess.Popen(["setpriv", "--pdeathsig", "TERM", str(ROOT / "build/carthage-server"), "--model-dir", str(MODEL),
                          "--cbin", str(CBIN), "--bpts",
                          "--reuse", "64", "--plan", str(plan), "--insecure-local", "--port", str(port), "--model-id", "m",
                          "--rate-per-minute", "0", "--max-queue", "64"], stdout=log, stderr=subprocess.STDOUT, env=env)
    url = f"http://127.0.0.1:{port}"
    for _ in range(600):
        try:
            with urllib.request.urlopen(url + "/healthz", timeout=1):
                return p, url
        except Exception:  # noqa: BLE001
            if p.poll() is not None:
                raise SystemExit(f"server exited {p.returncode}: see {log.name}") from None
            time.sleep(0.5)
    raise SystemExit("server not ready")


def hog():
    h = subprocess.Popen([str(ROOT / "build/vram_hog"), "0"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert h.stdout is not None
    line = h.stdout.readline().strip()
    if not line.startswith("HELD"):
        raise SystemExit(f"vram_hog did not take the memory (rc {h.wait()})")
    return h, line


def classify(got, ref):
    rows = []
    for (lab, s, txt), (_, _, want) in zip(got, ref, strict=True):
        kind = "exact" if s == 200 and txt == want else ("MISMATCH" if s == 200 else "error")
        rows.append({"req": lab, "status": s, "kind": kind, "text": txt[:200]})
    return rows


def main():
    out = Path(sys.argv[1])
    plan = out.with_suffix(".plan.json")
    subprocess.run([sys.executable, str(ROOT / "tools/serve_plan.py"), "--cbin", str(CBIN), "--max-len", "1024",
                    "--slots", "4", "-o", str(plan)], check=True,
                   env={k: v for k, v in os.environ.items() if k != "VRAM_KILL_MB"})
    rec = open(out, "a")
    bad = []

    def emit(variant, phase, rows, alive, extra=None):
        d = {"variant": variant, "phase": phase, "alive": alive, "counts": {k: sum(r["kind"] == k for r in rows)
                                                                             for k in ("exact", "error", "MISMATCH")},
             "rows": rows, **(extra or {})}
        if not alive or d["counts"]["MISMATCH"] or (phase != "pressure" and d["counts"]["error"]) or \
                any(r["kind"] == "error" and (r["status"] != 500 or "internal server error" not in r["text"]) for r in rows):
            bad.append(f"{variant} {phase}: alive {alive}, {d['counts']}")
        rec.write(json.dumps(d) + "\n")
        rec.flush()
        print(variant, phase, "alive" if alive else "DEAD", d["counts"], (extra or {}).get("hog", ""), flush=True)
        for r in rows:
            if r["kind"] != "exact":
                print("   ", r["req"], r["status"], r["kind"], r["text"][:160], flush=True)

    p, url = server(plan)  # reference: fresh server, no pressure
    first = ask(url, A, 48)[1]
    ref = run_set(url, first)
    p.terminate()
    p.communicate(timeout=60)
    emit("reference", "fresh", classify(ref, ref), True)
    for variant in ("cold", "warm"):
        for attempt in range(3):  # the pressure phase counts only if the hog outlived it (the VRAM watchdog kills it
            p, url = server(plan)  # above 3,600 MiB); else retried on a fresh server
            if variant == "warm":
                emit(variant, "warm", classify(run_set(url, first), ref), p.poll() is None)
            h, held = hog()
            t0 = time.perf_counter()
            rows = classify(run_set(url, first), ref)
            if h.poll() is None:
                break
            rec.write(json.dumps({"variant": variant, "attempt": attempt, "invalid": "the hog died during the pressure "
                                  f"phase (rc {h.returncode}) after {time.perf_counter() - t0:.1f} s"}) + "\n")
            print(variant, "attempt", attempt, "INVALID: the hog died during the pressure phase", flush=True)
            p.terminate()
            p.communicate(timeout=60)
        else:
            bad.append(f"{variant}: the hog never outlived the pressure phase in 3 attempts")
            continue
        emit(variant, "pressure", rows, p.poll() is None, {"hog": held, "attempt": attempt})
        assert h.stdin is not None
        h.stdin.close()
        h.wait(timeout=60)
        for phase in ("released", "again"):
            alive = p.poll() is None
            rows = classify(run_set(url, first), ref) if alive else []
            emit(variant, phase, rows, p.poll() is None)
        p.terminate()
        p.communicate(timeout=60)
    if bad:  # a mismatch, a dead server, a non-500 / non-generic failure, or any failure outside the pressure phase
        raise SystemExit("VIOLATIONS: " + "; ".join(bad))


if __name__ == "__main__":
    main()
