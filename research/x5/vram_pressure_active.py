"""X5 runtime VRAM pressure DURING an active request (follows research/x5/vram_pressure.py, which took the memory between
requests). A cold server (no CUDA graph built yet) runs streamed greedy request A; another process (build/vram_hog) takes
all free device memory while A is in flight - at A's first token ("decode") or 0.3 s after A was sent while its long
prompt prefills ("prefill") - then B and C join A's decode rounds (batch sizes 2, 3: graphs not built yet) and a long
prompt L joins (a prefill beside decoding), all under pressure. After every stream ends the memory is released and the
same set runs again (recovery). Reference: the same set on a fresh unpressured server.

Per request: it ends either with a finish_reason and exactly the reference text, or with the generic "generation failed"
error event (or the generic 500 before streaming) - and every text it received is a prefix of the reference; one
"request failed in the engine" stderr line per failure; the server stays up; recovery is exact. Exit 1 on any violation.

  python3 tools/measuring_lock.py run -- python3 research/x5/vram_pressure_active.py OUT.jsonl [RUNS=3]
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
DOC = (ROOT / "docs/ROADMAP.md").read_text()
GENERIC = {"error": {"message": "generation failed", "type": "server_error", "param": None, "code": None}}
GENERIC_500 = {"error": {"message": "internal server error", "type": "server_error", "param": None, "code": None}}


def workload(variant):
    """(name, messages, max_tokens): A first (long answer, or a long prompt for the prefill variant), then B, C, L."""
    a = ("Write a short story about a lighthouse keeper." if variant == "decode"
         else DOC[6000:8400] + "\nWrite a short story inspired by the text above.")
    return [("A", [{"role": "user", "content": a}], 160),
            ("B", [{"role": "user", "content": "List five prime numbers and explain why each is prime."}], 96),
            ("C", [{"role": "user", "content": "Describe how a bicycle gear works."}], 96),
            ("L", [{"role": "user", "content": DOC[2000:3800] + "\nSummarise the text above in one sentence."}], 32)]


def stream(url, messages, max_tokens, on_token=None):
    """{'status', 'text', 'finish', 'error'}: the streamed text, its finish_reason, an error event's body."""
    body = json.dumps({"model": "m", "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                       "repetition_penalty": 1, "stream": True}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    res = {"status": None, "text": "", "finish": None, "error": None, "tokens": 0, "t_first": None, "t_second": None,
           "t_end": None}
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            res["status"] = r.status
            for raw in r:
                line = raw.strip()
                if not line.startswith(b"data:") or line == b"data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if "error" in d:
                    res["error"] = d
                    continue
                for ch in d.get("choices") or []:
                    c = (ch.get("delta") or {}).get("content")
                    if c:
                        res["text"] += c
                        res["tokens"] += 1
                        if res["t_first"] is None:
                            res["t_first"] = time.perf_counter()
                        elif res["t_second"] is None:
                            res["t_second"] = time.perf_counter()
                        if on_token:
                            on_token(res["tokens"])
                    if ch.get("finish_reason"):
                        res["finish"] = ch["finish_reason"]
    except urllib.error.HTTPError as e:
        res["status"], res["error"] = e.code, json.loads(e.read() or b"null")
    except Exception as e:  # noqa: BLE001 - a reset / hang is a result here
        res["status"], res["error"] = -1, repr(e)[:300]
    res["t_end"] = time.perf_counter()
    return res


def server(log_path):
    env = {k: v for k, v in os.environ.items() if k not in ("VRAM_KILL_MB", "CARTHAGE_BATCH_PIECE")}
    env.update(CARTHAGE_DRAFT_TAU="0.4", OMP_WAIT_POLICY="ACTIVE", OMP_NUM_THREADS="10")
    port = 18900 + os.getpid() % 100
    lines = []
    p = subprocess.Popen(["setpriv", "--pdeathsig", "TERM", str(ROOT / "build/carthage-server"), "--model-dir", str(MODEL),
                          "--cbin", str(CBIN), "--bpts",
                          "--reuse", "64", "--plan", str(PLAN), "--insecure-local", "--port", str(port), "--model-id", "m",
                          "--rate-per-minute", "0", "--max-queue", "64"], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, env=env)
    out = p.stdout
    assert out is not None
    log = open(log_path, "a")

    def drain():
        for ln in out:
            lines.append(ln)
            log.write(ln)
            log.flush()
    threading.Thread(target=drain, daemon=True).start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(600):
        try:
            with urllib.request.urlopen(url + "/healthz", timeout=1):
                return p, url, lines
        except Exception:  # noqa: BLE001
            if p.poll() is not None:
                raise SystemExit(f"server exited {p.returncode}: see {log_path}") from None
            time.sleep(0.5)
    raise SystemExit("server not ready")


class Hog:
    def __init__(self):
        self.p, self.held, self.t, self.t_held, self.line = None, threading.Event(), None, None, None
        self.t_died, self.stopping = None, False  # t_died: when the hog exited before stop() (the VRAM watchdog)

    def start(self):
        self.t = time.perf_counter()
        self.p = subprocess.Popen([str(ROOT / "build/vram_hog"), "0"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True)
        assert self.p.stdout is not None
        self.line = self.p.stdout.readline().strip()
        if not self.line.startswith("HELD"):
            raise SystemExit(f"vram_hog did not take the memory (rc {self.p.wait()})")
        self.t_held = time.perf_counter()
        self.held.set()

        def watch(h=self.p):
            h.wait()
            if not self.stopping:
                self.t_died = time.perf_counter()
        threading.Thread(target=watch, daemon=True).start()

    def stop(self):
        self.stopping = True
        if self.p and self.p.stdin:
            self.p.stdin.close()
            self.p.wait(timeout=60)


def run(url, variant, hog=None):
    """The set: A, then (under pressure, if hog) B and C join A's decode at A tokens 10 / 30, L at 50 (or when A ends)."""
    wl = workload(variant)
    res = {}
    a_tokens = [0]
    a_done = threading.Event()
    gates = {"B": 10, "C": 30, "L": 50}
    started = {}

    def on_a(n):
        a_tokens[0] = n
        if hog and n == 1 and variant == "decode":
            threading.Thread(target=hog.start, daemon=True).start()

    def go(name, msgs, n):
        if name != "A":
            while a_tokens[0] < gates[name] and not a_done.is_set():
                time.sleep(0.01)
            if hog:
                hog.held.wait(timeout=60)
        started[name] = (time.perf_counter(), a_tokens[0])
        res[name] = stream(url, msgs, n, on_a if name == "A" else None)
        if name == "A":
            a_done.set()
    t0 = time.perf_counter()
    th = [threading.Thread(target=go, args=w) for w in wl]
    th[0].start()
    if hog and variant == "prefill":  # while A's long prompt prefills (its first token comes later: checked below)
        time.sleep(0.3)
        hog.start()
    for t in th[1:]:
        t.start()
    for t in th:
        t.join()
    info = {k: {"after_s": round(v[0] - t0, 3), "a_tokens": v[1]} for k, v in started.items()}
    if hog and hog.t is not None and hog.t_held is not None:
        info["hog_started_s"], info["hog_held_s"] = round(hog.t - t0, 3), round(hog.t_held - t0, 3)
    if res["A"]["t_first"] is not None:
        info["a_first_token_s"] = round(res["A"]["t_first"] - t0, 3)
    if hog:  # pressure coverage per request: the watchdog may end the hog early (it kills it above 3,600 MiB)
        died = hog.t_died
        info["hog_died_early_s"] = None if died is None else round(died - t0, 3)
        for r in res.values():
            second = r["t_second"] or r["t_end"]
            r["pressure"] = ("whole" if died is None or died > r["t_end"] else
                             "join" if second is not None and died > second else "none")
    return res, info


def check(res, ref, pressured):
    """Per request: exact / failed (explicit, prefix of the reference) / VIOLATION."""
    rows = []
    for name, want in ref.items():
        r = res[name]
        for t in ("t_first", "t_second", "t_end"):
            r.pop(t, None)
        prefix = want["text"].startswith(r["text"])
        if r["error"] is None and r["status"] == 200 and r["finish"] and r["text"] == want["text"]:
            kind = "exact"
        elif pressured and prefix and r["finish"] is None and r["error"] in (GENERIC, GENERIC_500):
            kind = "failed"
        else:
            kind = "VIOLATION"
        rows.append({"req": name, "kind": kind, "pressure": r.get("pressure"), "status": r["status"],
                     "tokens": r["tokens"], "finish": r["finish"],
                     "error": r["error"], "prefix_of_ref": prefix, "text": r["text"][:120]})
    return rows


PLAN = Path()


def pressured_run(variant, i, attempt, refs, log_path, rec, bad, last):
    """One run on a fresh server; False when the pressure ended before B, C and L joined (retry it)."""
    p, url, lines = server(log_path)
    hog = Hog()
    try:
        try:
            res, info = run(url, variant, hog)
        finally:
            hog.stop()
        info["attempt"] = attempt
        if not all(res[k].get("pressure") in ("join", "whole") for k in ("B", "C", "L")):
            rec.write(json.dumps({"variant": variant, "run": i, "attempt": attempt,
                                  "invalid": "pressure ended before the joins (watchdog)", "timing": info}) + "\n")
            print(variant, i, "attempt", attempt, "INVALID (pressure ended early):", info, flush=True)
            if last:
                bad.append(f"{variant} run {i}: pressure ended before the joins in 3 attempts")
            return last
        under = check(res, refs[variant], True)
        time.sleep(1)
        alive = p.poll() is None
        again = check(run(url, variant)[0], refs[variant], False) if alive else []
        reasons = [ln.strip() for ln in lines if ln.startswith("carthage-server: request failed in the engine: ")]
        failed = sum(r["kind"] == "failed" for r in under)
        if variant == "prefill" and not (info.get("hog_held_s", 1e9) < info.get("a_first_token_s", 0)):
            bad.append(f"prefill run {i}: the memory was not held before A's first token ({info})")
        ok = (alive and hog.held.is_set() and bool(hog.line and hog.line.startswith("HELD"))
              and len(reasons) == failed and all(r["kind"] != "VIOLATION" for r in under)
              and all(r["kind"] == "exact" for r in again))
        if not ok:
            bad.append(f"{variant} run {i}")
        rec.write(json.dumps({"variant": variant, "run": i, "alive": alive, "hog": hog.line, "timing": info,
                              "under": under, "recovery": again, "reasons": reasons, "ok": ok}) + "\n")
        rec.flush()
        print(variant, i, "alive" if alive else "DEAD", "under:", {k: sum(r["kind"] == k for r in under)
              for k in ("exact", "failed", "VIOLATION")}, "pressure:", {r["req"]: r["pressure"] for r in under},
              "recovery exact:", sum(r["kind"] == "exact" for r in again), "/", len(again), "reasons:", len(reasons),
              "hog died early at:", info.get("hog_died_early_s"), flush=True)
        for r in under:
            if r["kind"] != "exact":
                print("   ", r["req"], r["kind"], r["status"], "tokens", r["tokens"], r["error"], flush=True)
        for ln in reasons:
            print("    reason:", ln[47:200], flush=True)
        return True
    finally:
        p.terminate()
        p.wait(timeout=60)


def main():
    global PLAN
    out = Path(sys.argv[1])
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    PLAN = out.with_suffix(".plan.json")
    subprocess.run([sys.executable, str(ROOT / "tools/serve_plan.py"), "--cbin", str(CBIN), "--max-len", "1024",
                    "--slots", "4", "-o", str(PLAN)], check=True,
                   env={k: v for k, v in os.environ.items() if k != "VRAM_KILL_MB"})
    log_path = out.with_suffix(".server.log")
    rec = open(out, "a")
    bad = []
    refs = {}
    for variant in ("decode", "prefill"):
        p, url, _ = server(log_path)
        refs[variant], _ = run(url, variant)
        p.terminate()
        p.wait(timeout=60)
        rows = check(refs[variant], refs[variant], False)
        if any(not r["finish"] for r in refs[variant].values()):
            bad.append(f"reference {variant} incomplete")
        rec.write(json.dumps({"variant": variant, "phase": "reference", "rows": rows}) + "\n")
    for variant in ("decode", "prefill"):
        for i in range(runs):
            for attempt in range(3):  # a run counts only if B, C and L joined under pressure (else retried)
                if pressured_run(variant, i, attempt, refs, log_path, rec, bad, last=attempt == 2):
                    break
    if bad:
        raise SystemExit("VIOLATIONS: " + "; ".join(bad))


if __name__ == "__main__":
    main()
