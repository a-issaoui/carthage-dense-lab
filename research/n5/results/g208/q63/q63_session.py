"""N5 G208 queue 63: one `carthage-bpts session` process, its requests and its device memory (Q5 capacity, Q6 speed).

Generalises research/n5/results/g208/q0a/q0a_session.py (same prompts: the first P tokens of
models/wikitext2-test.qwen25.i32; same tokens_sha256 = sha256(json.dumps(tokens))) with:
- any request list, each REQ = PROMPT:N (prompt tokens : generated tokens; the session needs PROMPT + N + 16 <= MAX_LEN);
- nvidia-smi sampled continuously (`-lms`, default 20 ms; the timed rows use 100) for the device total and this
  process's used_memory, plus one synchronous read after READY and after each request;
- the startup lines the engine prints (`BPTS KV8V: family X, ...`, `BPTS knobs: {...}`) parsed into the record;
- wall-clock ns at READY and at each request's start, so tools reading an nsys timeline can split load from serving.
Per request: TTFT (t[0], the prefill), decode tok/s ((N - 1) / (t[-1] - t[0])), prefill tok/s (PROMPT / t[0]).
No request (only the load): the after-load figures, then exit (the PF-OV / ENGINE_INIT probe).
Run under the lock (the caller's CARTHAGE_* / OMP_* environment is recorded):
    python3 tools/measuring_lock.py run -- python3 research/n5/results/g208/q63/q63_session.py BIN K MAX_LEN OUT.json \
        [--sample-ms MS] [REQ ...]
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
MODEL = ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin"
TOKENS = ROOT / "models/wikitext2-test.qwen25.i32"
FAMILY = re.compile(r"^BPTS KV8V: family (\w), SMs (\d+), bps (\d+), PS (\d+), PL (\d+), MINPOS (\d+)")


def parse_req(s):
    p, n = s.split(":")
    p, n = int(p), int(n)
    if p < 1 or n < 1:
        raise SystemExit(f"bad request {s!r}: PROMPT:N, both positive")
    return p, n


def parse_args(a):
    """K MAX_LEN [--sample-ms MS] REQ... (OUT removed) -> (K, max_len, sample ms, [(prompt, n)]): shared by the session
    run and q63_verdict.py `have`, so both fingerprint the same canonical arguments."""
    a = list(a)
    ms = 20
    if "--sample-ms" in a:
        i = a.index("--sample-ms")
        ms = int(a[i + 1])
        del a[i:i + 2]
    if len(a) < 2:
        raise SystemExit(__doc__)
    return int(a[0]), int(a[1]), ms, [parse_req(x) for x in a[2:]]


def cache_key(p):
    st = Path(p).stat()
    return f"{Path(p).resolve()}|{st.st_size}|{st.st_mtime_ns}"


def file_sha(p):
    """sha256 of the whole file, cached by (path, size, mtime_ns) in $Q63_SHA_CACHE when set (the 5 GB .cbin)."""
    cf = os.environ.get("Q63_SHA_CACHE")
    key = cache_key(p)
    cache = {}
    if cf and Path(cf).exists():
        try:
            cache = json.loads(Path(cf).read_text())
        except ValueError:
            cache = {}
        if key in cache:
            return cache[key]
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    if cf:
        cache[key] = h.hexdigest()
        tmp = Path(f"{cf}.tmp")
        tmp.write_text(json.dumps(cache, indent=0))
        tmp.replace(cf)
    return h.hexdigest()


def model_id(path=None):
    """The whole .cbin's sha256 and size (Codex q63 r2 #6: a header hash missed same-size weight changes)."""
    path = MODEL if path is None else path  # read at call time (a default would freeze the module's value)
    return {"sha256": file_sha(path), "size": Path(path).stat().st_size}


def fingerprint(binary, args, environ):
    """What makes a stored result still valid (Codex q63 r1 #7): the binary's sha256, the whole model's sha256 + size, the
    canonical arguments, the CARTHAGE_* / OMP_* / CUDA_* environment (the lock's flag and nsys / ncu's CUDA_INJECTION*
    left out), and the sha256 of
    every argument or environment value naming an existing file (the token file, windows, the RoPE sidecar)."""
    env = {k: v for k, v in sorted(environ.items())
           if k.startswith(("CARTHAGE_", "OMP_", "CUDA_")) and k != "CARTHAGE_GPU_LOCK_HELD" and "INJECTION" not in k}
    files = sorted({str(x) for x in [*map(str, args), *env.values(), str(TOKENS)] if Path(x).is_file()})
    doc = {"binary": file_sha(binary), "model": model_id(), "args": [str(x) for x in args], "env": env,
           "files": {f: file_sha(f) for f in files}}
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def canonical(k, max_len, ms, reqs):
    return [k, max_len, f"sample_ms={ms}"] + [f"{p}:{n}" for p, n in reqs]


def parse_startup(lines):
    """The engine's startup facts from its stderr lines: family / probe (KV8V only) and the knob vector."""
    out = {"family": None, "probe": None, "knobs": None}
    for ln in lines:
        m = FAMILY.match(ln)
        if m:
            out["family"] = m.group(1)
            out["probe"] = dict(zip(("sms", "bps", "PS", "PL", "MINPOS"), map(int, m.groups()[1:]), strict=True))
        elif ln.startswith("BPTS knobs: "):
            out["knobs"] = json.loads(ln[len("BPTS knobs: "):])
    return out


def smi(query):
    r = subprocess.run(["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"], capture_output=True,
                       text=True, check=True)
    return [ln.split(", ") for ln in r.stdout.strip().splitlines() if ln.strip()]


def proc_mib(pid):
    rows = [r for r in smi("compute-apps=pid,used_memory") if r[0].strip() == str(pid)]
    return float(rows[0][1]) if rows else -1.0


def sampler(query, ms):
    return subprocess.Popen(["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits", "-lms", str(ms)],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)


def stop(p):
    p.terminate()
    out, _ = p.communicate(timeout=30)
    return out


def peaks(device_text, apps_text, pid):
    """(device peak MiB, this process's peak MiB, device sample count) from the two -lms streams."""
    dev = [float(x) for x in (ln.strip() for ln in device_text.splitlines()) if re.fullmatch(r"\d+(\.\d+)?", x)]
    own = []
    for ln in apps_text.splitlines():
        f = [x.strip() for x in ln.split(",")]
        if len(f) == 2 and f[0] == str(pid) and re.fullmatch(r"\d+(\.\d+)?", f[1]):
            own.append(float(f[1]))
    return (max(dev) if dev else None), (max(own) if own else None), len(dev)


def main():
    a = sys.argv[1:]
    if len(a) < 4:
        raise SystemExit(__doc__)
    binary, out = Path(a[0]), Path(a[3])
    k, max_len, ms, reqs = parse_args(a[1:3] + a[4:])
    for p, n in reqs:
        if p + n + 16 > max_len:
            raise SystemExit(f"request {p}:{n} does not fit max_len {max_len} (PROMPT + N + 16)")
    ids = np.fromfile(TOKENS, dtype=np.int32)
    rec = {"binary": str(binary), "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(), "K": k,
           "max_len": max_len, "model": str(MODEL), "tokens_file": str(TOKENS), "sample_ms": ms,
           "fingerprint": fingerprint(binary, canonical(k, max_len, ms, reqs), os.environ),
           "env": {e: v for e, v in sorted(os.environ.items()) if e.startswith(("CARTHAGE_", "OMP_", "CUDA_"))},
           "loadavg_start": open("/proc/loadavg").read().split()[:3],
           "device_used_before_mib": float(smi("gpu=memory.used")[0][0]), "cases": [], "rc": None}
    dev_s, app_s = sampler("gpu=memory.used", ms), sampler("compute-apps=pid,used_memory", ms)
    t0 = time.time()
    p = subprocess.Popen([str(binary), "session", str(MODEL), str(k), str(max_len)], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=ROOT)
    err = []
    drain = threading.Thread(target=lambda: err.extend(p.stderr), daemon=True)  # never block on a full stderr pipe
    drain.start()
    try:
        if p.stdout.readline().strip() != "READY":
            p.wait(60)
            drain.join(10)
            raise SystemExit(f"session failed to start (rc {p.returncode}): {''.join(err)[-3000:]}")
        rec["ready_ns"] = time.time_ns()
        rec["load_s"] = round(time.time() - t0, 2)
        rec["device_used_after_load_mib"] = float(smi("gpu=memory.used")[0][0])
        rec["process_after_load_mib"] = proc_mib(p.pid)
        for n_prompt, n in reqs:
            start_ns = time.time_ns()
            t1 = time.time()
            p.stdin.write(f"G {n} " + " ".join(map(str, ids[:n_prompt].tolist())) + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
            if not line:
                raise SystemExit(f"session died: {''.join(err)[-3000:]}")
            r = json.loads(line)
            t = r["t"]
            c = {"prompt_tokens": n_prompt, "n_tokens": len(r["tok"]), "start_ns": start_ns,
                 "tokens_sha256": hashlib.sha256(json.dumps(r["tok"]).encode()).hexdigest(),
                 "logits_fnv64": r.get("logits_fnv64"), "ttft_s": round(t[0], 4),
                 "prefill_tok_s": round(n_prompt / t[0], 3) if t[0] > 0 else None,
                 "decode_tok_s": round((len(t) - 1) / (t[-1] - t[0]), 4) if len(t) > 1 and t[-1] > t[0] else None,
                 "wall_s": round(time.time() - t1, 2), "device_used_after_mib": float(smi("gpu=memory.used")[0][0])}
            rec["cases"].append(c)
            print(json.dumps(c), flush=True)
        rec["process_end_mib"] = proc_mib(p.pid)
    finally:
        if p.poll() is None:
            p.stdin.close()
            try:
                p.wait(120)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(30)
        rec["rc"] = p.returncode
        drain.join(30)
        dev_txt, app_txt = stop(dev_s), stop(app_s)
        rec["device_peak_mib"], rec["process_peak_mib"], rec["device_samples"] = peaks(dev_txt, app_txt, p.pid)
        rec["stderr"] = "".join(err)[-6000:]
        rec.update(parse_startup("".join(err).splitlines()))
        rec["loadavg_end"] = open("/proc/loadavg").read().split()[:3]
        out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({x: rec.get(x) for x in ("binary_sha256", "K", "max_len", "family", "load_s",
                                              "device_used_after_load_mib", "process_after_load_mib",
                                              "device_peak_mib", "device_samples", "rc")}))
    sys.exit(0 if rec["rc"] == 0 else 1)


if __name__ == "__main__":
    main()
