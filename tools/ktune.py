#!/usr/bin/env python3
"""G191: measure the one-row GEMV k-slices (KS) per (GPU, linear shape) and write the committed kernel table.

  python3 tools/measuring_lock.py run -- python3 tools/ktune.py MODEL.cbin [MODEL.cbin ...] [--reps 5] [--write]

Rows carry the GPU's name (the card model), compute capability and SM count. For each distinct linear shape (bits, N, K, group) of the model except the head (every projection that can reach
launch_qlinear's one-row path; a shape a fused kernel serves measures equal and is rejected), a paired decode A/B inside
the real engine graph (build/carthage-native decodeprof, context 128): A = GEMV_KS forced on that shape, B = KS 4 forced on
it (CARTHAGE_KTUNE_FORCE_KS=8@ / 4@bits:N:K:group: a committed row never decides its own re-test, Codex G191 #3),
interleaved A, B, A, B ... `reps` (>= 2) times. KS 4 is kept only when the median gain
exceeds twice the larger arm's range (max - min): the run-to-run noise sets the bar, no fixed percentage (the panel's
review: research/n5/plans/2026-11-09_ktune.md). KS changes the sum order (reassociation tier), which is why it is
measured here once, offline, and committed, and never timed at load. --write merges the result into native/ktune.json
(per-model evidence per shape; KS 4 only while every model accepts: a rejected shape is kept as a KS 8 row, Codex G191
#4 / r4 #1) under a file lock; without it the rows are printed only."""
import argparse
import datetime
import fcntl
import json
import os
import statistics
import struct
import subprocess
import sys
from pathlib import Path

import cbin_checksum
import measuring_lock

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build/carthage-native"
TABLE = ROOT / "native/ktune.json"
HEAD = "lm_head"
CONTEXT, TOKENS = 128, 64


def cbin_header(path: Path) -> dict:
    with open(path, "rb") as f:
        if f.read(8) != b"CBIN0001":
            raise ValueError(f"{path}: bad CBIN0001 magic")
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n))


def shapes(header: dict) -> list[tuple[int, int, int, int]]:
    """Distinct (bits, n, k, group) of every linear but the head, in first-seen order (Codex G191 #5), and none the head
    also has: the table is keyed by shape alone, so a row would switch the head too (Codex G191 r2 #4)."""
    key = lambda l: (int(l["bits"]), int(l["n"]), int(l["k"]), int(l["group"]))  # noqa: E731
    head = {key(l) for name, l in header["linears"].items() if name.startswith(HEAD)}
    out = []
    for name, l in header["linears"].items():
        if not name.startswith(HEAD) and key(l) not in head and key(l) not in out:
            out.append(key(l))
    return out


def decide(a: list[float], b: list[float]) -> dict:
    """KS 4 wins iff median(a) - median(b) > 2 * max(range a, range b)."""
    ma, mb = statistics.median(a), statistics.median(b)
    noise = max(max(a) - min(a), max(b) - min(b))
    return {"ms_a": round(ma, 5), "ms_b": round(mb, 5), "noise_ms": round(noise, 5), "gain": round(1 - mb / ma, 5),
            "ks4": ma - mb > 2 * noise}


def _key(r: dict) -> tuple:
    return (r["gpu"], r["cc"], r["sms"], r["bits"], r["n"], r["k"], r["group"])


def merge(table: dict, rows: list[dict]) -> dict:
    """Every measured shape has a row whose evidence is per model: a new measurement replaces that model's entry and
    keeps the others', and the row's ks is 4 only while every model's evidence accepts it, so a rejection recorded by
    one model cannot be undone by a later run over other models (Codex G191 r4 #1)."""
    new = {_key(r): dict(r, evidence=dict(r["evidence"])) for r in table.get("rows", [])}
    for r in rows:
        k = _key(r)
        ev = {**new[k]["evidence"], **r["evidence"]} if k in new else dict(r["evidence"])
        new[k] = dict(r, evidence=ev)
    out = [{**r, "ks": 4 if all(e["ks4"] for e in r["evidence"].values()) else 8} for r in new.values()]
    return {"version": 1, "rows": sorted(out, key=_key)}


def gpu() -> tuple[str, int, int]:
    r = subprocess.run([str(ROOT / "build/cudaprops")], capture_output=True, text=True, timeout=60, check=True)
    d = json.loads(r.stdout)["devices"][0]
    return d["name"], d["cc"][0] * 10 + d["cc"][1], d["sms"]


def decodeprof(model: Path, force: str | None) -> float:
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    if force:
        env["CARTHAGE_KTUNE_FORCE_KS"] = force
    r = subprocess.run([str(EXE), "decodeprof", str(model), str(CONTEXT), str(TOKENS)], env=env, capture_output=True,
                       text=True, timeout=900)
    if r.returncode:
        raise RuntimeError(f"decodeprof rc {r.returncode}: {r.stderr[-400:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])["ms_per_token"]


def tune(models: list[Path], reps: int, dev: tuple[str, int, int], run) -> list[dict]:
    """One row per measured (model, shape), its evidence keyed by the model; run(model, force) -> ms per token. The arms
    alternate order every repetition (A B, B A, ...) so a monotone clock or thermal drift cannot favour one (Codex G191
    r3 #2). merge() combines the models' verdicts per shape."""
    name, cc, sms = dev
    rows = []
    for m in models:
        h = cbin_header(m)
        # evidence is keyed by the model's content, never its file name (Codex G191 r5 #3): the header's blob_sha256, else
        # the same payload checksum computed from the file (read-only: a pinned model is never rewritten)
        sha = h.get("blob_sha256") or cbin_checksum.blob_sha256(m)[1]
        if not (isinstance(sha, str) and len(sha) == 64 and all(ch in "0123456789abcdef" for ch in sha)):  # r6 #3
            raise SystemExit(f"{m}: no canonical blob_sha256 in its header (python3 tools/cbin_checksum.py seal {m})")
        mid = sha
        for bits, n, k, group in shapes(h):
            shape = f"{bits}:{n}:{k}:{group}"
            ta, tb = [], []
            for i in range(reps):
                for arm in (("8", "4") if i % 2 == 0 else ("4", "8")):
                    (ta if arm == "8" else tb).append(run(m, f"{arm}@{shape}"))
            d = decide(ta, tb)
            print(json.dumps({"model": m.name, "shape": [bits, n, k, group], **d}), flush=True)
            rows.append({"gpu": name, "cc": cc, "sms": sms, "bits": bits, "n": n, "k": k, "group": group,
                         "ks": 4 if d["ks4"] else 8,
                         "evidence": {mid: {"model": m.name, "context": CONTEXT, "reps": reps, **d,
                                               "date": datetime.date.today().isoformat()}}})
    return rows


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="measure the one-row GEMV k-slices per (GPU, shape) (G191)")
    ap.add_argument("models", nargs="+", type=Path)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if a.reps < 2:
        ap.error("--reps must be >= 2: one sample has no noise estimate (Codex G191 #7)")
    if a.write and not measuring_lock._nested():  # one writer at a time: the GPU lock serializes (Codex G191 r3 #3)
        ap.error("--write must run under tools/measuring_lock.py run -- (one table writer at a time)")
    rows = merge({}, tune(a.models, a.reps, gpu(), decodeprof))["rows"]
    if a.write:
        with open(TABLE.with_suffix(".lock"), "w") as lk:  # read / merge / replace as one step (Codex G191 r4 #3)
            fcntl.flock(lk, fcntl.LOCK_EX)
            old = json.loads(TABLE.read_text()) if TABLE.exists() else {}
            tmp = TABLE.with_suffix(f".tmp.{os.getpid()}")  # atomic: never a partial table (Codex G191 r2 #5)
            tmp.write_text(json.dumps(merge(old, rows), indent=1) + "\n")
            os.replace(tmp, TABLE)
        print(f"wrote {len(rows)} measured row(s) to {TABLE}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
