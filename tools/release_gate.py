#!/usr/bin/env python3
"""ROADMAP V1: the release gate (provenance: gpu:tools/gate_v2.py, precheck.py, kernel_hashes.py; rebuilt around ROADMAP
rule 4, dense paths only).

A release is a frozen copy of build/carthage-native + build/libcarthage_dense.so with a manifest (file SHA-256, the SASS
hash of every kernel, commit, toolchain). A candidate build passes the byte-identical tier against a release when every
check below gives the same bytes on both binaries:

  detcheck   fp32 logits, 4 prompts x 4 rows, plus its in-process axes (per configuration)
  detgen     4 users x 256 greedy tokens on the serving path + raw-logit digest (per configuration)
  detjoin    staggered joins and a leave, tokens + logits checks (per configuration)
  llscore    the first 8 WikiText-2 32 x 128 items, NLL + logits digest (per configuration)
  tfscore    long context: 2 windows of 4,096 tokens per corpus (WikiText-2, source), 512 scored positions, one-row
             teacher-forced decode (FP16 and KV8V caches)
  golden     tests/golden/v1 outputs (the reader-compatibility test)
  shipped    the shipped Qwen2.5-1.5B / 3B FP16 default path (N5 G152; DT1F where kDt1fShort lists the GPU): one-row
             tfscore over the 140 positions around each model's switch (both decode classes; G180: the switch from the
             candidate's launch plan), llscore rows in both classes (DT1R) and detcheck

Configurations: defaults (FP16), the recommended launch flags with FP16, KV8V and KV8 caches. `--sanitize` adds Compute
Sanitizer (memcheck, initcheck, racecheck, synccheck) on the candidate: the golden model (short) and the production
model with a 2,048-token prompt (memcheck, initcheck) or a 256-token one (racecheck, synccheck). A third case (N5 E53, tools/capi_sanitize_case.py) runs the C ABI's
stream / reuse / warm / lookup + draft / 9-row paths through the candidate's libcarthage_dense.so. The outputs come from carthage-native; libcarthage_dense.so (the C API) is
gated through its kernels, which must equal the executable's; its host code is covered by the C API tests
(tests/test_native_dense.py), not by this gate. Any difference fails the byte-identical tier; a numerics-changing candidate must
then pass the quality gates (docs/GATES.md) instead, which this tool does not run.

    python3 tools/release_gate.py freeze TAG                  # releases/TAG/ (local, not committed) + reports/release/TAG.json
    python3 tools/measuring_lock.py run -- python3 tools/release_gate.py check TAG [--sanitize]
    python3 tools/release_gate.py kernels [TAG]               # build/'s kernels vs the release (rc 1 if any differ)
    python3 tools/release_gate.py kernels [TAG] --renames MAP # N5 H27: + a rename map {"renames": {old: new}}: a pair
                                                              # passes only with identical SASS and registers
    python3 tools/release_gate.py same-build [TAG]            # build/'s files vs the release up to rebuild noise (E25)
    python3 tools/measuring_lock.py run -- python3 tools/release_gate.py sanitize [--tool T ...]   # `make sanitize`

A freeze and every PASS append the build's kernel digests to reports/release/gated.json; `gated()` is what the
baseline harness (bench/baselines/run.py) checks before timing Carthage.

`check` writes reports/release/check-TAG-<commit>.json; exit 0 only on PASS.
"""
import argparse
import bisect
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASES = ROOT / "releases"
REPORTS = ROOT / "reports/release"
BINS = ("carthage-native", "libcarthage_dense.so")
MODEL = ROOT / "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin"
GOLDEN = ROOT / "tests/golden/v1"
ITEMS = ROOT / "data/wikitext2-test-32x128.llscore"
LONG = ROOT / "reports/quality/longctx"
RECOMMENDED = {"CARTHAGE_PAIR_SILUFUSE": "1", "CARTHAGE_O_RESFUSE": "1", "CARTHAGE_D_RESFUSE": "1",
               "CARTHAGE_HEAD_ARGMAX": "1", "CARTHAGE_TRW1": "1"}
CONFIGS = {"default_fp16": {}, "rec_fp16": RECOMMENDED, "rec_kv8v": {**RECOMMENDED, "CARTHAGE_KV8V": "1"},
           "rec_kv8": {**RECOMMENDED, "CARTHAGE_KV8": "1"}}
LONG_CONFIGS = ("rec_fp16", "rec_kv8v")
SHIPPED = {"q25_1.5b": ROOT / "models/cbin/qwen2.5-1.5b-m0.cbin", "q25_3b": ROOT / "models/cbin/qwen2.5-3b-m0.cbin"}
# N5 E86: the 0.6B quality artifact (runtime/production_config.py QWEN3_06B_QUALITY_ARTIFACT): W6 down projections in
# all 28 layers, the only shipped user of the W5 / W6 GEMV and GEMM (N5 H8's HighBit codec); its env drops D_RESFUSE
QUALITY_MODEL = ROOT / "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13-down6.cbin"
QUALITY = {k: v for k, v in RECOMMENDED.items() if k != "CARTHAGE_D_RESFUSE"}
SANITIZERS = ("memcheck", "initcheck", "racecheck", "synccheck")
_INS = re.compile(r"\s*/\*[0-9a-f]{4,}\*/\s*(.*?;)")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def sass_hashes(path):
    """{mangled kernel name: SHA-256 of its SASS instruction text}; encoding words (relocations, scheduling bits)
    are dropped, so the hash follows what the kernel computes (gpu:tools/kernel_hashes.py)."""
    out = subprocess.run(["cuobjdump", "-sass", str(path)], capture_output=True, text=True, check=True).stdout
    hashes, name, lines = {}, None, []

    def close():
        if name:
            h = hashlib.sha256("\n".join(lines).encode()).hexdigest()
            if hashes.get(name, h) != h:
                raise SystemExit(f"kernel {name} appears twice with different SASS in {path}")
            hashes[name] = h
    for raw in out.split("\n"):
        m = re.match(r"\s*Function : (\S+)", raw)
        if m:
            close()
            name, lines = m.group(1), []
            continue
        ins = _INS.match(raw)
        if name and ins:
            lines.append(" ".join(ins.group(1).split()))
    close()
    if not hashes:
        raise SystemExit(f"no kernels found in {path}")
    return hashes


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def toolchain():
    nvcc = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    return {"nvcc": nvcc[-1] if nvcc else "", "gpu": smi}


def freeze(tag):
    if not re.fullmatch(r"[A-Za-z0-9._-]+", tag):
        raise SystemExit("tag: letters, digits, '.', '_', '-' only")
    dst = RELEASES / tag
    if dst.exists() or (REPORTS / f"{tag}.json").exists() or committed_manifest(tag) is not None:
        raise SystemExit(f"release {tag} exists (releases/ or reports/release/): a release is frozen once")
    if git("status", "--porcelain"):  # untracked files too: a stray source or header could be in the build
        raise SystemExit("refusing to freeze from a tree with uncommitted or untracked files (the release must be a commit)")
    RELEASES.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{tag}.", dir=RELEASES))  # private: a second freeze never shares it
    for b in BINS:  # copy first, then check the copies: a concurrent rebuild cannot slip unchecked bytes in
        shutil.copy2(ROOT / "build" / b, tmp / b)
        shutil.copy2(ROOT / "build" / (b + ".srcstamp"), tmp / (b + ".srcstamp"))
        stamp = subprocess.run([sys.executable, str(ROOT / "tools/src_stamp.py"), "check", str(tmp / b)],
                               capture_output=True, text=True)
        if stamp.returncode:
            shutil.rmtree(tmp, ignore_errors=True)
            raise SystemExit(f"build/{b} is not the stamped build of the current source: {(stamp.stdout + stamp.stderr).strip()[-300:]}")
    man = {"tag": tag, "commit": git("rev-parse", "HEAD"), "frozen": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "toolchain": toolchain(), "files": {b: sha(tmp / b) for b in BINS},
           "kernels": {b: sass_hashes(tmp / b) for b in BINS}}
    if man["kernels"]["carthage-native"] != man["kernels"]["libcarthage_dense.so"]:
        shutil.rmtree(tmp, ignore_errors=True)
        raise SystemExit("carthage-native and libcarthage_dense.so carry different kernels: the gate runs the executable only")
    text = json.dumps(man, indent=1, sort_keys=True) + "\n"
    (tmp / "manifest.json").write_text(text)
    # publish the report first, complete and exclusively (a link fails if the name exists), then the release directory:
    # a crash leaves either nothing or a report without releases/TAG, which `release` refuses and the user can remove
    REPORTS.mkdir(parents=True, exist_ok=True)
    report = REPORTS / f"{tag}.json"
    fd, part = tempfile.mkstemp(prefix=f".{tag}.", dir=REPORTS)
    with os.fdopen(fd, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(part, report)
    except FileExistsError:
        shutil.rmtree(tmp, ignore_errors=True)
        raise SystemExit(f"{report} was created concurrently: a release is frozen once") from None
    finally:
        os.unlink(part)
    try:
        os.rename(tmp, dst)  # atomic
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
        report.unlink()  # ours: the link above succeeded
        raise SystemExit(f"{dst} was created concurrently: a release is frozen once") from None
    record_gated(f"freeze {tag}", man["commit"], {b: kernels_digest(h) for b, h in man["kernels"].items()},
                 man["files"])
    print(f"froze {tag} at {man['commit'][:12]}: {len(man['kernels']['carthage-native'])} kernels -> {dst.relative_to(ROOT)}")


def committed_manifest(tag):
    """reports/release/TAG.json as committed at HEAD (not the working tree, which an edit could make agree), or None."""
    r = subprocess.run(["git", "show", f"HEAD:reports/release/{tag}.json"], cwd=ROOT, capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 else None


def release(tag):
    d = RELEASES / tag
    man = json.loads((d / "manifest.json").read_text())
    if committed_manifest(tag) != man:
        raise SystemExit(f"{d / 'manifest.json'} differs from reports/release/{tag}.json as committed at HEAD "
                         "(commit the report after a freeze): not the frozen release")
    for b in BINS:
        if sha(d / b) != man["files"][b]:
            raise SystemExit(f"{d / b} does not match its manifest: the frozen release was modified")
    return d, man


TMPXFT = re.compile(rb"tmpxft_[0-9a-f]{8}_[0-9a-f]{8}")
SRC_NAME = re.compile(rb"[\w./+-]+\.(?:cu|cuh|h|hpp|cpp|cc|c)\x00")


def _uleb(b, i):
    """(value, next index) of the ULEB128 at b[i], or (None, i) if it does not end within 9 bytes."""
    v = 0
    for n in range(9):
        if i + n >= len(b):
            break
        v |= (b[i + n] & 0x7F) << (7 * n)
        if not b[i + n] & 0x80:
            return v, i + n + 1
    return None, i


def build_noise(data, build_id=None, fatbin=None):
    """[(start, end)] of the bytes a rebuild of unchanged sources changes (N5 E25, measured 2026-11-05 on r2's
    sources): the GNU build id, nvcc's tmpxft_<pid>_<n> temp names, and each source file's modification time in a
    device line table (name\\0, ULEB128 directory, ULEB128 mtime, inside the .nv_fatbin section `fatbin` = (start,
    end) only, and only when the value is a plausible Unix time; Codex q23 #1: no fatbin, no mtime noise)."""
    out = [(m.start(), m.end()) for m in TMPXFT.finditer(data)]
    if build_id and (i := data.find(build_id)) >= 0:
        out.append((i, i + len(build_id)))
    if fatbin:
        for m in SRC_NAME.finditer(data, *fatbin):
            d, j = _uleb(data, m.end())
            t, k = _uleb(data, j) if d is not None else (None, j)
            if t is not None and 10 ** 9 <= t < 2 ** 32 and k <= fatbin[1]:
                out.append((j, k))
    return out


def _covered(spans, starts, i):
    k = bisect.bisect_right(starts, i) - 1
    return any(s <= i < e for s, e in spans[max(0, k - 8):k + 1])


def outside_noise(x, y, id_x=None, id_y=None, fb_x=None, fb_y=None, limit=1000):
    """Byte offsets where x and y differ outside the build noise, the first `limit` of them ([-1] when the sizes differ).
    An offset counts as noise
    only when it is noise in both files (Codex q23 #2: one file's valid token must not mask the other's bytes)."""
    if len(x) != len(y):
        return [-1]
    nx, ny = sorted(build_noise(x, id_x, fb_x)), sorted(build_noise(y, id_y, fb_y))
    sx, sy = [s for s, _ in nx], [s for s, _ in ny]  # Codex q23 r2 #2: once, not per differing byte
    bad, step = [], 1 << 16
    for c in range(0, len(x), step):
        if x[c:c + step] == y[c:c + step]:
            continue
        for i in range(c, min(c + step, len(x))):
            if x[i] != y[i] and not (_covered(nx, sx, i) and _covered(ny, sy, i)):
                bad.append(i)
                if len(bad) >= limit:  # a rejection needs offsets, not a full count
                    return bad
    return bad


def _fatbin(path):
    """(start, end) file offsets of the .nv_fatbin section, or None."""
    r = subprocess.run(["readelf", "-S", "-W", str(path)], capture_output=True, text=True)
    m = re.search(r"\.nv_fatbin\s+\S+\s+[0-9a-f]+\s+([0-9a-f]+)\s+([0-9a-f]+)", r.stdout)
    return (int(m.group(1), 16), int(m.group(1), 16) + int(m.group(2), 16)) if m else None


def _build_id(path):
    r = subprocess.run(["readelf", "-n", "-W", str(path)], capture_output=True, text=True)
    m = re.search(r"Build ID: ([0-9a-f]+)", r.stdout)
    return bytes.fromhex(m.group(1)) if m else None


def same_build(a, b):
    """'' when a and b are builds of the same sources (they differ in build_noise only), else what differs."""
    bad = outside_noise(a.read_bytes(), b.read_bytes(), _build_id(a), _build_id(b), _fatbin(a), _fatbin(b))
    if bad == [-1]:
        return f"sizes differ ({a.stat().st_size} vs {b.stat().st_size} bytes)"
    n = f"{len(bad)}+" if len(bad) >= 1000 else str(len(bad))
    return f"{n} bytes differ outside the build noise, first at {', '.join(hex(i) for i in bad[:5])}" if bad else ""


def kernels_digest(hashes):
    """One digest for a binary's whole kernel set (names and SASS hashes)."""
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


GATED = REPORTS / "gated.json"


def record_gated(how, commit, digests, files):
    """Append a gated build (a frozen release, or a candidate that PASSED against one) to reports/release/gated.json:
    its kernel digests and the SHA-256 of both binaries (host code changes outputs too)."""
    import fcntl
    REPORTS.mkdir(parents=True, exist_ok=True)
    with open(REPORTS / ".gated.lock", "w") as lk:  # serialise the read-modify-write of concurrent freezes / checks
        fcntl.flock(lk, fcntl.LOCK_EX)
        rows = json.loads(GATED.read_text()) if GATED.exists() else []
        rows.append({"how": how, "commit": commit, "when": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kernels": digests,
                     "sha256": files})
        fd, tmp = tempfile.mkstemp(prefix=".gated.", dir=REPORTS)
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(rows, indent=1) + "\n")
        os.replace(tmp, GATED)


def dirty_files(porcelain):
    """Modified tracked files that can change what was gated: queue logs and reports written during the run
    (research/*/results/, reports/) do not count (N5 E6: a queue log made every check '+dirty')."""
    files = [line.split(None, 1)[1].split(" -> ")[-1] for line in porcelain.splitlines() if line.strip()]  # git() strips
    return [f for f in files if not f.startswith("reports/") and not re.match(r"research/[^/]+/results/", f)]


def gated(build=ROOT / "build"):
    """None if the engine binaries in `build` are byte-identical to a gated build's, else the reason they may not be
    timed (ROADMAP V1: a binary whose kernels changed since the last gate cannot be timed; host code is held too)."""
    rows = json.loads(GATED.read_text()) if GATED.exists() else []
    if not rows:
        return "no gated build recorded (reports/release/gated.json)"
    missing = [b for b in BINS if not (build / b).exists()]
    if missing:
        return f"missing in {build}: {', '.join(missing)}"
    now = {b: sha(build / b) for b in BINS}
    if any(all(r.get("sha256", {}).get(b) == d for b, d in now.items()) for r in rows):
        return None
    return f"{', '.join(sorted(now))} in {build} match no gated build: run tools/release_gate.py check"


def kernel_diff(pinned, now, renames=None, regs=None):
    """CHANGED / MISSING / NEW per mangled name; renames {old: new} (N5 H27: a refactor that only renames a symbol,
    e.g. a template parameter moved into a policy) pair a pinned kernel with its new name: RENAMED when the SASS
    instruction text is identical (so are the register operands and the loads in flight at each wait,
    tests/test_gemv_pf_sass.py's walk, which reads only that text) and, given regs ({old: n}, {new: n}), the allocated
    register count; any other outcome of a pair is a failure line. A mapped name leaves MISSING / NEW."""
    renames = renames or {}
    out = []
    for old, new in sorted(renames.items()):
        if old not in pinned:
            out.append(f"RENAME-UNKNOWN {old}: not in the release")
        elif new not in now:
            out.append(f"RENAME-MISSING {old} -> {new}: not built")
        elif old in now:
            out.append(f"RENAME-STALE {old} -> {new}: the old name is still built")
        elif new in pinned:  # Codex H27 r1 #1: two pinned kernels would collapse into one
            out.append(f"RENAME-TAKEN {old} -> {new}: the new name is already in the release")
        elif pinned[old] != now[new]:
            out.append(f"RENAME-CHANGED {old} -> {new}")
        elif regs and (old not in regs[0] or new not in regs[1] or regs[0][old] != regs[1][new]):  # r1 #2: no count fails
            out.append(f"RENAME-REGS {old} -> {new}: {regs[0].get(old)} -> {regs[1].get(new)} registers")
        else:
            out.append(f"RENAMED {old} -> {new}")
    gone, came = set(renames), set(renames.values())
    out += [f"CHANGED {k}" for k in sorted(pinned) if k in now and pinned[k] != now[k]]
    out += [f"MISSING {k}" for k in sorted(set(pinned) - set(now) - gone)]
    out += [f"NEW {k}" for k in sorted(set(now) - set(pinned) - came)]
    return out


def kernel_failures(lines):
    """The lines of a kernel_diff that fail the identity gate (a RENAMED pair passes)."""
    return [l for l in lines if not l.split(": ", 1)[-1].startswith("RENAMED ")]


def reg_counts(path):
    """{mangled kernel name: allocated registers} from cuobjdump -res-usage."""
    out = subprocess.run(["cuobjdump", "-res-usage", str(path)], capture_output=True, text=True, check=True).stdout
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"Function (\S+):\s*\n\s*REG:(\d+)", out)}


def load_renames(path):
    """A rename map file: {"renames": {old mangled name: new mangled name}, "why": ...}; None gives {}."""
    if path is None:
        return {}
    r = json.loads(Path(path).read_text())["renames"]
    if len(set(r.values())) != len(r):
        raise SystemExit(f"{path}: two old kernels map to one new name")
    return r


def latest_tag():
    tags = sorted((p for p in RELEASES.glob("*/manifest.json")), key=lambda p: json.loads(p.read_text())["frozen"])
    if not tags:
        raise SystemExit("no frozen release under releases/: run `release_gate.py freeze TAG` first")
    return tags[-1].parent.name


def clean_env(flags, max_len):
    e = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    e.update(flags)
    e.update(CARTHAGE_MAX_LEN=str(max_len), CARTHAGE_GATE_DIGEST="1", OMP_PLACES="cores", OMP_PROC_BIND="close")
    return e


def _runner(exe, res):
    """run(name, argv, env, files, stdin): one check of exe, its output digest stored in res[name]."""
    def run(name, argv, env, files=(), stdin=None, timeout=1800):
        r = subprocess.run([str(exe), *argv], env=env, input=stdin, capture_output=True, text=True, timeout=timeout)
        if r.returncode:
            raise RuntimeError(f"{name}: rc {r.returncode}: {r.stderr[-500:]}")
        blob = hashlib.sha256()
        for line in r.stdout.splitlines():  # result lines only (timings and progress lines are not outputs)
            if line.startswith(("{", "logits")) or name.startswith("tfscore"):
                blob.update(line.encode() + b"\n")
        for f in files:
            blob.update(Path(f).read_bytes())
        res[name] = blob.hexdigest()
    return run


def switches(exe):
    """N5 G180: {shipped model: the position its one-row decode switches to the long class} from exe's launch plan
    (the engine's long_min_pos_, never a copy); a plan without the field (r2 and older) predates G168: 1,024."""
    def plan(name, model, max_len):
        r = subprocess.run([str(exe), "plan", str(model), "1"], env=clean_env({}, max_len), capture_output=True,
                           text=True, timeout=600)
        if r.returncode:
            raise RuntimeError(f"{name}/plan: rc {r.returncode}: {r.stderr[-500:]}")
        return int(json.loads(r.stdout).get("long_min_pos", 1024))
    out = {}
    for name, model in SHIPPED.items():
        w = plan(name, model, 2304)
        # the rows run at MAX_LEN w + 76: a cache format chosen by length there must keep the same switch (Codex q55 #1)
        if plan(name, model, w + 76) != w:
            raise SystemExit(f"{name}: the switch at MAX_LEN {w + 76} differs from {w} at 2,304 (the cache path changed)")
        out[name] = w
    return out


def shipped_checks(run, tmp, flags, sw):
    """N5 G152: the shipped Qwen2.5 rows under `flags` ({} = the shipped default): tfscore one-row decode over
    sw - 64 .. sw + 76 and llscore rows below and from sw (DT1R), sw = the model's switch (G180; at 1,024 exactly r2's
    rows: 960 - 1,100, 516 / 1,020), and detcheck."""
    window = (LONG / "items_wt2.txt").read_text().splitlines()[0].split()
    for name, model in SHIPPED.items():
        w = sw[name]
        if not 512 <= w <= len(window) - 76:
            raise SystemExit(f"{name}: switch {w} outside the gate's window (512 .. {len(window) - 76})")
        rows = tmp / f"{name}_rows.txt"
        rows.write_text("".join(" ".join(window[:n]) + " | " + " ".join(window[n:n + 8]) + "\n" for n in (w - 508, w - 4)))
        env = clean_env(flags, w + 76)
        run(f"{name}/tfscore", ["tfscore", str(model), str(w - 64), str(w + 76)], env,
            stdin=" ".join(window[:w + 76]) + "\n")
        run(f"{name}/llscore", ["llscore", str(model), str(rows), str(tmp / f"{name}.ll")], env, [tmp / f"{name}.ll"])
        run(f"{name}/detcheck", ["detcheck", str(model), str(tmp / f"{name}.bin"), "4"], clean_env(flags, 2304),
            [tmp / f"{name}.bin"])


def flags_equal(exe, flagsets, tmp):
    """N5 A15: {flag set: [checks whose outputs differ from the shipped default's]} over the shipped Qwen2.5 rows: a
    byte_identical fusion enabled on a model must leave every digest (logits, scores, tokens) unchanged."""
    base, sw = {}, switches(exe)
    shipped_checks(_runner(exe, base), tmp, {}, sw)
    out = {}
    for fs in flagsets:
        got = {}
        shipped_checks(_runner(exe, got), tmp, fs, sw)
        out[",".join(f"{k}={v}" for k, v in sorted(fs.items()))] = sorted(k for k in base if got.get(k) != base[k])
    return base, out


def outputs(exe, tmp, sw):
    """{check name: bytes} of one binary over every check (deterministic inputs, fixed configurations; sw: the
    shipped models' switches, the candidate's, so both binaries run the same rows)."""
    res = {}
    run = _runner(exe, res)
    items = tmp / "items.txt"
    items.write_text("".join(ITEMS.read_text().splitlines(keepends=True)[:8]))
    for c, flags in CONFIGS.items():
        env = clean_env(flags, 2304)
        o = lambda ext: str(tmp / f"{c}.{ext}")  # noqa: E731, B023
        run(f"detcheck/{c}", ["detcheck", str(MODEL), o("bin"), "4"], env, [o("bin")])
        run(f"detgen/{c}", ["detgen", str(MODEL), o("gen"), "256"], env, [o("gen")])
        run(f"detjoin/{c}", ["detjoin", str(MODEL), o("join"), "128"], env, [o("join")])
        run(f"llscore/{c}", ["llscore", str(MODEL), str(items), o("ll")], env, [o("ll")])
        genv = clean_env(flags, 512)
        genv["CARTHAGE_BATCH_IDS"] = str(GOLDEN / "ids.txt")
        run(f"golden_llscore/{c}", ["llscore", str(GOLDEN / "qwen3-tiny.cbin"), str(GOLDEN / "items.txt"), o("gll")],
            genv, [o("gll")])
        run(f"golden_detgen/{c}", ["detgen", str(GOLDEN / "qwen3-tiny.cbin"), o("gdg"), "16"], genv, [o("gdg")])
    for c in LONG_CONFIGS:
        for corpus in ("wt2", "src"):
            lines = "".join((LONG / f"items_{corpus}.txt").read_text().splitlines(keepends=True)[:2])
            run(f"tfscore/{c}/{corpus}", ["tfscore", str(MODEL), str(4096 - 512), str(4096 + 8)],
                clean_env(CONFIGS[c], 4104), stdin=lines)
    # N5 G152: the shipped Qwen2.5 default path (the checks above run only the 0.6B and the golden model). One window
    # across each model's switch (G180): one-row decode from sw - 64, and two llscore rows of 8 (DT1R) below and from sw.
    shipped_checks(run, tmp, {}, sw)
    for c, flags in (("default", {}), ("quality", QUALITY)):  # N5 E86: the W6 path, decode (detgen) and prefill (llscore)
        o = lambda ext: str(tmp / f"w6_{c}.{ext}")  # noqa: E731, B023
        run(f"q06_w6/{c}/detgen", ["detgen", str(QUALITY_MODEL), o("gen"), "256"], clean_env(flags, 2304), [o("gen")])
        run(f"q06_w6/{c}/llscore", ["llscore", str(QUALITY_MODEL), str(items), o("ll")], clean_env(flags, 2304), [o("ll")])
    return res


def run_group(argv, env, timeout):
    """subprocess.run in its own process group, killed whole on timeout: compute-sanitizer's target is a child of it
    and would otherwise keep the GPU after the sanitizer itself is killed."""
    p = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
    except BaseException:  # a timeout, or the gate itself stopped (stop_on_sigterm: N5 E56)
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        raise
    return subprocess.CompletedProcess(argv, p.returncode, out, err)


def stop_on_sigterm():
    """N5 E56: SIGTERM (a queue step's timeout) exits through Python, so run_group kills the sanitizer's own session;
    by default the gate died at once and left compute-sanitizer and its target on the GPU, outside the lock."""
    signal.signal(signal.SIGTERM, lambda sig, _frame: sys.exit(128 + sig))


def sanitizer_env(env):
    """N5 E57: the sanitizer cases run with OpenMP unbound. OMP_PROC_BIND binds the process, the initial thread
    included (docs/HWTUNE.md), so loading libgomp pinned the target to one core and every thread created later inherited
    it - compute-sanitizer's in-process analysis threads too (queue 36c: capi racecheck at ~200% CPU, > 5,166 s against
    2,017 s unbound). The cases check errors, not timings or bytes, and binding never changed an output (the
    determinism matrix's unbound rows)."""
    return {k: v for k, v in env.items() if k not in ("OMP_PLACES", "OMP_PROC_BIND")}


def sanitize(exe, tmp, tools=SANITIZERS):
    """Compute Sanitizer on the candidate: {tool/case: 'clean' | error text}. racecheck and synccheck run ~100x slower
    than memcheck, so they take a 256-token prompt (still > 16 rows: GEMM prefill, several attention tiles)."""
    res = {}
    first = (LONG / "items_wt2.txt").read_text().splitlines()[0].split()
    if len(first) < 2048 + 8:
        raise SystemExit(f"{LONG / 'items_wt2.txt'}: the first window has {len(first)} tokens, the sanitizer needs 2,056")
    for tool in tools:
        n = 2048 if tool in ("memcheck", "initcheck") else 256
        long_ids = tmp / f"long_ids_{n}.txt"
        long_ids.write_text(" ".join(first[:n]) + " | " + " ".join(first[n:n + 8]) + "\n")
        cases = {"short_golden": ([str(exe), "llscore", str(GOLDEN / "qwen3-tiny.cbin"), str(GOLDEN / "items.txt"),
                                   str(tmp / "s.txt")], 512),
                 f"production_{n}": ([str(exe), "llscore", str(MODEL), str(long_ids), str(tmp / "l.txt")], 2304)}
        # N5 E53: the C ABI's own paths (stream, reuse at align 64 + warm, lookup + draft, a 9-row eager pass) through
        # the candidate's library; past 512 tokens for memcheck / initcheck (reuse across a 512-row prefill chunk)
        nc = 640 if tool in ("memcheck", "initcheck") else 256
        cases[f"capi_{nc}"] = ([sys.executable, str(ROOT / "tools/capi_sanitize_case.py"), str(MODEL), str(long_ids),
                                str(nc)], 0)
        for case, (argv, max_len) in cases.items():
            env = sanitizer_env(clean_env(RECOMMENDED, max_len))
            if not max_len:
                env["CARTHAGE_DENSE_LIB"] = str(Path(exe).parent / "libcarthage_dense.so")
            try:
                r = run_group(["compute-sanitizer", f"--tool={tool}", "--error-exitcode=99", *argv], env, 7200)
            except (subprocess.TimeoutExpired, OSError) as e:  # a hang or a missing compute-sanitizer is not clean
                res[f"{tool}/{case}"] = f"not run: {type(e).__name__}: {e}"[:400]
                print(f"sanitize {tool} {case}: {res[f'{tool}/{case}']}", flush=True)
                continue
            summary = [l for l in (r.stdout + r.stderr).splitlines() if "ERROR SUMMARY" in l or "RACECHECK SUMMARY" in l]
            ok = r.returncode == 0 and bool(summary) and all(re.search(r"SUMMARY: 0 ", l) for l in summary)
            res[f"{tool}/{case}"] = "clean" if ok else f"rc {r.returncode}: " + " | ".join(summary)[-400:]
            print(f"sanitize {tool} {case}: {res[f'{tool}/{case}']}", flush=True)
    return res


def check(tag, do_sanitize, build=ROOT / "build"):
    d, man = release(tag)
    cand = build / "carthage-native"
    cand_sha = {b: sha(build / b) for b in BINS}
    now = {b: sass_hashes(build / b) for b in BINS}
    kd = [f"{b}: {line}" for b in BINS for line in kernel_diff(man["kernels"][b], now[b])]
    # the outputs come from the executable; the library is gated through its kernels, which must be the executable's
    lib_same = now["libcarthage_dense.so"] == now["carthage-native"]
    with tempfile.TemporaryDirectory() as t:
        ref_dir, cand_dir = Path(t) / "ref", Path(t) / "cand"
        ref_dir.mkdir()
        cand_dir.mkdir()
        sw = switches(cand)
        ref, got = outputs(d / "carthage-native", ref_dir, sw), outputs(cand, cand_dir, sw)
        san = sanitize(cand, cand_dir) if do_sanitize else {}
    diffs = sorted(k for k in ref if ref[k] != got.get(k))
    unchanged = cand_sha == {b: sha(build / b) for b in BINS}  # a rebuild during the run would gate untested bytes
    verdict = "PASS" if not diffs and lib_same and unchanged and all(v == "clean" for v in san.values()) else "FAIL"
    rep = {"release": tag, "release_commit": man["commit"], "candidate_commit": git("rev-parse", "HEAD"),
           "candidate_dirty_files": dirty_files(git("status", "--porcelain", "--untracked-files=no")),
           "candidate": str(build), "candidate_sha256": cand_sha,
           "candidate_unchanged_during_run": unchanged, "kernels_changed": kd, "library_kernels_equal_executable": lib_same, "checks": len(ref), "differing": diffs,
           "shipped_switch": sw,
           "sanitizer": san or "not run", "verdict": verdict,
           "note": "byte-identical tier; a FAIL with differing outputs means the candidate changes numerics and needs "
                   "the docs/GATES.md quality gates"}
    rep["candidate_dirty"] = bool(rep["candidate_dirty_files"])
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"check-{tag}-{rep['candidate_commit'][:12]}.json"
    out.write_text(json.dumps(rep, indent=1) + "\n")
    if verdict == "PASS":
        record_gated(f"check vs {tag}", rep["candidate_commit"] + ("+dirty" if rep["candidate_dirty"] else ""),
                     {b: kernels_digest(h) for b, h in now.items()}, cand_sha)
    print(json.dumps({k: rep[k] for k in ("release", "kernels_changed", "checks", "differing", "shipped_switch", "verdict")},
                     indent=1))
    print(f"-> {out.relative_to(ROOT)}")
    return 0 if verdict == "PASS" else 1


def main():
    stop_on_sigterm()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze").add_argument("tag")
    p = sub.add_parser("check")
    p.add_argument("tag")
    p.add_argument("--sanitize", action="store_true")
    p.add_argument("--candidate", type=Path, default=ROOT / "build", help="directory holding the candidate's binaries")
    p = sub.add_parser("kernels")
    p.add_argument("tag", nargs="?")
    p.add_argument("--renames", type=Path, help="N5 H27: a rename map (old -> new mangled name; identical SASS + registers)")
    p = sub.add_parser("same-build", help="N5 E25: build/'s files equal the release's up to rebuild noise (rc 1 if not)")
    p.add_argument("tag", nargs="?")
    p.add_argument("--candidate", type=Path, default=ROOT / "build", help="directory holding the candidate's binaries")
    p = sub.add_parser("flags-equal", help="N5 A15: the shipped Qwen2.5 rows give the default's exact outputs under each "
                       "flag set (rc 1 if any digest differs)")
    p.add_argument("--flags", action="append", required=True, help="KEY=VALUE[,KEY=VALUE...]; repeatable")
    p = sub.add_parser("sanitize", help="Compute Sanitizer on build/carthage-native alone (no release needed)")
    p.add_argument("--tool", action="append", choices=SANITIZERS, help="repeatable; default: all four")
    a = ap.parse_args()
    if a.cmd == "freeze":
        freeze(a.tag)
        return 0
    if a.cmd == "kernels":
        d, man = release(a.tag or latest_tag())
        ren = load_renames(a.renames)
        kd = [f"{b}: {line}" for b in BINS for line in kernel_diff(
            man["kernels"][b], sass_hashes(ROOT / "build" / b), ren,
            (reg_counts(d / b), reg_counts(ROOT / "build" / b)) if ren else None)]
        print("\n".join(kd) if kernel_failures(kd) else "\n".join(kd + ["kernels: MATCH"]))
        return 1 if kernel_failures(kd) else 0
    if a.cmd == "same-build":
        tag = a.tag or latest_tag()
        d, _ = release(tag)
        res = {b: same_build(d / b, a.candidate.resolve() / b) for b in BINS}
        for b, why in res.items():
            print(f"{b}: {'SAME BUILD as ' + tag if not why else 'DIFFERENT from ' + tag + ': ' + why}")
        return 1 if any(res.values()) else 0
    if not os.environ.get("CARTHAGE_GPU_LOCK_HELD"):
        raise SystemExit("run under the measuring lock: python3 tools/measuring_lock.py run -- ...")
    if a.cmd == "flags-equal":
        sets = []
        for f in a.flags:  # Codex q28 #3: every item KEY=VALUE with a CARTHAGE_ key
            items = [kv.split("=", 1) for kv in f.split(",")]
            if any(len(kv) != 2 or not kv[0].startswith("CARTHAGE_") for kv in items):
                ap.error(f"--flags {f!r}: expected CARTHAGE_KEY=VALUE[,CARTHAGE_KEY=VALUE...]")
            sets.append(dict(items))
        with tempfile.TemporaryDirectory() as t:
            base, diff = flags_equal(ROOT / "build/carthage-native", sets, Path(t))
        print(json.dumps({"checks": len(base), "differ": diff}, indent=1))
        bad = {k: v for k, v in diff.items() if v}
        print(f"differing checks: {sum(len(v) for v in diff.values())} of {len(base) * len(diff)}")
        print("flags-equal: " + ("PASS (every digest equal)" if not bad else f"FAIL {bad}"))
        return 1 if bad else 0
    if a.cmd == "sanitize":
        with tempfile.TemporaryDirectory() as t:
            res = sanitize(ROOT / "build/carthage-native", Path(t), tuple(a.tool or SANITIZERS))
        return 0 if all(v == "clean" for v in res.values()) else 1
    return check(a.tag, a.sanitize, a.candidate.resolve())


if __name__ == "__main__":
    sys.exit(main())
