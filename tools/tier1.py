#!/usr/bin/env python3
"""One deterministic Tier 1 run per lever (research/n5/plans/2026-11-09_tier1.md; CLAUDE.md 'The engineering workflow').

  python3 tools/tier1.py SPEC.json [--dry-run]

Stages, cheap first and fail fast: build -> lint -> tests -> sanitize -> ab (the timed A/B last). One JSON verdict in
research/n5/results/tier1/<name>/<UTC stamp>/summary.json plus one log per stage; exit 0 iff every stage passed, 2 on an
invalid spec. GPU stages need the measuring lock: without a live holder among this process's ancestors (measuring_lock
verifies it) the script re-executes itself under `tools/measuring_lock.py run --`, so the whole run holds one lock.
Every command runs from the repository root as an argv list (no shell), with the caller's environment minus every
CARTHAGE_* variable (the lock marker kept) and PYTEST_ADDOPTS, plus the stage's own variables; each has a timeout that
kills its process group. The A/B alternates its arms every repetition (A B, B A, ...); a sample that is missing or not a
finite positive number fails the stage; per model: ratio = median(b) / median(a), noise = the larger arm range,
"faster" iff median(a) - median(b) > 2 x noise, "slower" iff the reverse, else "equal" (the tools/ktune.py bar)."""
import argparse
import datetime
import hashlib
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research/n5/results/tier1"
MODELS = ROOT / "models/cbin"
SANITIZERS = ("memcheck", "racecheck", "synccheck", "initcheck")
CLEAN = re.compile(r"ERROR SUMMARY: 0 errors|RACECHECK SUMMARY: 0 hazards")
# per-stage timeouts in seconds (generous bounds against a hang, not performance budgets; the spec may override)
# Under a sanitizer the load-time GEMV tuning would time every candidate 10-1000x slow and cache those choices for the
# real build (G198), so the sanitizer runs use the rules.
SANITIZE_ENV = {"CARTHAGE_GEMV_AUTOTUNE": "off"}
TIMEOUTS = {"build": 3600, "lint": 3600, "tests": 7200, "sanitize": 3600, "ab": 900}
KEYS = {"name", "build", "lint", "tests", "sanitize", "ab", "timeouts"}


class SpecError(ValueError):
    pass


def _int(v, what, lo=1):
    if type(v) is not int or v < lo:  # bool is not accepted as an int
        raise SpecError(f"{what} must be an integer >= {lo}")
    return v


def _encodable(x: str) -> bool:
    try:
        x.encode(sys.getfilesystemencoding(), "strict")
        return True
    except UnicodeEncodeError:
        return False


def _env(e, what):
    if not isinstance(e, dict) or not all(isinstance(k, str) and isinstance(v, str) and k and "=" not in k
                                          and "\0" not in k + v and _encodable(k + v) for k, v in e.items()):
        raise SpecError(f"{what} must map variable names (no '=', no NUL) to strings (no NUL)")
    return e


def validate(spec: dict, check_files: bool = True) -> dict:
    """The spec, checked recursively; every optional stage normalised to None when absent."""
    if not isinstance(spec, dict) or set(spec) - KEYS:
        raise SpecError(f"unknown keys {sorted(set(spec) - KEYS) if isinstance(spec, dict) else spec}")
    s = {k: spec.get(k) for k in KEYS}
    if not isinstance(s["name"], str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", s["name"]):
        raise SpecError("name must be a slug [a-z0-9_-], at most 64 characters")
    if s["build"] is not None:
        if not isinstance(s["build"], list) or not s["build"] or not all(
                isinstance(t, str) and re.fullmatch(r"[A-Za-z0-9_./-]+", t) and not t.startswith("-") for t in s["build"]):
            raise SpecError("build must be a non-empty list of make targets")
    if s["lint"] is not None and not isinstance(s["lint"], bool):
        raise SpecError("lint must be true or false")
    if s["tests"] is not None:
        if not isinstance(s["tests"], list) or not s["tests"] or not all(
                isinstance(t, str) and re.fullmatch(r"tests/[A-Za-z0-9_./:\[\]-]+", t) and ".." not in t for t in s["tests"]):
            raise SpecError("tests must be a non-empty list of tests/... paths")
        if check_files:
            for t in s["tests"]:
                if not (ROOT / t.split("::")[0]).is_file():
                    raise SpecError(f"missing test file {t}")
    if s["sanitize"] is not None:
        z = s["sanitize"]
        if not isinstance(z, dict) or set(z) - {"model", "context", "tokens", "tools", "exe"}:
            raise SpecError("sanitize takes model, context, tokens, tools, exe")
        _model(z.get("model"), check_files)
        _int(z.get("context"), "sanitize.context")
        _int(z.get("tokens"), "sanitize.tokens")
        tools = z.get("tools")
        if not isinstance(tools, list) or not tools or not all(isinstance(x, str) for x in tools) \
                or len(set(tools)) != len(tools) or set(tools) - set(SANITIZERS):
            raise SpecError(f"sanitize.tools must be distinct entries of {SANITIZERS}")
        _exe(z.setdefault("exe", "build/carthage-native"), check_files)
    if s["ab"] is not None:
        a = s["ab"]
        if not isinstance(a, dict) or set(a) - {"models", "context", "tokens", "reps", "a", "b", "predict"}:
            raise SpecError("ab takes models, context, tokens, reps, a, b, predict")
        if not isinstance(a.get("models"), list) or not a["models"] or not all(isinstance(m, str) for m in a["models"]) \
                or len(set(a["models"])) != len(a["models"]):
            raise SpecError("ab.models must be a non-empty list of distinct models")
        for m in a["models"]:
            _model(m, check_files)
        _int(a.get("context"), "ab.context")
        _int(a.get("tokens"), "ab.tokens")
        _int(a.get("reps"), "ab.reps", lo=2)
        for arm in ("a", "b"):
            x = a.get(arm)
            if not isinstance(x, dict) or set(x) - {"exe", "env"}:
                raise SpecError(f"ab.{arm} takes exe, env")
            _exe(x.setdefault("exe", "build/carthage-native"), check_files)
            _env(x.setdefault("env", {}), f"ab.{arm}.env")
        p = a.get("predict")
        if p is not None and (not isinstance(p, dict) or set(p) - set(a["models"]) or not all(
                isinstance(v, list) and len(v) == 2 and all(type(x) in (int, float) and math.isfinite(x) for x in v)
                and v[0] < v[1]
                for v in p.values())):
            raise SpecError("ab.predict maps listed models to [low, high] ratio bounds")
    if s["timeouts"] is not None:
        if not isinstance(s["timeouts"], dict) or set(s["timeouts"]) - set(TIMEOUTS):
            raise SpecError(f"timeouts keys must be in {sorted(TIMEOUTS)}")
        for k, v in s["timeouts"].items():
            _int(v, f"timeouts.{k}")
    return s


def _model(m, check_files):
    if not isinstance(m, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", m):
        raise SpecError(f"bad model name {m!r}")
    if check_files and not (MODELS / f"{m}.cbin").is_file():
        raise SpecError(f"missing model {MODELS / m}.cbin")


def _exe(e, check_files):
    if not isinstance(e, str) or not re.fullmatch(r"[A-Za-z0-9_./-]+", e) or ".." in e or e.startswith("/"):
        raise SpecError(f"bad executable path {e!r} (repository-relative)")
    if check_files and not ((ROOT / e).is_file() and os.access(ROOT / e, os.X_OK)):
        raise SpecError(f"missing executable {e}")


def base_env() -> dict:
    keep = "CARTHAGE_GPU_LOCK_HELD"
    return {k: v for k, v in os.environ.items()
            if (not k.startswith("CARTHAGE_") or k == keep) and k != "PYTEST_ADDOPTS"}


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def real_runner(argv, env, timeout):
    """(rc, stdout, stderr); rc 124 when the timeout killed the process group."""
    try:
        p = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             errors="replace",  # undecodable output is a log line, not a crash
                             start_new_session=True)
    except OSError as e:  # a missing / non-executable program is a failed command, not a crash
        return 127, "", f"tier1: cannot run {argv[0]}: {e}"
    try:
        out, err = p.communicate(timeout=timeout)
        return p.returncode, out, err
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:  # it exited between the timeout and the kill
            pass
        out, err = p.communicate()
        return 124, out, err + f"\ntier1: killed after {timeout} s"


def _ms(out: str) -> float | None:
    try:
        v = float(json.loads(out.strip().splitlines()[-1])["ms_per_token"])
    except (ValueError, KeyError, IndexError, TypeError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def _hashes(exes) -> dict:
    return {e: sha256(ROOT / e) for e in exes}


def run(spec: dict, runner, gpu_wrap=lambda a: a, dry_run: bool = False, clock=None) -> dict:
    """The stages in order; a failure skips the rest. spec: validate()'s output. Each stage has one deadline (each
    command gets the time left); the executables a GPU stage runs are hashed at its start and end (after any build:
    a change during the stage fails it); a prediction miss makes the run "model_bug" (exit 1: register it)."""
    import time
    clock = clock or time.monotonic
    env0, tmo = base_env(), {**TIMEOUTS, **(spec["timeouts"] or {})}
    jobs = f"-j{os.cpu_count() or 1}"
    plan = []  # (stage, [(argv, extra env)])
    if spec["build"]:
        plan.append(("build", [(["make", jobs] if spec["build"] == ["all"] else ["make", jobs, *spec["build"]], {})]))
    if spec["lint"]:
        plan.append(("lint", [(["make", "lint"], {})]))
    if spec["tests"]:
        plan.append(("tests", [(gpu_wrap(["python3", "-m", "pytest", "-q", *spec["tests"]]), {})]))
    if spec["sanitize"]:
        z = spec["sanitize"]
        plan.append(("sanitize", [(gpu_wrap(["compute-sanitizer", f"--tool={t}", "--error-exitcode=99", z["exe"],
                                             "decodeprof", f"models/cbin/{z['model']}.cbin", str(z["context"]),
                                             str(z["tokens"])]), SANITIZE_ENV) for t in z["tools"]]))
    if spec["ab"]:
        a = spec["ab"]
        plan.append(("ab", [(gpu_wrap([a[arm]["exe"], "decodeprof", f"models/cbin/{m}.cbin", str(a["context"]),
                                       str(a["tokens"])]), dict(a[arm]["env"]), m, arm)
                            for m in a["models"] for i in range(a["reps"])
                            for arm in (("a", "b") if i % 2 == 0 else ("b", "a"))]))
    stages, failed, bug = [], False, False
    for name, cmds in plan:
        st = {"stage": name, "commands": [{"argv": c[0], "env": c[1]} for c in cmds]}
        stages.append(st)
        if dry_run:
            st["status"] = "planned"
            continue
        if failed:
            st["status"] = "skipped"
            continue
        deadline = clock() + tmo[name]
        exes = sorted({c[0][0] if name == "ab" else c[0][3] for c in cmds}) if name in ("ab", "sanitize") else []
        before = _hashes(exes)
        if exes:
            st["exe_sha256"] = before
        st["load_before"], st["status"], st["log"] = os.getloadavg()[0], "pass", []
        samples = {}
        for c in cmds:
            left = deadline - clock()
            rc, out, err = runner(c[0], {**env0, **c[1]}, left) if left > 0 else (124, "", "tier1: stage deadline")
            entry = {"argv": c[0], "env": c[1], "rc": rc, "output": out + err}
            st["log"].append(entry)
            if name == "ab":
                v = _ms(out) if rc == 0 else None
                entry["ms"] = v
                if v is None:
                    st["status"], st["error"] = "fail", f"{c[2]} arm {c[3]}: no valid sample"
                    break
                samples.setdefault(c[2], {"a": [], "b": []})[c[3]].append(v)
            elif rc != 0 or (name == "sanitize" and not CLEAN.search(out + err)):
                st["status"] = "fail"
                break
        if exes and _hashes(exes) != before:
            st["status"], st["error"] = "fail", "an executable changed during the stage"
        if name == "ab" and st["status"] == "pass":
            st["models"] = {m: _verdict(t, spec["ab"].get("predict", {}).get(m)) for m, t in samples.items()}
            bug = any(v.get("in_prediction") is False for v in st["models"].values())
        st["load_after"] = os.getloadavg()[0]
        failed = st["status"] == "fail"
    status = "dry_run" if dry_run else "fail" if failed else "model_bug" if bug else "pass"
    return {"status": status, "stages": stages}


def _verdict(t: dict, predict) -> dict:
    ma, mb = statistics.median(t["a"]), statistics.median(t["b"])
    noise = max(max(t["a"]) - min(t["a"]), max(t["b"]) - min(t["b"]))
    r = {"a": t["a"], "b": t["b"], "median_a": ma, "median_b": mb, "ratio": mb / ma, "noise_ms": noise,
         "verdict": "faster" if ma - mb > 2 * noise else "slower" if mb - ma > 2 * noise else "equal"}
    if predict:
        r["in_prediction"] = predict[0] <= r["ratio"] <= predict[1]
    return r


def split(spec: dict) -> tuple[dict, dict]:
    """(the CPU stages: build / lint, run BEFORE the GPU lock - the Makefile refuses to rebuild under a measurement;
    the GPU stages: tests / sanitize / ab, run under it)."""
    return ({**spec, "tests": None, "sanitize": None, "ab": None}, {**spec, "build": None, "lint": None})


def merge_runs(a: dict, b: dict) -> dict:
    st = [x["status"] for x in (a, b)]
    status = "fail" if "fail" in st else "model_bug" if "model_bug" in st else "pass"
    return {"status": status, "stages": a["stages"] + b["stages"]}


def scrub_paths(text: str) -> str:
    """N5 G403: the repository's and the home directory's absolute paths out of a committed log (as the E2E records)."""
    return text.replace(str(ROOT), "<repo-root>").replace(str(Path.home()), "<home>")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="one deterministic Tier 1 run per lever")
    ap.add_argument("spec", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cpu-result", type=Path, help=argparse.SUPPRESS)  # internal: the CPU stages' result
    a = ap.parse_args(argv)
    try:
        raw = a.spec.read_bytes()
        spec = validate(json.loads(raw))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, SpecError) as e:
        print(json.dumps({"status": "invalid_spec", "error": str(e)}))
        return 2
    gpu = spec["tests"] or spec["sanitize"] or spec["ab"]
    cpu_spec, gpu_spec = split(spec)
    cpu_r = None
    if a.cpu_result:  # the re-executed process under the lock: the CPU stages already ran
        cpu_r = json.loads(a.cpu_result.read_text())
        a.cpu_result.unlink()
        spec = gpu_spec
    elif gpu and not a.dry_run:
        sys.path.insert(0, str(ROOT / "tools"))
        import measuring_lock
        if not measuring_lock._nested():  # one lock for the GPU stages, verified by the lock tool itself
            cpu_r = run(cpu_spec, real_runner)  # build / lint first, outside the lock
            if cpu_r["status"] == "pass":
                OUT.mkdir(parents=True, exist_ok=True)
                tmp = OUT / f".cpu-{spec['name']}-{os.getpid()}.json"
                tmp.write_text(json.dumps(cpu_r))
                os.execvp(sys.executable, [sys.executable, str(ROOT / "tools/measuring_lock.py"), "run", "--",
                                           sys.executable, str(Path(__file__).resolve()), *argv,
                                           "--cpu-result", str(tmp)])
            spec = gpu_spec  # the CPU stages failed: the GPU stages are reported skipped below
    git = lambda *c: subprocess.run(["git", *c], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    prov = {"spec": str(a.spec), "spec_sha256": hashlib.sha256(raw).hexdigest(), "head": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "untracked": sum(1 for x in git("status", "--porcelain", "--untracked-files=all").splitlines()
                             if x.startswith("?? "))}
    if gpu and not a.dry_run:
        q = real_runner(["nvidia-smi", "--query-gpu=name,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu",
                         "--format=csv,noheader"], base_env(), 60)
        prov["gpu_before"] = q[1].strip()
    if cpu_r is not None and cpu_r["status"] != "pass":
        rest = {"status": "fail", "stages": [{"stage": n, "status": "skipped"} for n in ("tests", "sanitize", "ab")
                                             if spec[n]]}
        body = merge_runs(cpu_r, rest)
    else:
        body = run(spec, real_runner, dry_run=a.dry_run)
        if cpu_r is not None:
            body = merge_runs(cpu_r, body)
    r = {"name": spec["name"], **body, "provenance": prov}
    if a.dry_run:
        print(json.dumps(r, indent=1))
        return 0
    base = OUT / spec["name"] / datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d, n = base, 1
    while True:  # collision-safe: mkdir is atomic
        try:
            d.mkdir(parents=True)
            break
        except FileExistsError:
            n += 1
            d = base.with_name(f"{base.name}-{n}")
    for s in r["stages"]:  # the complete output of every command, one file per stage; the summary keeps the tail
        (d / f"{s['stage']}.log").write_text(scrub_paths("".join(f"$ {' '.join(e['argv'])}  (env {e['env']}) rc={e['rc']}\n"
                                                     f"{e['output']}\n" for e in s.get("log", []))
                                             or f"{s['stage']}: {s['status']} (no command ran)\n"))
        for e in s.get("log", []):
            e["output"] = e["output"][-2000:]
    (d / "summary.json").write_text(scrub_paths(json.dumps(r, indent=1)) + "\n")
    short = {"name": r["name"], "status": r["status"], "results": str(d.relative_to(ROOT)),
             "stages": [{k: s[k] for k in ("stage", "status", "error") if k in s} | (
                 {"models": {m: {k: v[k] for k in ("ratio", "verdict", "noise_ms", "in_prediction") if k in v}
                             for m, v in s["models"].items()}} if "models" in s else {}) for s in r["stages"]]}
    print(json.dumps(short, indent=1))
    return 0 if r["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
