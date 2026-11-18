"""Guard against rebuilding binaries while they are being measured (2026-10-04: a `make` during gate v2 mixed two
binaries into one run) AND against a second GPU job (B18, 2026-10-14). Benchmark drivers run under
`measuring_lock.py run -- ...` (the Makefile's `test` target does this for every GPU binary); the Makefile refuses to rebuild them while a LIVE process holds it (stale entries of
dead PIDs are ignored and removed).

B18: the lock is EXCLUSIVE and MACHINE-WIDE (one GPU): an flock on LOCKDIR/gpu.lock, so a second holder is REFUSED
(not merely registered), and it lives outside the repo, so a git worktree's copy of this tool sees the main tree's
measurements (the old build/.measuring was per checkout). Children of a holder inherit CARTHAGE_GPU_LOCK_HELD and nest
(a chain holding the lock runs run.py / gate_v2, which take it again) - the variable names the holder's PID, and
nesting is honoured only while that PID is a live ancestor holding the lock.

  python3 tools/measuring_lock.py check            exit 1 (with the holders) if a live measurement holds the lock
  python3 tools/measuring_lock.py run -- CMD ...   take the lock atomically, run CMD, release; exit 75 if busy or
                                                   if a process outside the lock is on the GPU (N5 G401)
"""
import contextlib
import fcntl
import os
import signal
import subprocess
import time
import sys
from pathlib import Path

# Outside the repo (so every git worktree sees the same lock) and user-owned. NOT host-wide across users: Codex MK1 r1 #1
# (a second user) was first answered with a world-writable /tmp dir, which r2 showed opens symlink / umask / sticky-bit
# attacks (r2 #1 #2 #4 #5); this machine has ONE user, so a private directory is the safer choice (documented limit).
LOCKDIR = Path(os.environ.get("CARTHAGE_LOCKDIR", Path.home() / ".cache" / "carthage" / "measuring"))
HELD = "CARTHAGE_GPU_LOCK_HELD"
BUSY = 75  # EX_TEMPFAIL


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _ancestors(pid=None):
    """PIDs of this process's ancestors (via /proc/<pid>/stat)."""
    out, p = [], os.getppid() if pid is None else pid
    while p > 1:
        out.append(p)
        try:
            p = int(Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return out


def _nested():
    """True iff CARTHAGE_GPU_LOCK_HELD names a LIVE ANCESTOR that holds the lock (Codex MK1 r1 #2: a boolean env var
    survives in a detached child after its holder exited). A nested child that enters while its ancestor lives and
    then outlives it registers as "nested-of <holder>", and the holder releases the flock only after it has gone
    (N5 G40; it closed Codex MK1 r2 #3's known limit without handing the locked fd down)."""
    try:
        pid = int(os.environ.get(HELD, ""))
    except ValueError:
        return False
    return pid in _ancestors() and _alive(pid) and (LOCKDIR / str(pid)).exists()


def holders():
    out = []
    for f in LOCKDIR.glob("*") if LOCKDIR.exists() else []:
        try:
            pid = int(f.name)
        except ValueError:
            continue
        if _alive(pid):
            out.append((pid, f.read_text().strip()))
        else:
            f.unlink(missing_ok=True)
    return out


class Busy(RuntimeError):
    pass


def _tree(path):
    """The git tree a directory belongs to: its nearest ancestor holding a .git entry (a directory in the main
    checkout, a file in a worktree), or None."""
    for d in (path, *path.parents):
        if (d / ".git").exists():
            return d
    return None


def _same_tree(pid):
    """N35 G611 (b): True when holder pid runs from the tree this check runs in, or when that cannot be told (an
    unregistered holder, an unreadable cwd): a build is refused only for a measurement that uses this tree's build/."""
    try:
        theirs = _tree(Path(f"/proc/{int(pid)}/cwd").resolve(strict=True))
    except (ValueError, OSError):
        return True
    mine = _tree(Path.cwd().resolve())
    return theirs is None or mine is None or theirs == mine


def power_state():
    """BW1 2026-10-16: the CPU energy preference changes DRAM bandwidth by 20-25% (HWP down-clocks memory-stalled cores
    under balance_performance) and is NOT part of the hwprofile key - so every GPU job logs it and warns off-standard.
    Standard (docs/MACHINE_CONFIG.md): EPP 'performance' on every CPU."""
    try:
        epps = sorted({p.read_text().strip() for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/energy_performance_preference")})
    except OSError:
        epps = []
    try:
        prof = Path("/etc/tuned/active_profile").read_text().strip()
    except OSError:
        prof = "unknown"
    return prof, epps


def log_power(what):
    prof, epps = power_state()
    msg = f"POWER: tuned={prof} EPP={','.join(epps) or 'unknown'} ({what})"
    if epps != ["performance"]:
        msg += " - WARNING: not the standard EPP 'performance' (DRAM bandwidth ~20-25% lower; docs/MACHINE_CONFIG.md)"
    print(msg, file=sys.stderr, flush=True)


def _descends_from(pid, root):
    """pid is root or one of its descendants (/proc parent chain)."""
    for _ in range(64):
        if pid == root:
            return True
        try:
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            return False
        if pid <= 1:
            return False
    return False


def _group(pgid):
    """PIDs whose process group is pgid (/proc; a member reparented to init still counts)."""
    out = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                if int((d / "stat").read_text().rsplit(")", 1)[1].split()[2]) == pgid:
                    out.append(int(d.name))
            except (OSError, ValueError, IndexError):
                pass
    return out


def _run(cmd, grace=30.0):
    """N5 G153: run CMD as the lock's child and return its exit status; the lock is released only after it exits.
    queue 19 (2026-11-04): `timeout 7200 measuring_lock.py run -- compute-sanitizer ...` - SIGTERM ended this process
    at once (default action), its flock was released and the next step started while the sanitizer was still tearing
    down on the GPU (cudaMalloc out of memory). The child runs in its own session; SIGTERM / SIGINT / SIGHUP are
    forwarded to its process group (the handlers exist before the child does), the group gets SIGKILL when it has not
    gone grace seconds after the first signal, and after a signal this process returns only when no member of the
    group is left, so a signalled holder does not hand over a busy GPU (bounded: a member still there 30 s after
    SIGKILL, stuck in the kernel, gets a warning and the lock is released). Limit: the group is found by its ID (/proc); Linux never reuses a PID while it is a live group's ID,
    so a stranger can match only if the PIDs wrap between the group emptying and the next 0.2 s scan.
    The signals stay blocked after the child exits (the caller exits next)."""
    sigs = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    got, kid = [], []

    def forward(sig, _frame):
        got.append((time.monotonic(), sig))
        if kid:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(kid[0].pid, sig)

    for s in sigs:  # before the child exists: no window in which a signal ends this process first (Codex G153 r1 #3)
        signal.signal(s, forward)
    child = subprocess.Popen(cmd, start_new_session=True)
    kid.append(child)
    if got:  # a signal that came while the child was being created: replay it (Codex G153 r2 #3)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, got[-1][1])
    killed = False

    def kill_late():  # the group has had grace seconds since the first signal (Codex G153 r1 #1: CMD may ignore it)
        nonlocal killed
        if got and not killed and time.monotonic() - got[0][0] > grace:
            killed = True
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)

    def stuck():  # SIGKILL did not end it within 30 s (a process in the kernel): warn and stop waiting, never hang
        if got and time.monotonic() - got[0][0] > grace + 30:
            print(f"measuring_lock: process group {child.pid} still has {_group(child.pid)} after SIGKILL - the GPU may "
                  "be busy", file=sys.stderr, flush=True)
            return True
        return False

    rc = None
    while rc is None:
        try:
            rc = child.wait(timeout=0.2)
        except subprocess.TimeoutExpired:
            kill_late()
            if stuck():  # Codex G153 r2 #2: the command itself may be the stuck one
                rc = -signal.SIGKILL
    signal.pthread_sigmask(signal.SIG_BLOCK, sigs)  # from here no handler runs, so `got` is final (Codex G153 r1 #4)
    while got and _group(child.pid) and not stuck():
        kill_late()
        time.sleep(0.2)
    return rc


_PROBE = []


def _gpu_probe():
    """tools/gpu_probe.py, loaded once by path (this module runs as a script and as tools.measuring_lock)."""
    if not _PROBE:
        import importlib.util
        spec = importlib.util.spec_from_file_location("gpu_probe", Path(__file__).resolve().parent / "gpu_probe.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _PROBE.append(mod)
    return _PROBE[0]


def _watch_foreign(what, stop, seen):
    """2026-10-18: another project's cron used the GPU during a timing run (seo-sensei weekly refresh, 06:17-06:24) and
    nothing noticed - the lock only orders OUR jobs. While the lock is held, every GPU compute process that is not the
    holder or its descendant is reported at once (stderr + LOCKDIR/contamination.log): such a run is contaminated.
    Polled every 0.5 s through NVML (N5 G133; it was a 2 s nvidia-smi spawn)."""
    import threading  # noqa: F401 - documented dependency of the caller
    me = os.getpid()
    while True:  # probe first, then every 2 s: a run shorter than one interval is watched too
        try:  # N5 G133: NVML in-process (~1 ms; nvidia-smi only as gpu_probe's fallback, which raises on a failure)
            out = [str(p) for p in _gpu_probe().compute_pids()]
        except Exception as exc:  # noqa: BLE001 - no nvidia-smi: say so, a silent stop would read as "clean"
            print(f"measuring_lock: GPU contamination watch disabled ({type(exc).__name__}: {exc})",
                  file=sys.stderr, flush=True)
            return
        for p in out:
            if p.isdigit() and int(p) not in seen and not _descends_from(int(p), me):
                seen.add(int(p))
                try:
                    cmd = Path(f"/proc/{p}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")[:200]
                except OSError:
                    cmd = "?"
                msg = f"GPU CONTAMINATION: foreign compute process pid {p} ({cmd}) while the lock is held by: {what}"
                print(msg, file=sys.stderr, flush=True)
                with open(LOCKDIR / "contamination.log", "a") as f:
                    f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
        if stop.wait(0.5):
            return


def occupied(wait=5.0):
    """N5 G401: the foreign compute processes on the GPU, [(pid, cmdline)], before a top-level `run` starts its command.
    2026-11-15: another project's weekly cron held 768 MiB when queue n32z started; the 30B was refused at load, and a
    smaller model would have been timed beside it. Polled for `wait` seconds so a process of the previous step that is
    still exiting does not refuse the next one. No probe (no NVML, no nvidia-smi): [] - the watch reports that."""
    me, end = os.getpid(), time.monotonic() + wait
    while True:
        try:
            pids = [int(p) for p in _gpu_probe().compute_pids() if not _descends_from(int(p), me)]
        except Exception:  # noqa: BLE001 - _watch_foreign prints the reason
            return []
        if not pids or time.monotonic() >= end:
            break
        time.sleep(0.5)
    out = []
    for p in pids:
        try:
            cmd = Path(f"/proc/{p}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")[:200]
        except OSError:
            cmd = "?"
        out.append((p, cmd))
    return out


@contextlib.contextmanager
def measuring(what):
    """Hold the machine-wide GPU lock for the block. Nested inside a holder (CARTHAGE_GPU_LOCK_HELD=1): register only.
    Raises Busy (a RuntimeError) when another live process holds it."""
    LOCKDIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = nfd = None
    if _nested():  # N5 G40 / Codex c3 #1: share nested.lock with the holder's other nested jobs
        nfd = os.open(LOCKDIR / "nested.lock", os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW, 0o600)
        fcntl.flock(nfd, fcntl.LOCK_SH)  # blocks only while a holder drains its nested jobs before releasing
        if not _nested():  # that holder released while we waited: not nested any more, take the lock ourselves
            fcntl.flock(nfd, fcntl.LOCK_UN)
            os.close(nfd)
            nfd = None
    if nfd is None:
        fd = os.open(LOCKDIR / "gpu.lock", os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise Busy("GPU BUSY: " + ("; ".join(f"pid {p} ({w})" for p, w in holders()) or "lock held")) from None
    f = LOCKDIR / str(os.getpid())
    prev = os.environ.get(HELD)
    stop, seen, th = None, set(), None
    try:  # everything after the flock: always released (Codex MK1 r1 #5)
        f.write_text(what if fd is not None else f"nested-of {os.environ.get(HELD, '')}: {what}")
        if fd is not None:
            log_power(what)  # top-level holder only (nested jobs share the state)
            os.environ[HELD] = str(os.getpid())  # children nest while THIS process holds it
            import threading
            stop = threading.Event()
            th = threading.Thread(target=_watch_foreign, args=(what, stop, seen), daemon=True)
            th.start()
        yield
    finally:
        if th is not None and stop is not None:  # created together
            stop.set()
            th.join(timeout=15)
            if seen:
                print(f"GPU CONTAMINATION SUMMARY: {len(seen)} foreign compute process(es) ran during: {what} - "
                      f"treat its timings as contaminated ({LOCKDIR / 'contamination.log'})", file=sys.stderr, flush=True)
        if prev is None:
            os.environ.pop(HELD, None)
        else:
            os.environ[HELD] = prev
        f.unlink(missing_ok=True)
        if nfd is not None:
            fcntl.flock(nfd, fcntl.LOCK_UN)
            os.close(nfd)
        if fd is not None:  # N5 G40: never release while a nested job of this holder still runs (they hold nested.lock)
            nx = os.open(LOCKDIR / "nested.lock", os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW, 0o600)
            try:
                fcntl.flock(nx, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("measuring_lock: waiting for nested holders that outlived their parent", file=sys.stderr, flush=True)
                fcntl.flock(nx, fcntl.LOCK_EX)
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
            fcntl.flock(nx, fcntl.LOCK_UN)
            os.close(nx)


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        h = holders()
        if not _nested() and (LOCKDIR / "gpu.lock").exists():  # round-2 K8: the check-then-act window
            fd = os.open(LOCKDIR / "gpu.lock", os.O_RDONLY | os.O_NOFOLLOW)
            try:
                # Build checks are readers: parallel Make targets may check concurrently. Measurements take LOCK_EX,
                # so a shared nonblocking lock still refuses every real measurement without build-vs-build false hits.
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                fcntl.flock(fd, fcntl.LOCK_UN)
                h = []  # free flock: no measurement runs, so a marker is a dead holder's whose PID was reused
            except BlockingIOError:
                h = h or [("?", "lock held (holder not yet registered)")]
            finally:
                os.close(fd)
        h = [(p, w) for p, w in h if _same_tree(p)]  # N35 G611 (b): another tree's measurement does not block
        if h:
            sys.exit("REFUSING TO REBUILD: a measurement is using build/ binaries: " +
                     "; ".join(f"pid {p} ({w})" for p, w in h) + ". Wait, or build to a separate path.")
    elif len(sys.argv) > 3 and sys.argv[1] == "run" and sys.argv[2] == "--":
        try:
            with measuring("run: " + " ".join(sys.argv[3:])[:200]):
                # G401: a top-level run refuses an occupied GPU (CARTHAGE_GPU_SHARED=1: run beside it, contaminated)
                top = os.environ.get(HELD) == str(os.getpid())  # set by measuring() for the holder; nested: its siblings are not foreign
                occ = occupied() if top and os.environ.get("CARTHAGE_GPU_SHARED") != "1" else []
                if occ:
                    raise Busy("GPU OCCUPIED by a process outside the lock: " +
                               "; ".join(f"pid {p} ({c.strip()})" for p, c in occ) + ". Wait for it, or "
                               "CARTHAGE_GPU_SHARED=1 for an untimed run.")
                sys.exit(_run(sys.argv[3:]))
        except Busy as e:
            print(e, file=sys.stderr)
            sys.exit(BUSY)
    else:
        sys.exit(__doc__)
