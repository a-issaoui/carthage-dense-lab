"""The format study's GPU part, under tools/measuring_lock.py (one holder for the whole queue):
  1. Level B (G544's runs: five held-out tasks in the serve schedule + unique rows) through build/carthage-native
     tfdump for NEW, then for OLD (kat-dev.cbin) on the same binary: the format is the only difference.
  2. decode at 4,096: `session`, ABBA over OLD / NEW, each load a 12-row warm-up then two rows of 4,031 prompt rows
     and 129 greedy tokens (the levers queue's timed rows), the server's default expert fit (CARTHAGE_EXPERT_GPU_MB auto).
Scoring is CPU work after the lock (q35_gguf_levelb.py score with NATIVE_DIR pointed here).

    python3 tools/measuring_lock.py run -- python3 gpu_queue.py NEW.cbin OUTDIR MORE_MIB [--dry]
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("<repo-root>")
N35 = ROOT / "research/n5/results/n35"
sys.path[:0] = [str(N35 / "p11"), str(N35 / "sens"), str(N35 / "p12"), str(ROOT / "tests"), str(ROOT / "tools"), str(ROOT)]
OLD = Path("/models/carthage-archive/cbin-kat-dev/kat-dev.cbin")
MORE_MIB = 0
G544_RUNS = "movefn:serve,roman:serve,undo:serve,unique:serve,weekdays:serve,unique:rows"


def stamp(log, msg: str) -> None:  # noqa: ANN001
    import q35_real as R
    line = f"== {time.strftime('%T')} {msg} host {json.dumps(R.host())} smi {json.dumps(R.smi())}"
    print(line, flush=True)
    log.write(line + "\n")
    log.flush()


def levelb(model: Path, out: Path, dry: bool) -> None:
    import q35_levelb_native as LB
    import q35_real as R
    R.MODEL = model
    out.mkdir(parents=True, exist_ok=True)
    runs = "unique:serve" if dry else G544_RUNS
    sys.argv = ["q35_levelb_native.py", "native", "--scratch", str(out), "--tag", "levers", "--runs", runs]
    LB.main()


WIDE = 32768  # G626 (a): the wider window; its K/V is (WIDE - 24,576) * 20,480 B = 160 MiB more [calc]


def decode(models: dict, order: list, out: Path, dry: bool, max_len: int = 0, less_mib: int = 0) -> list:
    """max_len: the window (default the plan's 24,576); less_mib: MiB the wider window's K/V takes from the same
    device target, so it comes out of the expert cache as it does when served."""
    import q35_p12_queue as p12
    import q35_real as R
    ids = p12.prompt_ids()
    max_len = max_len or p12.MAX_LEN
    rows = [12] + ([64] if dry else [4031, 4031, p12.MAX_LEN - p12.TOKENS])  # the last row decodes at the native context (G753)
    if max_len > p12.MAX_LEN and not dry:
        rows.append(min(len(ids), max_len - p12.TOKENS))  # the prompt has 30,813 ids: the longest row it gives
    assert len(ids) >= max(rows), (len(ids), rows)
    lines = [f"G {p12.TOKENS} " + " ".join(str(i) for i in ids[:n]) for n in rows]
    res = []
    # the served fit: one device target for both files (levers' 1,690 MiB of room above the old file's load), so the
    # new file's MORE_MIB more resident [calc: the two headers' non-expert tensor bytes] comes out of the expert cache
    room = {"old": 1690 - less_mib, "new": 1690 - MORE_MIB - less_mib}
    for i, arm in enumerate(order):
        t_q = time.time()
        while (os.getloadavg()[0] > 2.0 or subprocess.run(["pgrep", "-f", "[p]ytest"], capture_output=True).returncode == 0) and time.time() - t_q < 1800:  # timed rows on a quiet host (N5 G40)
            time.sleep(15)
        env = R.native_env()
        env["CARTHAGE_EXPERT_GPU_MB"] = "auto"
        env["CARTHAGE_TEST_EXPERT_FIT_MIB"] = str(room[arm])
        t0 = time.perf_counter()
        p = subprocess.run([str(p12.EXE), "session", str(models[arm]), "1", str(max_len), "512"],
                           input="\n".join(lines) + "\n", capture_output=True, text=True, env=env, timeout=3600)
        (out / f"decode{max_len if max_len != p12.MAX_LEN else ''}_{i}_{arm}.stderr").write_text(p.stderr)
        got = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
        got = [o for o in got if "t" in o]
        if p.returncode != 0 or len(got) != len(lines):
            raise RuntimeError(f"decode {arm}: rc {p.returncode}, {len(got)} of {len(lines)} rows")
        stats = [{**p12.row_stats(o, n), "tok": o["tok"]} for o, n in zip(got, rows, strict=True)]
        res.append({"arm": arm, "visit": i, "seconds": round(time.perf_counter() - t0, 1), "ne1": p12.ne1_load(p.stderr),
                    "ne1_counters": p12.ne1_counters(p.stderr),
                    "rows": [{k: v for k, v in s.items() if k != "tok"} for s in stats],
                    "tok": [s["tok"] for s in stats], "host": R.host(), "load_before": os.getloadavg()[0], "room_mib": room[arm], "max_len": max_len})
        print(json.dumps({k: v for k, v in res[-1].items() if k != "tok"}), flush=True)
    return res


def launches(models: dict, out: Path) -> dict:
    """Kernel launches per decoded token for each file (G749): two traced loads, `G 9` and `G 33` of a 64-row prompt;
    the load and the prompt pass cancel. After `decode`, so no traced load tunes a GEMV shape."""
    import nsys_counts as NC
    import q35_p12_queue as p12
    import q35_real as R
    ids = p12.prompt_ids()[:64]
    res = {}
    for arm, model in models.items():
        c = {}
        for n in (9, 33):
            rep_ = str(out / f"nsys_{arm}_{n}")
            env = R.native_env()
            env["CARTHAGE_EXPERT_GPU_MB"] = "auto"
            p = subprocess.run(NC.profile_argv(rep_, [str(p12.EXE), "session", str(model), "1", str(p12.MAX_LEN), "512"]),
                               input=f"G {n} " + " ".join(str(i) for i in ids) + "\n", capture_output=True, text=True,
                               env=env, timeout=1800)
            tune = NC.gemv_tune_calc(p.stderr)
            if p.returncode != 0 or tune["timed_shapes"] or tune["timed_band8_shapes"]:
                raise RuntimeError(f"launches {arm} {n}: rc {p.returncode}, tuned {tune['timed_shapes']}")
            c[n] = NC.count_report(rep_ + ".nsys-rep", allow_none=False)
        res[arm] = NC.per_token(c[9], c[33], 24)
        print(json.dumps({"launches": arm, **{k: v for k, v in res[arm].items() if not isinstance(v, dict)}}), flush=True)
    return res


def main() -> int:
    global MORE_MIB
    new, out, MORE_MIB = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    dry = "--dry" in sys.argv
    assert os.environ.get("CARTHAGE_GPU_LOCK_HELD"), "run under tools/measuring_lock.py"
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "queue.log", "a")
    stamp(log, f"start new={new.name} dry={dry}")
    if not (out / "new/levelb_native_levers.json").exists() or dry:
        levelb(new, out / "new", dry)
        stamp(log, "levelb new done")
    if not dry and not (out / "old/levelb_native_levers.json").exists():
        levelb(OLD, out / "old", dry)
        stamp(log, "levelb old done")
    if not (out / "decode.json").exists() or dry:
        res = decode({"old": OLD, "new": new}, ["old", "new"] if dry else ["old", "new", "new", "old"], out, dry)
        (out / "decode.json").write_text(json.dumps(res, indent=1) + "\n")
        stamp(log, "decode done")
    if not (out / "window.json").exists() or dry:  # G626 (a): the new file at the 32,768 window, same device target
        res = decode({"new": new}, ["new"], out, dry, WIDE, (WIDE - 24576) * 20480 // 1048576)
        (out / "window.json").write_text(json.dumps(res, indent=1) + "\n")
        stamp(log, "window done")
    if not dry and not (out / "launches.json").exists():
        (out / "launches.json").write_text(json.dumps(launches({"old": OLD, "new": new}, out), indent=1) + "\n")
        stamp(log, "launches done")
    stamp(log, "end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
