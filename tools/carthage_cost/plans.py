"""Write PREFIX.plan.json for every capture in research/n5/cost/captures.json: build/carthage-native plan MODEL ROWS
[long], run with the capture's environment over the defaults (every inherited CARTHAGE_* knob dropped). GPU: run under
tools/measuring_lock.py.

  python3 tools/carthage_cost/plans.py [--force] [MANIFEST]   (existing plans are kept unless --force; MANIFEST, default
  research/n5/cost/captures.json, may be a spec file of captures still to run: carthage_cost predict reads the same)"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from carthage_cost.data import CAPTURES, captures, prefix  # noqa: E402

LOCK_VARS = ("CARTHAGE_GPU_LOCK_HELD", "CARTHAGE_LOCKDIR")


def plan(c: dict) -> str:
    # every inherited engine knob is dropped, not only the ones a capture names (Codex cc r2 #3): the capture's env is
    # its whole difference from the defaults; the lock's own variables stay (tools/measuring_lock.py)
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k in LOCK_VARS} | c["env"]
    cmd = [str(ROOT / "build/carthage-native"), "plan", str(ROOT / "models/cbin" / f"{c['model']}.cbin"), str(c["rows"])]
    r = subprocess.run(cmd + (["long"] if c["long"] else []), env=env, capture_output=True, text=True, timeout=600)
    if r.returncode:
        raise RuntimeError(f"{c['capture']}: plan failed (rc {r.returncode}): {r.stderr[-500:]}")
    json.loads(r.stdout)  # a plan, or refuse to write it
    return r.stdout


def main(argv: list[str]) -> int:
    force = argv[:1] == ["--force"]
    rest = argv[1:] if force else argv
    for c in captures(Path(rest[0]) if rest else CAPTURES):
        out = Path(f"{prefix(c)}.plan.json")
        if force or not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)  # a spec manifest's captures are not run yet (E90)
            out.write_text(plan(c))
            print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
