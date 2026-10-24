"""One-time exact migration (P4-1a, DESIGN §2.3, §11 S7): detected facts + every pre-Phase-4 constant file verbatim.

  python3 -m hwprofile.migrate [--check]
Writes tools/hardware_profiles/<machine>.v2.json. Legacy constants are copied as parsed JSON with the source file's
sha256; Profile.legacy(stem) returns exactly that data (verified by --check against the files, byte-for-byte after
canonical re-serialisation). No measurement metadata is invented for them.
"""
import hashlib
import json
import sys
from datetime import date

from . import PROFILE_VERSION, PROFILES, ROOT, canonical, load
from . import detect

LEGACY_FILES = sorted([*(ROOT / "tools").glob("*constants*.json"), *(ROOT / "tools").glob("hardware_gtx1650*.json"),
                       ROOT / "tools/hardware_profiles/gtx1650_i7-10750H.json"])
OUT = PROFILES / "gtx1650_i7-10750H.v2.json"


def laptop_identity():
    """The identity of the machine the legacy constants were measured on (its frozen v2 profile)."""
    if not OUT.exists():  # round-2 X9: never silently build the laptop an empty (legacy-free) profile
        raise SystemExit(f"{OUT} is missing - it identifies the machine the legacy constants belong to; restore it from git")
    return json.loads(OUT.read_text())["fingerprint"]["identity"]


def build():
    snap = detect.snapshot()
    fp = detect.fingerprint(snap)
    st = detect.static_profile(snap)
    # FOUND_ISSUES M1: the legacy constants (bandwidths, fitted coefficients, overheads) and the placement budgets are
    # THIS laptop's measurements - copied only when the detected machine IS that laptop. Any other machine gets none:
    # its cost models then refuse (no legacy block) until its own probes / calibration exist, instead of silently using
    # the GTX 1650's numbers.
    same = fp["identity"] == laptop_identity()
    legacy = {}
    for f in (LEGACY_FILES if same else []):
        raw = f.read_bytes()
        legacy[f.stem] = {"source": str(f.relative_to(ROOT)), "sha256": hashlib.sha256(raw).hexdigest(),
                          "provenance": "legacy-constant", "scope": "certified-scenarios",
                          "text": raw.decode(), "data": json.loads(raw)}  # verbatim text kept (Codex 19 #11)
    # 4 GB-era placement defaults of THIS machine (P4-1b batch E): kept verbatim as legacy policy so the Python runtime /
    # server behave identically here; machines without them derive their placement (runtime/hw.py).
    st["policy"] = dict(st["policy"])  # a copy: the snapshot's policy dict also feeds the fingerprint (keyed)
    if same:
        st["policy"]["placement"] = {"python_moe_vram_budget_mib": 3000, "serve.qwen2.5-7b-python.vram_budget_mib": 2600,
                                     "serve.olmoe-1b-7b.vram_budget_mib": 3000, "_provenance": "legacy-policy"}
    prov = {k: "detected" for k in ("devices", "memory_tiers", "links")}
    prov["policy"] = "declared"
    mid = "laptop-gtx1650-i7-10750H" if same else "machine-" + hashlib.sha256(
        json.dumps(fp["identity"], sort_keys=True).encode()).hexdigest()[:12]
    return {"profile_version": PROFILE_VERSION, "machine_id": mid, "created": str(date.today()),
            "fingerprint": {k: fp[k] for k in ("identity", "software", "policy", "conditions")},
            **st, "measured": {}, "legacy": legacy, "provenance": prov}


def check(path=OUT):
    prof = load(path)
    bad = []
    for f in LEGACY_FILES:
        blk = prof.data["legacy"][f.stem]
        if blk["text"].encode() != f.read_bytes():  # byte-exact, not just semantically equal
            bad.append(f.name + " (bytes)")
        if canonical(prof.legacy(f.stem)) != canonical(json.loads(blk["text"])):
            bad.append(f.name + " (parsed)")
        if prof.data["legacy"][f.stem]["sha256"] != hashlib.sha256(f.read_bytes()).hexdigest():
            bad.append(f.name + " (sha256)")
    return bad


if __name__ == "__main__":
    # --out NAME: a second cached profile next to the default (e.g. the 3600 cap step, item 12a); resolve() picks the
    # one whose policy key matches the declared VRAM_KILL_MB, so profiles of different caps coexist.
    out = OUT
    if laptop_identity() is not None and detect.fingerprint(detect.snapshot())["identity"] != laptop_identity():
        out = PROFILES / "machine-local.v2.json"  # M1: another machine never overwrites the laptop's profile by default
    if "--out" in sys.argv:
        i = sys.argv.index("--out") + 1
        name = sys.argv[i] if i < len(sys.argv) and sys.argv.count("--out") == 1 else ""
        if "/" in name or not name.endswith(".v2.json") or PROFILES / name == OUT:  # Codex: never the default file
            sys.exit("--out takes a bare file name ending in .v2.json, other than the default profile")
        out = PROFILES / name
    if "--check" in sys.argv:
        bad = check(out)
        print("legacy migration exact" if not bad else f"MISMATCH: {bad}")
        sys.exit(1 if bad else 0)
    if out.exists() and "--force" not in sys.argv:
        sys.exit(f"{out} exists (use --force to regenerate)")
    data = build()
    out.write_text(json.dumps(data, indent=1, sort_keys=True))
    print("wrote", out, "with", len(data["legacy"]), "legacy files", "(this laptop)" if data["legacy"] else
          "(a different machine: no legacy constants - run its probes / calibration)")
