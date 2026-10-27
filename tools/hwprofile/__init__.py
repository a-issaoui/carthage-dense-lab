"""Hardware profile v2 (docs/phase4/DESIGN.md §2, §10 R4, §11 S2/S7): the only source of hardware facts.

Layout (canonical units: bytes, bytes_per_s, s, hz; integers where possible):
  profile_version  2
  fingerprint      {identity, software, policy, conditions}: each a dict + its sha256 ("key" = identity+software+policy)
  devices          {"gpus": [...], "cpus": [...]}     detected (tools/hwprofile/detect.py)
  memory_tiers     [{id, device, capacity_bytes, usable_bytes, read_bytes_per_s?, ...}]
  links            [{from, to, kind, gen, width, ...}]
  policy           {vram_cap_bytes, vram_baseline_bytes, ...}: environment rules, not physics (tools/hwprofile/policy.py)
  measured         {name: {value, unit, provenance, ...}}   probe results (P4-1c)
  legacy           {file stem: verbatim JSON of a pre-Phase-4 constant file}, provenance "legacy-constant",
                   scope "certified-scenarios" (no fabricated implementation hashes or shape domains)
  provenance       {field path: detected | probed-quick | probed-full | default-conservative | override | legacy-constant}

Consumers receive ONE resolved Profile object (resolve()) and never read hardware facts elsewhere.
"""
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

PROFILE_VERSION = 2
ROOT = Path(__file__).resolve().parents[2]
PROFILES = ROOT / "tools/hardware_profiles"
EXECUTION_FACTS = ("devices", "memory_tiers", "links", "policy")  # must be detected / declared, never defaulted (R4)


def canonical(obj) -> str:
    """Canonical serialisation shared with the C++ loader test: sorted keys, no spaces, repr floats."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


class ProfileError(RuntimeError):
    pass


class Profile:
    condition_drift: dict = {}
    def __init__(self, data: dict, source: str, validate: bool = True):
        if data.get("profile_version") != PROFILE_VERSION:
            raise ProfileError(f"{source}: profile_version {data.get('profile_version')} != {PROFILE_VERSION}")
        self.data = data
        self.source = source
        if validate:  # every execution fact present, each with a provenance (Codex 19 #2)
            for k in EXECUTION_FACTS:
                if k not in data:
                    raise ProfileError(f"{source}: missing execution fact '{k}'")
                if k not in data.get("provenance", {}):
                    raise ProfileError(f"{source}: execution fact '{k}' has no provenance")

    # --- execution facts: must exist (R4: no conservative defaults for execution)
    def require(self, *path) -> Any:  # a JSON value: dict, list, number or string
        node = self.data
        for k in path:
            present = (isinstance(node, dict) and k in node) or \
                      (isinstance(node, list) and isinstance(k, int) and -len(node) <= k < len(node))
            if not present:
                raise ProfileError(f"profile {self.source}: missing required fact {'/'.join(map(str, path))}")
            node = node[k]
        return node

    def gpu(self, index=0) -> dict:
        return self.require("devices", "gpus", index)

    def policy(self, key) -> Any:
        return self.require("policy", key)

    # --- legacy constants, exact copies (S7): only for the frozen certified scenarios
    def legacy(self, stem: str) -> dict:
        blk = self.require("legacy", stem)
        return copy.deepcopy(blk["data"])

    def measured(self, name, domain=None):
        """A measured record, or None ("no data") outside the probed domain (R4)."""
        rec = self.data.get("measured", {}).get(name)
        if rec is None:
            return None
        if rec.get("domain") and not _in_domain(domain or {}, rec["domain"]):
            return None
        return rec

    def fingerprint_key(self) -> str:
        f = self.require("fingerprint")
        return digest({k: f[k] for k in ("identity", "software", "policy")})


def _in_domain(query: dict, domain) -> bool:
    if not domain or set(query) != set(domain):  # the query must state every scoped dimension (Codex 19 #4)
        return False
    for k, v in query.items():
        lo, hi = domain.get(k, (None, None))
        if lo is None or not (lo <= v <= hi):
            return False
    return True


def load(path) -> Profile:
    p = Path(path)
    return Profile(json.loads(p.read_text()), str(p))


def resolve(override=None, cache_dir=PROFILES, detect_fn=None, allow_condition_drift=False) -> Profile:
    """Resolution order (R4 / §2.4): explicit override > cached profile whose identity+software+policy key matches the
    detected machine > (P4-1c: quick probe). Execution facts are never defaulted: no match -> ProfileError."""
    if override:
        return load(override)
    from . import detect
    current = (detect_fn or detect.fingerprint)()
    key = digest({k: current[k] for k in ("identity", "software", "policy")})
    stale = None  # (file, profile, drift) of the first matching profile whose calibration conditions changed
    for f in sorted(Path(cache_dir).glob("*.v2.json")):
        prof = load(f)
        if prof.fingerprint_key() == key:
            from .detect import REQUIRED_CONDITIONS
            drift = {k: (prof.data["fingerprint"]["conditions"].get(k), current["conditions"].get(k))
                     for k in REQUIRED_CONDITIONS
                     if prof.data["fingerprint"]["conditions"].get(k) != current["conditions"].get(k)}
            if not drift:  # an exact match wins over any stale one (red-team 15.16: a stale file sorted first)
                prof.condition_drift = drift
                return prof
            stale = stale or (f, prof, drift)
    if stale:
        f, prof, drift = stale
        if not allow_condition_drift:  # calibration conditions changed: stale (Codex 19 #3)
            raise ProfileError(f"profile {f.name} is stale: calibration conditions changed {drift}; re-probe or "
                               "pass allow_condition_drift=True (recorded)")
        prof.condition_drift = drift
        return prof
    raise ProfileError("no cached profile matches this machine (identity / software / policy); run "
                       "tools/hwprofile/migrate.py or carthage-probe (P4-1c) to create one")
