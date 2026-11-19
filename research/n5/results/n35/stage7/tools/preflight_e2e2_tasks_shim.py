"""Preflight shim: e2e1.py's E2E-2 path on the search loop's dry tasks (outside the 32)."""
import hashlib, importlib.util, json
spec = importlib.util.spec_from_file_location("dry_tasks", "<repo-root>/research/n5/results/n36/evolve/dry_tasks.py")
_m = importlib.util.module_from_spec(spec); spec.loader.exec_module(_m)
TASKS = _m.TASKS
SUITE_SHA256 = "dry-" + hashlib.sha256(json.dumps(TASKS, sort_keys=True).encode()).hexdigest()
CONTINUITY = ()
