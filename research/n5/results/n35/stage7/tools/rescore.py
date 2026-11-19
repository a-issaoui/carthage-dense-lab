"""Re-score saved E2E-2 trees with the current hidden scorer (copies only), compare with the recorded verdicts."""
import importlib.util, json, shutil, sys, tempfile
from pathlib import Path
ROOT = Path("<repo-root>")
spec = importlib.util.spec_from_file_location("e2e1", ROOT / "research/n5/results/claude_backend/e2e1/e2e1.py")
e2e1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e2e1)
suite = e2e1.e2e2_tasks()
tasks = {t["name"]: t for t in suite.TASKS}
out = {"suite_sha256": suite.SUITE_SHA256, "rows": {}}
for row_json, tree in [a.split("=") for a in sys.argv[1:]]:
    rec = json.load(open(row_json))
    assert rec["suite_sha256"] == suite.SUITE_SHA256, (row_json, rec["suite_sha256"])
    old = {t["name"]: t for t in rec["tasks"]}
    res = []
    with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
        for name, t in old.items():
            if "success" not in t:
                res.append({"task": name, "old": None, "new": None, "note": t.get("skipped")}); continue
            src = Path(tree) / f"repo_{name}"
            if not src.is_dir():
                res.append({"task": name, "old": t["success"], "new": None, "note": "tree missing"}); continue
            dst = Path(tmp) / f"repo_{name}"
            shutil.copytree(src, dst, symlinks=True)
            if t["timeout"]:
                ok, why = e2e1.check_hidden(tasks[name], dst)
                res.append({"task": name, "old": False, "new": False, "old_why": "timeout",
                            "tree_would_score": ok, "new_why": why}); continue
            ok, why = e2e1.check_hidden(tasks[name], dst)
            res.append({"task": name, "old": t["success"], "new": ok, "old_why": t["why"], "new_why": why})
    ch = [r for r in res if r["old"] is not None and r["new"] is not None and r["old"] != r["new"]]
    out["rows"][Path(row_json).name] = {"tree": Path(tree).name, "old_passed": sum(bool(r["old"]) for r in res),
        "new_passed": sum(bool(r["new"]) for r in res), "changed": ch, "tasks": res}
    print(Path(row_json).name, out["rows"][Path(row_json).name]["old_passed"], "->",
          out["rows"][Path(row_json).name]["new_passed"], "changed:", [(c["task"], c["old_why"], c["new_why"]) for c in ch], flush=True)
json.dump(out, open(sys.argv[0].replace("rescore.py", "rescore.json"), "w"), indent=1)
