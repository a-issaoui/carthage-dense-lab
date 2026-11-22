"""Per failing (task, KAT row): the hidden tests that fail on the tree KAT left, run in a box with no network."""
import json, shutil, subprocess, sys, tempfile, re
from pathlib import Path
sys.path.insert(0, "research/n5/results/claude_backend/e2e1"); import e2e1
T = {t["name"]: t for t in e2e1.e2e2_tasks().TASKS}
ROWS = {"g64s": ("research/n5/results/n37/gptq/g64s_w32.json", "<work>/gptq/g64s_w32"),
        "rec": ("research/n5/results/n37/t2_recovery/t2_rec.json", "<work>/t2_recovery/t2_rec"),
        "rec2": ("research/n5/results/n37/t2_recovery/t2_rec2.json", "<work>/t2_recovery/t2_rec2")}
out = {}
for row, (rec, work) in ROWS.items():
    for t in json.load(open(rec))["tasks"]:
        if t.get("success") is not False: continue
        name = t["name"]; task = T[name]; src = Path(work) / f"repo_{name}"
        tmp = Path(tempfile.mkdtemp(prefix="dos", dir="<scratch>"))
        for f in task["files"]:
            if (src / f).is_file():
                (tmp / f).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(src / f, tmp / f)
        for f, text in task["hidden"].items():
            if text is None: (tmp / f).unlink(missing_ok=True); continue
            (tmp / f).parent.mkdir(parents=True, exist_ok=True); (tmp / f).write_text(text)
        r = subprocess.run(["bwrap", "--ro-bind", "/", "/", "--tmpfs", "/home", "--tmpfs", "/models", "--tmpfs", "/var", "--tmpfs", "/tmp",
                            "--bind", str(tmp), "/tmp/w", "--unshare-net", "--die-with-parent", "--chdir", "/tmp/w",
                            "python3", "-m", "unittest", "-v"], capture_output=True, text=True, timeout=120)
        txt = r.stdout + r.stderr
        fails = re.findall(r"^(?:FAIL|ERROR): (\S+) \(([^)]*)\)", txt, re.M)
        msgs = re.findall(r"^(\w*(?:Error|Exception)[^\n]*)$", txt, re.M)
        out[f"{name}/{row}"] = {"timeout": t["timeout"], "fails": fails, "msgs": [m[:200] for m in msgs][:4]}
        (Path("<scratch>/dossier") / f"{name}.{row}.txt").write_text(txt[-6000:])
        shutil.rmtree(tmp)
json.dump(out, open("<scratch>/dossier/fails.json", "w"), indent=1)
for k, v in sorted(out.items()): print(k, "TIMEOUT" if v["timeout"] else "", [f[0] for f in v["fails"]], "|", " ; ".join(v["msgs"])[:230])
