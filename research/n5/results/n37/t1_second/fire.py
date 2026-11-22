"""fire.py ROW.json TREES OUT.json: each recorded fresh-context check (t0_fresh/gen.json), boxed, on a row's final
products. A check fires when it exits non-zero or prints FAIL."""
import json, re, shutil, subprocess, sys
from pathlib import Path
sys.path.insert(0, "research/n5/results/claude_backend/e2e1"); import e2e1
TASK = {t["name"]: t for t in e2e1.e2e2_tasks().TASKS}
gen = json.load(open("research/n5/results/n37/t0_fresh/gen.json"))
sol = json.load(open("research/n5/results/n37/t0_fresh/score.json"))["tasks"]
row = {t["name"]: t for t in json.load(open(sys.argv[1]))["tasks"]}; trees = Path(sys.argv[2]); out = {}
def check_of(text):
    b = re.findall(r"```(?:python)?\n(.*?)```", text, re.S); return max(b, key=len) if b else None
def run(check, files, d):
    if d.exists(): shutil.rmtree(d)
    d.mkdir(parents=True)
    for f, v in files.items(): (d / f).parent.mkdir(parents=True, exist_ok=True); (d / f).write_text(v)
    (d / "check_contract.py").write_text(check)
    try:
        r = subprocess.run([*e2e1.box([d]), "python3", "-I", "-c", "import sys,runpy;sys.path.insert(0,'.');runpy.run_path('check_contract.py',run_name='__main__')"], cwd=d, capture_output=True, text=True, timeout=60)
        return r.returncode, (r.stdout + r.stderr)[-1500:]
    except subprocess.TimeoutExpired: return 124, "timeout"
for n, g in gen.items():
    c = check_of(g["text"]); t = TASK[n]
    if not c or n not in row: continue
    files = {}
    for f in t["files"]:
        p = trees / f"repo_{n}" / f
        if p.is_file(): files[f] = p.read_text()
    rc, tail = run(c, files, Path("<scratch>/second/w") / n)
    s = sol[n].get("solution", [None, ""])
    out[n] = {"passed_before": bool(row[n]["success"]), "fires": rc != 0 or "FAIL" in tail, "rc": rc, "tail": tail, "check": c,
              "check_right_on_solution": s[0] == 0 and "FAIL" not in s[1]}
json.dump(out, open(sys.argv[3], "w"), indent=1)
for n, o in out.items(): print(f"{n:12} before {'P' if o['passed_before'] else 'F'}  fires {int(o['fires'])}  check right {int(o['check_right_on_solution'])}")
