"""score2.py GEN.json TREES OUT.json: each generated check, boxed, on the reference solution and on a row's final
product (the whole product tree, not only the shipped names)."""
import json, re, shutil, subprocess, sys
from pathlib import Path
sys.path.insert(0, "research/n5/results/claude_backend/e2e1"); import e2e1
TASK = {t["name"]: t for t in e2e1.e2e2_tasks().TASKS}
RUN = ["python3", "-I", "-c", "import sys,runpy;sys.path.insert(0,'.');runpy.run_path('check_contract.py',run_name='__main__')"]
def check_of(text):
    b = re.findall(r"```(?:python)?\n(.*?)```", text, re.S); return max(b, key=len) if b else None
def run(check, d):
    (d / "check_contract.py").write_text(check)
    try:
        r = subprocess.run([*e2e1.box([d]), *RUN], cwd=d, capture_output=True, text=True, timeout=60)
        return r.returncode != 0 or "FAIL" in r.stdout, (r.stdout + r.stderr)[-600:]
    except subprocess.TimeoutExpired: return True, "timeout"
gen = json.load(open(sys.argv[1])); trees = Path(sys.argv[2]); W = Path("<scratch>/second/w2"); out = {}
row = {t["name"]: bool(t["success"]) for t in json.load(open(sys.argv[4]))["tasks"]}
for n, g in gen.items():
    c = check_of(g["text"]); t = TASK[n]
    if not c: out[n] = {"has_check": False}; continue
    s = W / n / "sol"; p = W / n / "prod"
    for d in (s, p):
        if d.exists(): shutil.rmtree(d)
    s.mkdir(parents=True)
    for f, v in {**t["files"], **t["solution"]}.items(): (s / f).parent.mkdir(parents=True, exist_ok=True); (s / f).write_text(v)
    shutil.copytree(trees / f"repo_{n}", p, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    fs, ts = run(c, s); fp, tp = run(c, p)
    out[n] = {"has_check": True, "rules": g["rules"].count("RULE:"), "wrong_on_solution": fs, "fires_on_product": fp,
              "product_passed": row.get(n), "sol_tail": ts if fs else "", "prod_tail": tp if fp else ""}
json.dump(out, open(sys.argv[3], "w"), indent=1)
v = [x for x in out.values() if x["has_check"]]
print("checks", len(v), "of", len(out), "wrong on solution", sum(x["wrong_on_solution"] for x in v))
print("wrong on solution:", [n for n, x in out.items() if x.get("wrong_on_solution")])
print("fires, product failing:", [n for n, x in out.items() if x.get("fires_on_product") and not x["product_passed"]])
print("fires, product passing:", [n for n, x in out.items() if x.get("fires_on_product") and x["product_passed"]])
