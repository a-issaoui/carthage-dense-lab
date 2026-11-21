"""T0 of G768, CPU half: each generated check, boxed, against the reference solution, the files as shipped and the
rebuilt final products of the recorded runs (8 tasks of t0_stops). usage: score.py GEN.json WORK OUT.json"""
import json, re, shutil, subprocess, sys
from pathlib import Path

ST = Path(__file__).resolve().parent.parent / "t0_stops"
sys.path.insert(0, str(ST)); sys.path.insert(0, "research/n5/results/claude_backend/e2e1")
import e2e1  # noqa: E402
from common import TASK, TASKS8, items  # noqa: E402
from rebuild import key, rebuild  # noqa: E402


def check_of(text: str) -> str | None:
    b = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    return max(b, key=len) if b else None


def run(check: str, files: dict[str, str], d: Path) -> tuple[int, str]:
    if d.exists(): shutil.rmtree(d)
    d.mkdir(parents=True)
    for f, v in files.items(): (d / f).write_text(v)
    (d / "check_contract.py").write_text(check)
    try:
        r = subprocess.run([*e2e1.box([d]), "python3", "-I", "-c",
                            "import sys,runpy;sys.path.insert(0,'.');runpy.run_path('check_contract.py',run_name='__main__')"],
                           cwd=d, capture_output=True, text=True, timeout=60)
        return r.returncode, (r.stdout + r.stderr)[-1500:]
    except subprocess.TimeoutExpired:
        return 124, "timeout"


gen = json.load(open(sys.argv[1])); work = Path(sys.argv[2]); out = {"tasks": {}, "products": []}
for n, g in gen.items():
    t = TASK[n]; c = check_of(g["text"])
    rec = {"stop": g["stop"], "has_check": c is not None, "out_tokens": g["usage"]["output_tokens"]}
    if c:
        rec["asserts"] = len(re.findall(r"^\s*assert |assert[A-Z]\w*\(|check\(", c, re.M))
        rec["solution"] = run(c, {**t["files"], **t["solution"]}, work / n / "solution")
        rec["shipped"] = run(c, t["files"], work / n / "shipped")
    out["tasks"][n] = rec
seen = {}
for i, x in enumerate(items):
    if x["task"] not in TASKS8 or x["task"] not in gen: continue
    c = check_of(gen[x["task"]]["text"])
    if not c: continue
    files, _ = rebuild(x, str(work / "rb" / str(i)))
    h = (x["task"], json.dumps(files, sort_keys=True))
    if h not in seen: seen[h] = run(c, files, work / "prod" / str(i))
    out["products"].append({"run": x["run"], "task": x["task"], "success": x["L"]["success"], "key": key(x["T"]),
                            "rc": seen[h][0], "tail": seen[h][1][-600:]})
json.dump(out, open(sys.argv[3], "w"), indent=1)
T = out["tasks"]; ok = [n for n, r in T.items() if r["has_check"]]
print("tasks", len(T), "with check", len(ok), "solution passes", sum(T[n]["solution"][0] == 0 for n in ok),
      "shipped fails", sum(T[n]["shipped"][0] != 0 for n in ok))
print("solution fails:", [n for n in ok if T[n]["solution"][0] != 0])
for s in (False, True):
    P = [p for p in out["products"] if p["success"] is s]
    print("products success", s, "n", len(P), "check fails", sum(p["rc"] != 0 for p in P),
          {t: "%d/%d" % (sum(p["rc"] != 0 for p in P if p["task"] == t), sum(p["task"] == t for p in P)) for t in TASKS8})
