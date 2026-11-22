"""run2.py FIRE.json TREES -- <e2e1 run arguments>: a second session on a row's final products, for the tasks whose
independent check (t0_fresh) fired. Each task: the files as the first session left them, the check beside them, and
the request followed by the check's output. Scored by the task's own hidden tests. The harness is imported unchanged;
only the task list it is given differs."""
import json, sys, types
from pathlib import Path
sys.path.insert(0, "research/n5/results/claude_backend/e2e1"); import e2e1
ADD = ("\n\nThis was already attempted: the files are as that attempt left them. A check written independently from "
       "the text above, check_contract.py, was then run on them. Its output:\n\n%s\n\nThe check can be wrong. For each "
       "failure, read what the text above and the docstrings say: where they support the check, fix the code; where "
       "they do not, leave the code as it is. Do not edit check_contract.py.")
i = sys.argv.index("--"); fire = json.load(open(sys.argv[1])); trees = Path(sys.argv[2])
base = e2e1.e2e2_tasks(); tasks = []
for t in base.TASKS:
    f = fire.get(t["name"])
    if not f or not f["fires"]: continue
    files = dict(t["files"])
    for n in t["files"]:
        p = trees / f"repo_{t['name']}" / n
        if p.is_file(): files[n] = p.read_text()
    files["check_contract.py"] = f["check"]
    tasks.append({**t, "files": files, "prompt": t["prompt"] + ADD % f["tail"].strip()[-1200:]})
e2e1.SUITES["e2e2"] = lambda: types.SimpleNamespace(TASKS=tasks, SUITE_SHA256="derived:second-session", CONTINUITY=(),
                                                    __file__=__file__)
sys.argv = ["e2e1.py", *sys.argv[i + 1:]]
e2e1.main()
