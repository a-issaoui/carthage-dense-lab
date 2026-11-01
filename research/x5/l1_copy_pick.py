"""Pick the screen winner for the confirmation: per hybrid tag, the per-class median of time(self) / time(tag) over
the two self blocks; the tag with the largest code-edit gain among those with no class below 0.98; else "none"."""
import json
import statistics as st
import sys
from collections import defaultdict

rows = [json.loads(line) for line in open(sys.argv[1])]
by = defaultdict(dict)
for r in rows:
    by[r["tag"]][r["i"]] = r
best, best_g = "none", 0.0
for tag in sys.argv[2:]:
    per = defaultdict(list)
    for s in ("scr_s1", "scr_s2"):
        for i, ra in by[s].items():
            if i in by[tag]:
                per[ra["cls"]].append(ra["decode_s"] / by[tag][i]["decode_s"])
    med = {c: st.median(v) for c, v in per.items()}
    print(tag, {c: round(v, 3) for c, v in sorted(med.items())}, file=sys.stderr)
    if min(med.values()) >= 0.98 and med.get("code_edit", 0) > best_g:
        best, best_g = tag, med["code_edit"]
print(best)
