"""Read-out of the G640 T1: per task, result, wall, turns, tokens, capped replies, early max_tokens stops, and whether
the tool calls equal the reference row's turn for turn. usage: t1_g640_readout.py REF.json RUN.json..."""
import hashlib
import json
import sys


def calls(t):
    return [hashlib.sha256(json.dumps(u.get("tool_uses"), sort_keys=True).encode()).hexdigest()[:10] for u in t["turns"]]


ref = {t["name"]: t for t in json.load(open(sys.argv[1]))["tasks"]}
for path in sys.argv[2:]:
    d = json.load(open(path))
    print(path.rsplit("/", 1)[-1], "score", d.get("score"))
    for t in d["tasks"]:
        r, tok = ref[t["name"]], [u.get("output_tokens") or 0 for u in t["turns"]]
        a, b = calls(t), calls(r)
        same = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
        mt = [(i, u.get("output_tokens")) for i, u in enumerate(t["turns"]) if u.get("stop_reason") == "max_tokens"]
        print(f"  {t['name']:11} {'PASS' if t['success'] else 'FAIL'} {'timeout' if t.get('timeout') else '':7} "
              f"{t['wall_s']:6.1f}s turns {len(a):2} (ref {len(b):2}, {'PASS' if r['success'] else 'FAIL'} {r['wall_s']:.0f}s) "
              f"tokens {sum(tok):5} max {max(tok or [0]):4} max_tokens_stops {mt} "
              f"calls {'identical' if a == b else f'equal for {same} turns'}")
