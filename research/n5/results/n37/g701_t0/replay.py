"""G701 T0: where a one-position decode ban would fall on the recorded repeats, and what it would touch.

Offline, CPU only, run from the repository root: python3 -I research/n5/results/n37/g701_t0/replay.py > .../replay.txt
Reads every E2E-2 row record under research/n5/results/n37 (held-out excluded by path; the n35 native rows are a
second, separately printed set because the n37 rows mostly ran `--repeat-turn end`, which cuts a run at 2).

Definitions (all from the records; nothing is decoded again):
- answer key: text_sha256 + tool_uses (name and input, in order). A turn whose text is the server's end notice is
  the repeat the server dropped (its calls are not in the record): counted as a repeat of the turn before it.
- run: the number of identical answers in a row, this one included. run 2 = the first repeat; run >= 3 = a repeat
  that follows a repeat (under `remind`: the answer after the reminder, where G701's ban would act).
- edited: as research/n5/results/n37/g695_t0/end_before_edit.py (an edit tool call with a success result before).
- armed answer: the two answers before it are identical and were served, and no edit succeeded before it. That is
  the request on which the G701 rule is active, whatever the server did in that row.
- candidate ban positions, each "touching" an armed answer when the answer shares the previous answer's prefix up
  to and including that position (so greedy would pick the banned token there):
    P0     the answer's first token (the call opening when there is no text)
    Pname  the first call's tool name
    Pval1  the first token of the first call's first argument value
    PvalL  the first token of the last call's first argument value
    Pend   the last token (the answer is identical: the ban forbids the stop)
  The records hold text, not token ids: "first token" is approximated by the leading word (optional whitespace, then
  one run of [A-Za-z0-9_] or one other character). Every count below is [measured] on the records under that
  approximation; a token-level position is an [estimate]."""
import collections
import glob
import json
import re

END = "The server ended this turn"
EDIT = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
CAND = ("P0", "Pname", "Pval1", "PvalL", "Pend")
WORD = re.compile(r"\s*(?:[A-Za-z0-9_]+|\S)")


def word(s):
    m = WORD.match(s)
    return m.group(0) if m else ""


def val(v):
    return v if isinstance(v, str) else json.dumps(v)


def arg0(call):
    inp = call.get("input")
    if not isinstance(inp, dict) or not inp:
        return ("", "")
    k = next(iter(inp))
    return (k, word(val(inp[k])))


def key(u):
    return (u.get("text_sha256"), json.dumps(u.get("tool_uses") or []))


def head(c):
    return (c.get("name"),) + arg0(c)


def touched(p, a):
    """The candidates whose position lies inside the common prefix of the previous answer p and the answer a."""
    pc, ac = p.get("tool_uses") or [], a.get("tool_uses") or []
    pt, at = p.get("text") or "", a.get("text") or ""
    out = set()
    if (word(pt) == word(at)) if (pt and at) else (not pt and not at and bool(pc) == bool(ac)):
        out.add("P0")
    if pt == at and pc and ac:
        if pc[0].get("name") == ac[0].get("name"):
            out.add("Pname")
            if head(pc[0]) == head(ac[0]):
                out.add("Pval1")
        k = len(pc) - 1
        if len(ac) > k and ac[:k] == pc[:k] and head(pc[k]) == head(ac[k]):
            out.add("PvalL")
    if key(p) == key(a):
        out.add("Pend")
    return out


def shape(u):
    cs = u.get("tool_uses") or []
    names = "+".join(c.get("name") or "?" for c in cs) or "-"
    k, w = arg0(cs[0]) if cs else ("-", "-")
    kl, wl = arg0(cs[-1]) if cs else ("-", "-")
    distinct = len({json.dumps(c) for c in cs})
    return (f"text {len(u.get('text') or '')} ch, {len(cs)} call(s) [{names}], {distinct} distinct, "
            f"first arg {k}={w.strip()!r}, last {kl}={wl.strip()!r}, {u.get('output_tokens')} tok")


def rows(pattern):
    for f in sorted(glob.glob(pattern, recursive=True)):
        if "heldout" in f or "provenance" in f or "g701_t0" in f:
            continue
        try:
            with open(f) as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or d.get("suite") != "e2e2" or not isinstance(d.get("tasks"), list):
            continue
        if d.get("engine") == "fake":
            continue
        ts = [t for t in d["tasks"] if isinstance(t, dict) and t.get("turns")]
        if not ts or not all(k in ts[0]["turns"][0] for k in ("text", "tool_uses", "output_tokens", "text_sha256")):
            continue
        su = d.get("server_startup") or {}
        mode = f"{su.get('repeat_turn') or 'none'}/{su.get('repeat_unedited') or '-'}"
        yield f.split("results/")[1].removesuffix(".json"), mode, ts


def replay(title, pattern):
    nrows = ntasks = nans = 0
    modes = collections.Counter()
    rep = collections.Counter()          # (pass, edited, run class, served / ended)
    third = collections.defaultdict(list)  # (task, shape) -> places
    armed = collections.Counter()        # (pass, reminded, outcome)
    fire = collections.Counter()         # (cand, pass, outcome)
    escaped = []
    noncall = collections.Counter()
    pairs = collections.Counter()        # background: (pass, cand) over every consecutive pair of served answers
    npairs = collections.Counter()
    for name, mode, ts in rows(pattern):
        nrows += 1
        modes[mode] += 1
        for t in ts:
            ntasks += 1
            ok = "pass" if t.get("success") else "fail"
            us = t["turns"]
            edited, run, prev, served_run = "no", 0, None, 0
            for i, u in enumerate(us):
                nans += 1
                ended = (u.get("text") or "").startswith(END)
                same = prev is not None and (ended or key(u) == key(prev))
                # armed: the two answers before this one are identical, both served, no edit before
                if served_run >= 2 and edited == "no":
                    out = "repeat" if same else "escaped"
                    armed[(ok, mode, out)] += 1
                    hit = set(CAND) if ended else touched(prev, u)
                    if not (prev.get("tool_uses") or []):
                        noncall[(ok, out)] += 1
                    for c in CAND:
                        if c in hit:
                            fire[(c, ok, out)] += 1
                    if not same:
                        escaped.append(f"{name}:{t['name']}@{i}/{len(us)} {ok} touches {','.join(c for c in CAND if c in hit) or '-'}"
                                       f" | prev: {shape(prev)} | now: {shape(u)}")
                if prev is not None and not ended:
                    npairs[ok] += 1
                    for c in touched(prev, u):
                        pairs[(ok, c)] += 1
                run = run + 1 if same else 1
                if same:
                    cls = "run2" if run == 2 else "run3+"
                    rep[(ok, edited, cls, "ended" if ended else "served")] += 1
                    if run >= 3:
                        third[(t["name"], ok, edited, shape(prev))].append(f"{name}@{i}")
                if ended:
                    served_run = 0
                else:
                    served_run = served_run + 1 if same else 1
                    names = {x.get("name") for x in u.get("tool_uses") or []}
                    if names & EDIT and i + 1 < len(us):
                        res = us[i + 1]["request"].get("tool_results") or []
                        if names <= EDIT and any(not r["is_error"] for r in res) or res and not any(r["is_error"] for r in res):
                            edited = "yes"
                        elif edited == "no":
                            edited = "unsure"
                    prev = u
    print(f"\n==== {title}: {pattern}")
    print(f"rows {nrows}, tasks {ntasks}, answers {nans}; rows by repeat mode (repeat_turn/unedited): "
          + ", ".join(f"{k} {v}" for k, v in sorted(modes.items())))
    print("\n-- A. answers identical to the answer before (run2 = first repeat, run3+ = repeat after a repeat)")
    print(f"{'task':5s} {'edited':7s} {'class':6s} {'served':>7s} {'ended':>6s}")
    for ok in ("pass", "fail"):
        for ed in ("no", "unsure", "yes"):
            for cls in ("run2", "run3+"):
                s, e = rep[(ok, ed, cls, "served")], rep[(ok, ed, cls, "ended")]
                if s or e:
                    print(f"{ok:5s} {ed:7s} {cls:6s} {s:7d} {e:6d}")
    print(f"total repeats {sum(rep.values())}, of them run3+ {sum(v for k, v in rep.items() if k[2] == 'run3+')}")
    print("\n-- B. run3+ repeats by task and shape of the repeated answer (count; first places)")
    for (task, ok, ed, sh), places in sorted(third.items(), key=lambda kv: -len(kv[1])):
        print(f"{len(places):4d} {task} {ok} edited={ed}: {sh}")
        print(f"       {', '.join(places[:3])}{' ...' if len(places) > 3 else ''}")
    print("\n-- C. armed answers (two identical served answers before, no edit): what the answer was")
    print(f"{'task':5s} {'mode':14s} {'repeat':>7s} {'escaped':>8s}")
    for ok in ("pass", "fail"):
        for mode in sorted(modes):
            r, e = armed[(ok, mode, "repeat")], armed[(ok, mode, "escaped")]
            if r or e:
                print(f"{ok:5s} {mode:14s} {r:7d} {e:8d}")
    print("armed answers whose previous answer has no tool call (no argument position exists): "
          + (", ".join(f"{k[0]} {k[1]} {v}" for k, v in sorted(noncall.items())) or "0"))
    print("\n-- D. each candidate position on the armed answers: fires on repeats (wanted), touches escaped (unwanted)")
    print(f"{'cand':6s} {'repeat/fail':>12s} {'repeat/pass':>12s} {'escaped/fail':>13s} {'escaped/pass':>13s}")
    tot = {(ok, out): sum(armed[(ok, m, out)] for m in modes) for ok in ("pass", "fail") for out in ("repeat", "escaped")}
    for c in CAND:
        print(f"{c:6s} " + " ".join(f"{fire[(c, ok, out)]:>6d} of {tot[(ok, out)]:<4d}"
                                    for out in ("repeat", "escaped") for ok in ("fail", "pass")))
    print("\n-- E. the escaped armed answers (the ones an eager ban could damage)")
    for x in escaped[:40]:
        print("  " + x)
    if len(escaped) > 40:
        print(f"  ... {len(escaped) - 40} more")
    print("\n-- F. background: every consecutive pair of served answers sharing the prefix through each position")
    for ok in ("pass", "fail"):
        print(f"{ok}: pairs {npairs[ok]}; " + ", ".join(f"{c} {pairs[(ok, c)]}" for c in CAND))


replay("n37 (the task's set)", "research/n5/results/n37/**/*.json")
replay("n35 native KAT rows (extra: long runs, no end rule in most)", "research/n5/results/n35/**/*.json")
