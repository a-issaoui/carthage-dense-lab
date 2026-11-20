"""Stagnation T0: state-aware loop detection replayed over the recorded E2E-2 rows (CPU only, nothing is decoded).

Run from the repository root, single thread:
  nice -n 19 python3 -I research/n5/results/n37/stagnation_t0/stagnation.py > research/n5/results/n37/stagnation_t0/stagnation.txt
  nice -n 19 python3 -I research/n5/results/n37/stagnation_t0/stagnation.py --definition d2 > .../stagnation_d2.txt
Options: --definition d1 (default, the state-aware one below) or d2; --pairing row (default: the pairing table of a
row is built from that row alone, so a row's counts do not depend on the other rows loaded) or all (the table over
every loaded row: the first version of this study, kept to reproduce its numbers).
Held-out paths are never opened (excluded by path before any open). Every count printed is [measured] on the records.

Definitions
- conversation: the turns of one task from a request with messages == 1 up to the next such request.
- call event: one tool call of an answer whose result is in the record, i.e. the next request of the same conversation
  carries as many tool_results as the answer has tool_uses. The record has no call id (G705) and the client does not
  always send results in call order (G700 a). Pairing: a message with one result, or whose results are all equal, is
  unambiguous; from those, over all rows, a table (task, call key) -> results seen is built (the task repositories
  are the same in every row). In an ambiguous message a call first takes a result its table entry knows ("matched"),
  the calls left take the results left in order ("by position"). Section 6 counts each kind.
- canonical call key: tool name + input as JSON with sorted keys, minus Bash's `description` (a label, not executed).
- normalised result: is_error + content after NORMALISERS (durations, addresses, temp paths, clock times).
- state change: a successful Edit / Write / MultiEdit / NotebookEdit (is_error false), or a Bash command that was not
  rejected by the client and matches WRITE_RE (conservative: in doubt it writes, so stagnation is under-called). The
  state epoch of a conversation is the number of state changes so far. Calls of one answer are taken in answer order.
- stagnation key: (call key, normalised result, state epoch). Occurrence n of a stagnation key: n >= 2 is STAGNANT
  (same call, same result, nothing changed in between). n is "the n-th occurrence".
- D2 (--definition d2), what a server can compute with no list of writing commands: call j is stagnant if an earlier
  call i of the conversation has the same call key and the same normalised result, and between i and j there is
  (a) no successful call of an edit tool and (b) no call of a tool outside READ_ONLY whose call key appears for the
  first time after i. Any new Bash command since i makes the repeat legitimate, whatever it does. n = the earlier
  occurrences reachable under the rule + 1. `writes` (the state change of D1) is still computed and is what the harm
  proxies use under D2 too. Section 8 compares the two definitions call by call.
- result class of a call event (exclusive, first match): rejected (the client refused it, tools/t0_replay.py's
  table) > failing (is_error, or the text starts with "Exit code", or holds a traceback / "FAILED (") > read
  (Read, or Bash whose first program is in READ_PROGS) > run (any other Bash) > edit.
- n counts calls, so one answer holding the same call four times reaches n = 4 before the model has seen a result.
  na counts ANSWERS holding the stagnation key (na <= n): the trigger points of section 3 use na, because the model
  can only react once per answer and `--dup-calls drop` (G695 a) now serves one copy.
- fully stagnant answer: every call of the answer is stagnant (the answer brought nothing new into the prompt).
- task run: one task of one row; passing = its hidden tests passed.
"""
from __future__ import annotations

import collections
import json
import os
import re
import sys
from dataclasses import dataclass, field

sys.path.insert(0, "tools")
from t0_replay import EDIT_TOOLS, rejection_class  # noqa: E402  (one implementation of the client's rejection table)

ROOT = "research/n5/results/n37"
CUT = re.compile(r"\.\.\.\(\+(\d+) chars\)$")  # the harness keeps 300 characters and the count of the rest
END = "The server ended this turn"  # the notice of --repeat-turn end (native/server_main.cpp REPEAT_END_TEXT)
NORMALISERS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("duration", re.compile(r"\b\d+\.\d+ ?(?:s|sec|secs|seconds|ms)\b"), "<DUR>"),
    ("address", re.compile(r"0x[0-9a-fA-F]{6,}"), "<ADDR>"),
    ("temp_path", re.compile(r"/tmp/(?:tmp|pytest-of-|claude-)[\w.-]+"), "<TMP>"),
    ("clock", re.compile(r"\b(?:[A-Z][a-z]{2} +\d{1,2} +)?\d{2}:\d{2}(?::\d{2})?\b"), "<CLOCK>"),
    ("date", re.compile(r"\b\d{4}-\d{2}-\d{2}\b"), "<DATE>"),
)
# A Bash command that plausibly writes. Harmless redirections are removed first (HARMLESS).
HARMLESS = re.compile(r"\d?>&\d|[12&]?>>? ?/dev/null")
WRITE_RE = re.compile(
    r">|\btee\b|\bsed\s+(?:-\w+\s+)*-\w*i|\b(?:rm|mv|cp|mkdir|rmdir|touch|chmod|chown|ln|dd|truncate|install|patch|"
    r"unzip|tar|pip3?|npm|make)\b|\bgit\s+(?:apply|add|am|checkout|cherry-pick|clean|commit|config|init|merge|mv|pull|"
    r"rebase|reset|restore|revert|rm|stash|switch|tag)\b|open\([^)]*['\"][wax+]|\.write(?:_text|_bytes|lines)?\(|"
    r"\bos\.(?:remove|unlink|rename|replace|makedirs|mkdir)\b|\bshutil\.|\bperl\s+-\w*i|\bawk\s+-i")
READ_PROGS = {"cat", "ls", "head", "tail", "find", "grep", "rg", "tree", "wc", "file", "stat", "pwd", "diff", "nl",
              "sed", "awk", "git", "echo", "which", "type", "sort", "less", "od", "xxd"}
READ_ONLY = {"Read", "Glob", "Grep"}  # D2: a new call of any other tool makes a later repeat legitimate
CLASSES = ("rejected", "failing", "read", "run", "edit")


@dataclass
class Call:
    turn: int            # index of the answer holding the call (in the task's turns)
    pos: int             # position in the answer
    tool: str
    key: str
    cmd: str             # short text of the call, for listings
    raw: str             # result content as recorded
    norm: str
    is_error: bool
    cls: str
    rejected: str | None
    writes: bool         # a successful state change
    n_results: int       # results in the message that carried this one
    distinct: int        # distinct results in that message
    pairing: str = "unambiguous"   # unambiguous / matched / by position
    epoch: int = 0
    n: int = 1           # occurrence number of the stagnation key
    n_req: int = 1       # occurrence number of the call key alone (detector b)
    prev_idx: int = -1   # index (in the conversation's call list) of the previous occurrence of the stagnation key
    idx: int = 0
    raw_n: int = 1       # occurrence number without normalisation
    na: int = 1          # occurrence number counted in answers: the answers so far that hold this stagnation key


@dataclass
class Task:
    row: str
    name: str
    ok: bool
    timeout: bool
    turns: list[dict]
    convs: list[tuple[int, int]] = field(default_factory=list)          # [start, end) turn indexes
    calls: list[list[Call]] = field(default_factory=list)               # per conversation
    unpaired: int = 0

    @property
    def tag(self) -> str:
        return f"{self.row}:{self.name}"


def normalise(text: str, hits: collections.Counter[str] | None = None) -> str:
    for name, rx, rep in NORMALISERS:
        text, k = rx.subn(rep, text)
        if hits is not None and k:
            hits[name] += 1
    return text


def call_key(c: dict) -> str:
    inp = c.get("input")
    if c.get("name") == "Bash" and isinstance(inp, dict):
        inp = {k: v for k, v in inp.items() if k != "description"}
    return str(c.get("name")) + " " + json.dumps(inp, sort_keys=True)


def short(c: dict, n: int = 110) -> str:
    inp = c.get("input")
    if isinstance(inp, dict):
        s = inp.get("command") or inp.get("file_path") or json.dumps(inp, sort_keys=True)
    else:
        s = json.dumps(inp)
    s = str(c.get("name")) + ": " + " ".join(str(s).split())
    return s if len(s) <= n else s[:n] + "..."


def bash_writes(cmd: str) -> bool:
    return bool(WRITE_RE.search(HARMLESS.sub(" ", cmd)))


def first_prog(cmd: str) -> str:
    cmd = re.sub(r"^\s*(?:cd\s+\S+\s*(?:&&|;)\s*)+", "", cmd)
    m = re.match(r"\s*(?:\w+=\S+\s+)*([\w./-]+)", cmd)
    return os.path.basename(m.group(1)) if m else ""


def classify(c: dict, text: str, is_error: bool) -> tuple[str, str | None]:
    rej = rejection_class(text, is_error)
    if rej:
        return "rejected", rej
    if is_error or text.startswith("Exit code") or "Traceback (most recent call last)" in text or "FAILED (" in text:
        return "failing", None
    name = c.get("name")
    if name == "Read":
        return "read", None
    if name == "Bash":
        cmd = str((c.get("input") or {}).get("command", ""))
        return ("read" if first_prog(cmd) in READ_PROGS and not bash_writes(cmd) else "run"), None
    return "edit", None


def answer_key(u: dict) -> tuple[str, str]:
    return (str(u.get("text_sha256")), json.dumps(u.get("tool_uses") or [], sort_keys=True))


def load() -> tuple[list[tuple[str, dict]], list[str]]:
    rows: list[tuple[str, dict]] = []
    skipped: list[str] = []
    for dp, dns, fns in os.walk(ROOT):
        dns[:] = sorted(x for x in dns if "heldout" not in x.lower())
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            if not fn.endswith(".json") or "heldout" in p.lower() or "provenance" in p:
                continue
            try:
                with open(p, encoding="utf-8") as f:
                    d = json.load(f)
            except (OSError, ValueError):
                continue
            if not isinstance(d, dict) or d.get("suite") != "e2e2" or not isinstance(d.get("tasks"), list):
                continue
            name = os.path.relpath(p, ROOT).removesuffix(".json")
            if "--fake-engine" in (d.get("server_cmd") or []):
                skipped.append(name + " (fake engine dry run)")
                continue
            rows.append((name, d))
    rows.sort(key=lambda x: x[0])
    return rows, skipped


@dataclass
class Known:
    """Co-occurrence over all rows: how often a call and a result stand in the same message of a task."""
    both: collections.Counter[tuple[str, str, str]] = field(default_factory=collections.Counter)
    calls: collections.Counter[tuple[str, str]] = field(default_factory=collections.Counter)
    results: collections.Counter[tuple[str, str]] = field(default_factory=collections.Counter)

    def score(self, task: str, key: str, rid: str) -> float:
        n = self.both[(task, key, rid)]
        return n * n / (self.calls[(task, key)] * self.results[(task, rid)]) if n else 0.0


def result_id(r: dict) -> str:
    return f"{int(bool(r.get('is_error')))}|" + normalise(str(r.get("content", "")))


def known_results(rows: list[tuple[str, dict]]) -> Known:
    known = Known()
    for _, d in rows:
        for t in d["tasks"]:
            turns = t.get("turns") or []
            name = str(t.get("name"))
            for i in range(len(turns) - 1):
                uses = turns[i].get("tool_uses") or []
                res = (turns[i + 1].get("request") or {}).get("tool_results") or []
                if uses and len(res) == len(uses) and (turns[i + 1].get("request") or {}).get("messages") != 1:
                    keys, ids = {call_key(c) for c in uses}, {result_id(r) for r in res}
                    for k in keys:
                        known.calls[(name, k)] += 1
                        for r in ids:
                            known.both[(name, k, r)] += 1
                    for r in ids:
                        known.results[(name, r)] += 1
    return known


def pair(task: str, uses: list[dict], res: list[dict], known: Known) -> list[tuple[dict, str]]:
    """The result of each call, in call order, with how it was paired. In a message of different results a call and
    a result that are each other's strictly best co-occurrence score are paired first ("matched"), repeatedly; what
    is left is paired in the recorded order ("by position")."""
    ids = [result_id(r) for r in res]
    if len(set(ids)) == 1:
        return [(r, "unambiguous") for r in res]
    keys = [call_key(c) for c in uses]
    cl, rl = list(range(len(uses))), list(range(len(res)))
    out: dict[int, tuple[dict, str]] = {}
    while cl:
        found = None
        for j in cl:
            sc = sorted(((known.score(task, keys[j], ids[k]), k) for k in rl), reverse=True)
            if len({ids[k] for k in rl}) > 1 and (len(sc) < 2 or sc[0][0] > max(x for x, k in sc if ids[k] != ids[sc[0][1]])):
                k = min(k2 for x, k2 in sc if ids[k2] == ids[sc[0][1]])
                rivals = [known.score(task, keys[j2], ids[k]) for j2 in cl if keys[j2] != keys[j]]
                if not rivals or sc[0][0] > max(rivals):
                    found = (j, k)
                    break
        if found is None:
            break
        out[found[0]] = (res[found[1]], "matched")
        cl.remove(found[0])
        rl.remove(found[1])
    for j, k in zip(cl, rl, strict=False):
        out[j] = (res[k], "by position" if len({ids[x] for x in rl}) > 1 else "matched")
    return [out[j] for j in range(len(uses))]


def build(row: str, t: dict, norm_hits: collections.Counter[str], known: Known, definition: str = "d1") -> Task:
    turns = t.get("turns") or []
    task = Task(row, str(t.get("name")), bool(t.get("success")), bool(t.get("timeout")), turns)
    starts = [i for i, u in enumerate(turns) if i == 0 or (u.get("request") or {}).get("messages") == 1]
    for a, b in zip(starts, starts[1:] + [len(turns)], strict=True):
        task.convs.append((a, b))
        calls: list[Call] = []
        epoch = 0
        seen: collections.Counter[tuple[str, str, int]] = collections.Counter()
        seen_raw: collections.Counter[tuple[str, str, int]] = collections.Counter()
        seen_req: collections.Counter[str] = collections.Counter()
        last: dict[tuple[str, str, int], int] = {}
        answers: dict[tuple[str, str, int], set[int]] = collections.defaultdict(set)
        for i in range(a, b):
            uses = turns[i].get("tool_uses") or []
            if not uses:
                continue
            nxt = turns[i + 1] if i + 1 < b else None
            res = ((nxt or {}).get("request") or {}).get("tool_results") or []
            if nxt is None or len(res) != len(uses):
                task.unpaired += len(uses) if nxt is not None else 0
                continue
            distinct = len({json.dumps(r, sort_keys=True) for r in res})
            for j, (c, (r, how)) in enumerate(zip(uses, pair(task.name, uses, res, known), strict=False)):
                text, err = str(r.get("content", "")), bool(r.get("is_error"))
                cls, rej = classify(c, text, err)
                tool = str(c.get("name"))
                writes = (tool in EDIT_TOOLS and not err) or (
                    tool == "Bash" and rej is None and bash_writes(str((c.get("input") or {}).get("command", ""))))
                ev = Call(i, j, tool, call_key(c), short(c), text, f"{int(err)}|" + normalise(text, norm_hits), err, cls,
                          rej, writes, len(res), distinct, pairing=how, epoch=epoch, idx=len(calls))
                k = (ev.key, ev.norm, epoch)
                seen[k] += 1
                ev.n = seen[k]
                ev.prev_idx = last.get(k, -1)
                answers[k].add(i)
                ev.na = len(answers[k])
                last[k] = ev.idx
                kr = (ev.key, f"{int(err)}|" + text, epoch)
                seen_raw[kr] += 1
                ev.raw_n = seen_raw[kr]
                seen_req[ev.key] += 1
                ev.n_req = seen_req[ev.key]
                calls.append(ev)
                if definition == "d1":
                    bound = writes
                else:
                    bound = (tool in EDIT_TOOLS and not err) or (tool not in READ_ONLY and ev.n_req == 1)
                if bound:
                    epoch += 1
                    if definition == "d2":  # the boundary call itself is reachable from a later repeat
                        k2, kr2 = (ev.key, ev.norm, epoch), (ev.key, f"{int(err)}|" + text, epoch)
                        seen[k2], seen_raw[kr2], last[k2] = 1, 1, ev.idx
                        answers[k2].add(i)
        task.calls.append(calls)
    return task


def reordered(tasks: list[Task]) -> int:
    """Messages whose pairing is not the recorded order."""
    k = 0
    for t in tasks:
        for cs in t.calls:
            for turn in sorted({c.turn for c in cs}):
                res = (t.turns[turn + 1].get("request") or {}).get("tool_results") or []
                got = [c.raw for c in cs if c.turn == turn]
                k += got != [str(r.get("content", "")) for r in res]
    return k


def conv_of(task: Task, turn: int) -> int:
    return next(k for k, (a, b) in enumerate(task.convs) if a <= turn < b)


def after(task: Task, turn: int) -> tuple[int, float]:
    """Output tokens and server wall seconds of the task from the answer to the request carrying turn's results."""
    rest = task.turns[turn + 1:]
    return sum(int(u.get("output_tokens") or 0) for u in rest), sum(float(u.get("wall_s") or 0.0) for u in rest)


def pf(tasks: list[Task]) -> str:
    return f"{sum(not t.ok for t in tasks)} failing / {sum(t.ok for t in tasks)} passing"


def hist(c: collections.Counter) -> str:
    return ", ".join(f"{k}: {v}" for k, v in sorted(c.items(), key=lambda kv: (isinstance(kv[0], str), kv[0]))) or "-"


def option(name: str, choices: tuple[str, ...]) -> str:
    v = sys.argv[sys.argv.index(name) + 1] if name in sys.argv else choices[0]
    if v not in choices:
        sys.exit(f"{name}: one of {choices}")
    return v


def main() -> None:
    definition, pairing = option("--definition", ("d1", "d2")), option("--pairing", ("row", "all"))
    rows, skipped = load()
    known_all = known_results(rows)
    d1_tasks: list[Task] = []
    norm_hits: collections.Counter[str] = collections.Counter()
    tasks: list[Task] = []
    by_row: dict[str, list[Task]] = collections.defaultdict(list)
    meta: dict[str, dict] = {}
    for name, d in rows:
        meta[name] = d
        known = known_all if pairing == "all" else known_results([(name, d)])
        for t in d["tasks"]:
            tk = build(name, t, norm_hits, known, definition)
            if definition == "d2":
                d1_tasks.append(build(name, t, collections.Counter(), known, "d1"))
            tasks.append(tk)
            by_row[name].append(tk)
    allc = [(t, c) for t in tasks for cs in t.calls for c in cs]
    stag = [(t, c) for t, c in allc if c.n >= 2]

    print(f"# Stagnation T0, definition {definition.upper()}, pairing table per {pairing}, all counts [measured] on the "
          f"row records\n")
    print("## 0. Rows")
    print("row | binary | repeat flags | tasks | pass | answers | call events | stagnant calls | "
          "task runs with one (fail/pass) | requests that would carry a note")
    for name, d in rows:
        ts = by_row[name]
        cmd = d.get("server_cmd") or []
        flags = " ".join(f"{x} {cmd[i + 1]}" for i, x in enumerate(cmd[:-1]) if str(x).startswith(("--repeat", "--dup")))
        ce = [c for t in ts for cs in t.calls for c in cs]
        st = [t for t in ts if any(c.n >= 2 for cs in t.calls for c in cs)]
        notes = len({(t.tag, c.turn) for t in ts for cs in t.calls for c in cs if c.n >= 2})
        print(f"{name} | {str(d.get('server_binary')).removeprefix('carthage-server-')} | {flags or 'default'} | {len(ts)} | {sum(t.ok for t in ts)} | "
              f"{sum(len(t.turns) for t in ts)} | {len(ce)} | {sum(c.n >= 2 for c in ce)} | "
              f"{sum(not t.ok for t in st)}/{sum(t.ok for t in st)} | {notes}")
    print(f"skipped: {skipped}")
    print(f"total: rows {len(rows)}, task runs {len(tasks)} ({pf(tasks)}), answers {sum(len(t.turns) for t in tasks)}, "
          f"conversations {sum(len(t.convs) for t in tasks)}, call events {len(allc)}, calls of an answer whose "
          f"result count did not match {sum(t.unpaired for t in tasks)}")
    print(f"tools: {hist(collections.Counter(c.tool for _, c in allc))}")
    print(f"result classes: {hist(collections.Counter(c.cls for _, c in allc))}")
    print(f"state changes: {hist(collections.Counter(c.tool for _, c in allc if c.writes))}")

    print("\n## 1. Stagnant calls")
    print(f"stagnant calls {len(stag)} of {len(allc)} call events; task runs with at least one: "
          f"{pf([t for t in tasks if any(c.n >= 2 for cs in t.calls for c in cs)])}")
    print(f"by passing/failing task run: failing {sum(not t.ok for t, _ in stag)}, passing {sum(t.ok for t, _ in stag)}")
    print(f"occurrence number n (all): {hist(collections.Counter(c.n for _, c in stag))}")
    print(f"occurrence number n (failing runs): {hist(collections.Counter(c.n for t, c in stag if not t.ok))}")
    print(f"occurrence number n (passing runs): {hist(collections.Counter(c.n for t, c in stag if t.ok))}")
    longest: collections.Counter[int] = collections.Counter()
    longest_pf: dict[bool, collections.Counter[int]] = {True: collections.Counter(), False: collections.Counter()}
    for t in tasks:
        mx: dict[tuple[int, str, str, int], int] = {}
        for ci, cs in enumerate(t.calls):
            for c in cs:
                if c.n >= 2:
                    mx[(ci, c.key, c.norm, c.epoch)] = c.n
        for v in mx.values():
            longest[v] += 1
            longest_pf[t.ok][v] += 1
    print(f"streaks (one per stagnation key) by final length: all {hist(longest)}; failing {hist(longest_pf[False])}; "
          f"passing {hist(longest_pf[True])}")
    shape: collections.Counter[str] = collections.Counter()
    for t, c in stag:
        prev = t.calls[conv_of(t, c.turn)][c.prev_idx]
        where = "same answer" if prev.turn == c.turn else ("next answer" if prev.turn == c.turn - 1 else "later answer")
        shape[("adjacent" if c.prev_idx == c.idx - 1 else "non-adjacent") + ", " + where] += 1
    print(f"adjacency (previous occurrence is the call event right before / not) x where: {hist(shape)}")
    print("by result class x passing: " + "; ".join(
        f"{k}: {sum(c.cls == k and not t.ok for t, c in stag)} failing-run / {sum(c.cls == k and t.ok for t, c in stag)} "
        f"passing-run" for k in CLASSES))
    print(f"rejected stagnant calls by rejection class: {hist(collections.Counter(c.rejected for _, c in stag if c.rejected))}")
    print("by task (stagnant calls, runs with one / runs recorded, passes among the runs with one):")
    names = sorted({t.name for t in tasks})
    for nm in names:
        ts = [t for t in tasks if t.name == nm]
        w = [t for t in ts if any(c.n >= 2 for cs in t.calls for c in cs)]
        k = sum(c.n >= 2 for t in ts for cs in t.calls for c in cs)
        if k:
            print(f"  {nm}: {k} calls, {len(w)}/{len(ts)} runs, {sum(t.ok for t in w)} of them pass "
                  f"(all runs: {sum(t.ok for t in ts)}/{len(ts)} pass)")

    print("\n## 2. Detectors on the same data")
    # (a) an answer equal to the answer before it (G695 / G532), the server's end notice counted as the dropped repeat
    fires_a: list[tuple[Task, int, bool]] = []
    for t in tasks:
        for a, b in t.convs:
            for i in range(a + 1, b):
                u = t.turns[i]
                ended = END in (u.get("text") or "")
                if ended or (u.get("tool_uses") and answer_key(u) == answer_key(t.turns[i - 1])):
                    fires_a.append((t, i, ended))
    fires_b = [(t, c) for t, c in allc if c.n_req >= 2]
    stag_set = {(t.tag, c.turn, c.pos) for t, c in stag}

    def line(label: str, unit: str, fl: list[tuple[Task, int]]) -> None:
        tf = {t.tag for t, _ in fl if not t.ok}
        tp = {t.tag for t, _ in fl if t.ok}
        print(f"{label}: fires ({unit}) failing-run {sum(not t.ok for t, _ in fl)}, passing-run "
              f"{sum(t.ok for t, _ in fl)}; task runs covered: {len(tf)} of {sum(not t.ok for t in tasks)} failing, "
              f"{len(tp)} of {sum(t.ok for t in tasks)} passing")

    line("(a) whole answer repeats", "answers", [(t, i) for t, i, _ in fires_a])
    print(f"    of which the record shows the server's end notice (the repeat was dropped): {sum(e for _, _, e in fires_a)}")
    line("(b) request-only (tool + args seen before)", "calls", [(t, c.turn) for t, c in fires_b])
    line("(c) state-aware (same call, same result, no state change)", "calls", [(t, c.turn) for t, c in stag])
    b_not_c = [(t, c) for t, c in fires_b if (t.tag, c.turn, c.pos) not in stag_set]
    why: collections.Counter[str] = collections.Counter()
    for t, c in b_not_c:
        cs = t.calls[conv_of(t, c.turn)]
        prev = [p for p in cs[:c.idx] if p.key == c.key]
        same_res = any(p.norm == c.norm for p in prev)
        changed = prev[-1].epoch != c.epoch or prev[-1].writes
        why[("state changed since the last one" if changed else "no state change") + ", " +
            ("a result seen before" if same_res else "a new result") + (", passing run" if t.ok else ", failing run")] += 1
    print(f"(b) fires that (c) does not: {len(b_not_c)}: {hist(why)}")
    print("  the 'no state change, a new result' ones (a nondeterministic command, or a write the classifier missed):")
    for t, c in b_not_c:
        cs = t.calls[conv_of(t, c.turn)]
        prev = [p for p in cs[:c.idx] if p.key == c.key]
        if prev[-1].epoch == c.epoch and not prev[-1].writes and not any(p.norm == c.norm for p in prev):
            between = [x.cmd[:60] for x in cs[prev[-1].idx + 1:c.idx]]
            print(f"    {t.tag} answer {c.turn} {'pass' if t.ok else 'fail'} {c.cmd[:90]} | before {' '.join(prev[-1].raw.split())[:50]!r} "
                  f"now {' '.join(c.raw.split())[:50]!r} | between: {between[:4]}")
    c_turns = {(t.tag, c.turn) for t, c in stag}
    a_tasks = {t.tag for t, _, _ in fires_a}
    c_tasks = {t.tag for t, _ in stag}
    fail_tags = {t.tag for t in tasks if not t.ok}
    print(f"overlap by task run: (a) only {len(a_tasks - c_tasks)} ({len((a_tasks - c_tasks) & fail_tags)} failing), "
          f"(c) only {len(c_tasks - a_tasks)} ({len((c_tasks - a_tasks) & fail_tags)} failing), both {len(a_tasks & c_tasks)} "
          f"({len(a_tasks & c_tasks & fail_tags)} failing)")
    print(f"failing task runs covered by neither: {len(fail_tags - a_tasks - c_tasks)} of {len(fail_tags)}: "
          f"{hist(collections.Counter(x.split(':')[1] for x in fail_tags - a_tasks - c_tasks))}")
    print(f"(a) answers whose calls are in the record: {len([1 for _, _, e in fires_a if not e])}; of those with every "
          f"call stagnant under (c): {sum(1 for t, i, e in fires_a if not e and (t.tag, i) in c_turns)} "
          f"(an (a) fire outside (c) is a repeated answer whose results differ or whose results are not recorded)")

    def nxt_action(t: Task, turn: int) -> str:
        """What the answer to the request carrying turn's results does."""
        if turn + 1 >= len(t.turns):
            return "none (last)"
        u = t.turns[turn + 1]
        if END in (u.get("text") or ""):
            return "same answer (ended by the server)"
        uses = u.get("tool_uses") or []
        if not uses:
            return "text only"
        if answer_key(u) == answer_key(t.turns[turn]):
            return "same answer"
        if any(x.get("name") in EDIT_TOOLS for x in uses):
            return "edit"
        prev = {call_key(x) for x in t.turns[turn].get("tool_uses") or []}
        return "calls, some the same" if any(call_key(x) in prev for x in uses) else "different calls"

    print("\n(c) fires in PASSING runs, one line each (the harm proxy: read with the README's verdicts):")
    for t, c in stag:
        if t.ok:
            print(f"  {t.tag} answer {c.turn} call {c.pos} n={c.n} [{c.cls}] {c.cmd} => "
                  f"{' '.join(c.raw.split())[:70]!r} | then: {nxt_action(t, c.turn)}")
    print("(a) fires in PASSING runs:")
    for t, i, e in fires_a:
        if t.ok:
            uses = t.turns[i].get("tool_uses") or t.turns[i - 1].get("tool_uses") or []
            print(f"  {t.tag} answer {i} {'ENDED ' if e else ''}{short(uses[0]) if uses else 'text'} "
                  f"(calls {len(uses)}; stagnant under (c): {(t.tag, i) in c_turns}) | then: {nxt_action(t, i)}")
    print("(b)-only fires in PASSING runs by reason: see the split above; (b) fires in passing runs that (c) does not make "
          f"(after a state change or with a new result: calls the run used): {sum(1 for t, c in b_not_c if t.ok)}")

    print("\n## 3. Trigger point k (the k-th ANSWER holding one stagnation key, na = k)")
    print("k | requests where a key first reaches na=k (failing/passing runs) | task runs with na>=k (failing/passing) | after the first "
          "na=k point in failing runs: output tokens, server wall s (share of those runs' totals) | same for passing runs")
    for k in range(2, 9):
        hit = [(t, c) for t, c in stag if c.na == k and (c.prev_idx < 0 or t.calls[conv_of(t, c.turn)][c.prev_idx].na < k)]
        first: dict[str, tuple[Task, Call]] = {}
        for t, c in hit:
            if t.tag not in first or (c.turn, c.pos) < (first[t.tag][1].turn, first[t.tag][1].pos):
                first[t.tag] = (t, c)
        out = []
        for ok in (False, True):
            sel = [(t, c) for t, c in first.values() if t.ok == ok]
            tok = sum(after(t, c.turn)[0] for t, c in sel)
            wall = sum(after(t, c.turn)[1] for t, c in sel)
            ttok = sum(int(u.get("output_tokens") or 0) for t, _ in sel for u in t.turns)
            twall = sum(float(u.get("wall_s") or 0.0) for t, _ in sel for u in t.turns)
            out.append(f"{tok} tok, {wall:.0f} s ({100 * tok / ttok if ttok else 0:.0f}% / {100 * wall / twall if twall else 0:.0f}%)")
        print(f"{k} | {sum(not t.ok for t, _ in hit)}/{sum(t.ok for t, _ in hit)} | "
              f"{sum(not t.ok for t, _ in first.values())}/{sum(t.ok for t, _ in first.values())} | {out[0]} | {out[1]}")
    ft = [t for t in tasks if not t.ok]
    print(f"reference: all failing runs {len(ft)}, output tokens {sum(int(u.get('output_tokens') or 0) for t in ft for u in t.turns)}, "
          f"server wall {sum(float(u.get('wall_s') or 0.0) for t in ft for u in t.turns):.0f} s, task wall "
          f"{sum(float(meta[t.row]['tasks'][by_row[t.row].index(t)].get('wall_s') or 0) for t in ft):.0f} s")
    print("the same by the conversation's cumulative stagnant calls (any key), m = 1..6:")
    for m in range(1, 7):
        sel2: list[tuple[Task, int]] = []
        for t in tasks:
            for cs in t.calls:
                s = [c for c in cs if c.n >= 2]
                if len(s) >= m:
                    sel2.append((t, s[m - 1].turn))
                    break
        print(f"  m={m}: task runs {sum(not t.ok for t, _ in sel2)} failing / {sum(t.ok for t, _ in sel2)} passing; after it in "
              f"failing runs {sum(after(t, i)[0] for t, i in sel2 if not t.ok)} tok, "
              f"{sum(after(t, i)[1] for t, i in sel2 if not t.ok):.0f} s")
    print("what follows a stagnant result with no note, by na (the answer to the request that carries it; one count per request):")
    for ok in (False, True):
        foll: dict[int, collections.Counter[str]] = collections.defaultdict(collections.Counter)
        seen_req: set[tuple[str, int]] = set()
        for t, c in sorted(stag, key=lambda x: -x[1].na):
            if t.ok == ok and (t.tag, c.turn) not in seen_req:
                seen_req.add((t.tag, c.turn))
                foll[min(c.na, 6)][nxt_action(t, c.turn)] += 1
        for n in sorted(foll):
            print(f"  {'passing' if ok else 'failing'} runs, highest na in the request = {n}{'+' if n == 6 else ''}: {hist(foll[n])}")
    print("hard-stop proxy: runs by the first point a key reaches na = k, and whether a state change still follows it "
          "(a passing run with a later state change is a pass a stop at that point would probably have broken):")
    for k in range(2, 9):
        sel3 = []
        for t in tasks:
            best = None
            for ci, cs in enumerate(t.calls):
                for c in cs:
                    if c.na == k:
                        best = (ci, c)
                        break
                if best:
                    break
            if best:
                ci, c = best
                sel3.append((t, any(x.writes for x in t.calls[ci][c.idx + 1:])))
        print(f"  first na={k}: runs {len(sel3)}; a state change follows in {sum(w for _, w in sel3)} "
              f"({sum(w and t.ok for t, w in sel3)} pass: {sorted(t.tag for t, w in sel3 if w and t.ok)[:6]}); none follows in "
              f"{sum(not w for _, w in sel3)} ({sum((not w) and t.ok for t, w in sel3)} pass)")
    print("the same by fully stagnant answers: r = fully stagnant answers IN A ROW (answers with calls), first time r is reached:")
    for r in range(1, 7):
        sel4: list[tuple[Task, int, bool]] = []
        for t in tasks:
            for cs in t.calls:
                run, got = 0, None
                for turn in sorted({c.turn for c in cs}):
                    run = run + 1 if all(c.n >= 2 for c in cs if c.turn == turn) else 0
                    if run == r:
                        got = turn
                        break
                if got is not None:
                    sel4.append((t, got, any(c.writes for c in cs if c.turn > got)))
                    break
        fl = [(t, i) for t, i, _ in sel4 if not t.ok]
        print(f"  r={r}: runs {len(fl)} failing / {len(sel4) - len(fl)} passing; passing runs with a later state change "
              f"{sum(t.ok and w for t, _, w in sel4)} {sorted(t.tag for t, _, w in sel4 if t.ok and w)[:6]}; failing runs "
              f"with a later state change {sum((not t.ok) and w for t, _, w in sel4)}; after it in failing runs "
              f"{sum(after(t, i)[0] for t, i in fl)} tok, {sum(after(t, i)[1] for t, i in fl):.0f} s")

    print("\n## 4. After the server's reminder (G695 b, --repeat-turn-unedited remind)")
    print("The reminder is appended to the prompt by the server and is NOT in the record. Reconstructed: a row whose "
          "server has the option (stderr or binary) and does not run `--repeat-turn-unedited end`; an answer equal to "
          "the one before it, served with its calls, no successful edit earlier in the conversation -> the next "
          "request was reminded.")
    tot4: collections.Counter[str] = collections.Counter()
    n_rem = 0
    for name, d in rows:
        cmd = [str(x) for x in d.get("server_cmd") or []]
        tail = "\n".join(d.get("server_stderr_tail") or []) if isinstance(d.get("server_stderr_tail"), list) else str(d.get("server_stderr_tail"))
        spared_log = tail.count("repeat turn spared")
        startup = json.dumps(d.get("server_startup"))
        has = "unedited" in startup or "remind" in startup or spared_log > 0
        if "--repeat-turn-unedited" in cmd and cmd[cmd.index("--repeat-turn-unedited") + 1] == "end":
            has = False
        rem: list[str] = []
        for t in by_row[name]:
            for ci, (a, b) in enumerate(t.convs):
                for i in range(a + 1, b):
                    u = t.turns[i]
                    if not u.get("tool_uses") or answer_key(u) != answer_key(t.turns[i - 1]):
                        continue
                    edited = any(c.tool in EDIT_TOOLS and not c.is_error for c in t.calls[ci] if c.turn < i)
                    if edited:
                        continue
                    act = nxt_action(t, i)
                    later_edit = any(c.tool in EDIT_TOOLS and not c.is_error for c in t.calls[ci] if c.turn > i)
                    rem.append(f"{t.name}@{i}: {act}; later edit {later_edit}; task {'pass' if t.ok else 'fail'}")
                    if has:
                        tot4[act + (" -> pass" if t.ok else " -> fail")] += 1
                        n_rem += 1
        print(f"  {name}: option present {has} (stderr 'spared' lines in the kept tail: {spared_log}); spared repeats "
              f"with no earlier edit: {len(rem)}" + ("" if not rem else "\n      " + "\n      ".join(rem)))
    print(f"reminders reconstructed in rows with the option: {n_rem}; the next answer: {hist(tot4)}")

    print("\n## 5. Recovery")
    print("failed operation: a call event of class rejected or failing. recoverable: at least one answer follows it in "
          "its conversation. recovered (strict): a later call event of the same intent has class read/run/edit (it "
          "succeeded); intent = tool + (Bash: first program; Read/Edit: file_path). recovered at the next try: the FIRST later call of the "
          "same intent succeeded. recovered (loose): strict, or a successful edit follows and the task passes.")

    def intent(c: Call) -> str:
        body = json.loads(c.key.split(" ", 1)[1]) or {}
        return c.tool + ":" + (first_prog(str(body.get("command", ""))) if c.tool == "Bash" else str(body.get("file_path")))

    rec: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    rec_row: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for t in tasks:
        for ci, cs in enumerate(t.calls):
            for c in cs:
                if c.cls not in ("rejected", "failing"):
                    continue
                kind = ("rejected:" + str(c.rejected)) if c.rejected else (
                    "failing:exit code" if c.raw.startswith("Exit code") else
                    "failing:tool_use_error" if "<tool_use_error>" in c.raw or c.tool != "Bash" else
                    "failing:error text, exit 0" if not c.is_error else "failing:other is_error")
                later = cs[c.idx + 1:]
                recoverable = c.turn + 1 < t.convs[ci][1]
                strict = any(x.cls in ("read", "run", "edit") and intent(x) == intent(c) for x in later)
                same = [x for x in later if intent(x) == intent(c)]
                first_ok = bool(same) and same[0].cls in ("read", "run", "edit")
                loose = strict or (t.ok and any(x.tool in EDIT_TOOLS and not x.is_error for x in later))
                for bucket in (rec[kind], rec["ALL"], rec_row[t.row]):
                    bucket["failed"] += 1
                    bucket["recoverable"] += recoverable
                    bucket["strict"] += strict
                    bucket["first"] += first_ok
                    bucket["loose"] += loose
                    bucket["stagnant_repeat"] += c.n >= 2
    for title, table in (("class", rec), ("row", rec_row)):
        print(f"by {title}: failed | recoverable | recovered at the next try (rate) | recovered strict (rate) | recovered loose (rate) | of the failed, stagnant repeats")
        for k in sorted(table):
            v = table[k]
            r = v["recoverable"] or 1
            print(f"  {k}: {v['failed']} | {v['recoverable']} | {v['first']} ({100 * v['first'] / r:.0f}%) | {v['strict']} ({100 * v['strict'] / r:.0f}%) | "
                  f"{v['loose']} ({100 * v['loose'] / r:.0f}%) | {v['stagnant_repeat']}")

    print("\n## 6. Data gaps")
    ncut = sum(bool(CUT.search(c.raw)) for _, c in allc)
    print(f"result fields recorded: is_error, content (no hash, no call id). content is the first 300 characters plus "
          f"'...(+N chars)' when longer, so the full length is known and the text past 300 is not: cut results "
          f"{ncut} of {len(allc)} ({100 * ncut / len(allc):.1f}%).")
    at_cut = [(t, c) for t, c in stag if CUT.search(c.raw)]
    same_key_cut = sum(1 for t, c in allc if c.n_req >= 2 and CUT.search(c.raw))
    print(f"repeated calls (same tool + args) with a cut result: {same_key_cut}")
    print(f"stagnant calls whose equal results are cut (equal first 300 characters and equal length; a difference past the cut is invisible): "
          f"{len(at_cut)} of {len(stag)} ({sum(not t.ok for t, _ in at_cut)} failing-run, {sum(t.ok for t, _ in at_cut)} passing-run)")
    print(f"pairing of all call events: {hist(collections.Counter(c.pairing for _, c in allc))}; messages where the "
          f"matched pairing differs from the recorded order: {reordered(tasks)}")
    amb_pos = [(t, c) for t, c in stag if c.pairing == "by position"]
    print(f"stagnant calls by pairing: {hist(collections.Counter(c.pairing for _, c in stag))} (by position = the order "
          f"is not provable, G700 a)")
    print(f"  the cut ones by class: {hist(collections.Counter(c.cls for _, c in at_cut))}; in a single-result or "
          f"all-equal message: {sum(c.distinct == 1 for _, c in at_cut)}")
    either = {(t.tag, c.turn, c.pos) for t, c in at_cut} | {(t.tag, c.turn, c.pos) for t, c in amb_pos}
    print(f"stagnant calls ambiguous for either reason: {len(either)} of {len(stag)}; certain: {len(stag) - len(either)}")
    # the other direction: same call, same epoch, results differ only by order inside the message
    miss = 0
    for t in tasks:
        for cs in t.calls:
            for c in cs:
                if c.n >= 2 or c.n_req < 2 or c.pairing != "by position":
                    continue
                pool = {f"{int(bool(r.get('is_error')))}|" + normalise(str(r.get("content", "")))
                        for r in (t.turns[c.turn + 1].get("request") or {}).get("tool_results") or []}
                if any(p.key == c.key and p.epoch == c.epoch and not p.writes and p.norm in pool for p in cs[:c.idx]):
                    miss += 1
    print(f"calls NOT counted stagnant that would be under another pairing of their message's results: {miss}")
    print(f"normalisation: results a rule altered: {hist(norm_hits)}; stagnant calls with the rules {len(stag)}, "
          f"without {sum(c.raw_n >= 2 for _, c in allc)} (the rules add {len(stag) - sum(c.raw_n >= 2 for _, c in allc)})")
    added = [(t, c) for t, c in stag if c.raw_n < 2]
    for t, c in added[:12]:
        print(f"  added by a rule: {t.tag} answer {c.turn} n={c.n} {c.cmd[:80]}")
    print(f"last answers with tool calls and no recorded result (run cut by the timeout or the end): "
          f"{sum(1 for t in tasks for a, b in t.convs if t.turns[b - 1].get('tool_uses'))} task conversations")

    print("\n## 7. Delivery: a note appended to the repeated result in the prompt")
    req = collections.defaultdict(int)
    for t, c in stag:
        if c.na >= 2:
            req[(t.tag, c.turn)] = max(req[(t.tag, c.turn)], c.na)
    only_dup = len({(t.tag, c.turn) for t, c in stag} - set(req))
    print(f"(a copy of a call inside one answer is not annotated: `--dup-calls drop` serves one copy; requests whose "
          f"only stagnant results are such copies: {only_dup}; stagnant calls with na >= 2: {sum(c.na >= 2 for _, c in stag)})")
    tag_ok = {t.tag: t.ok for t in tasks}
    print(f"requests that would carry at least one note: {len(req)} of {sum(len(t.turns) for t in tasks)} "
          f"({sum(not tag_ok[k[0]] for k in req)} in failing runs, {sum(tag_ok[k[0]] for k in req)} in passing runs); "
          f"results annotated, one per call key and answer: "
          f"{len({(t.tag, c.turn, c.key) for t, c in stag if c.na >= 2})}")
    print(f"from na >= 3 only: requests {sum(v >= 3 for v in req.values())} of {sum(len(t.turns) for t in tasks)}; task "
          f"runs {pf([t for t in tasks if any(k[0] == t.tag and v >= 3 for k, v in req.items())])}")
    print(f"by the highest na in the request: {hist(collections.Counter(min(v, 6) for v in req.values()))} (6 = 6 or more)")
    print(f"task runs: {len({k[0] for k in req})} ({len({k[0] for k in req if not tag_ok[k[0]]})} failing, "
          f"{len({k[0] for k in req if tag_ok[k[0]]})} passing)")
    per: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0])
    for (tag, _), v in req.items():
        p = per[tag.split(":")[1] + (" PASS" if tag_ok[tag] else " fail")]
        p[0] += 1
        p[1] = max(p[1], v)
    for tag in {k[0] for k in req}:
        per[tag.split(":")[1] + (" PASS" if tag_ok[tag] else " fail")][2] += 1
    for k in sorted(per):
        print(f"  {k}: runs {per[k][2]}, requests with a note {per[k][0]}, highest na {per[k][1]}")
    print("passing runs that would see a note:")
    for tag in sorted({k[0] for k in req if tag_ok[k[0]]}):
        print(f"  {tag}: requests {sorted(k[1] + 1 for k in req if k[0] == tag)}, highest na {max(v for k, v in req.items() if k[0] == tag)}")
    if definition == "d2":
        compare(d1_tasks, tasks)


def seq(cs: list[Call], a: int, b: int) -> str:
    part = cs[a:b + 1]
    if len(part) > 7:
        part = part[:3] + part[-3:]
    return " -> ".join(f"{c.cmd[:46]} [{c.rejected or c.cls}{', edit ok' if c.tool in EDIT_TOOLS and not c.is_error else ''}]"
                       for c in part) + (f" ({b - a + 1} calls, middle left out)" if b - a + 1 > 7 else "")


def compare(d1: list[Task], d2: list[Task]) -> None:
    """Section 8: D1 against D2, call by call (the two builds hold the same call events in the same order)."""
    print("\n## 8. D1 (state-aware, a list of writing commands) against D2 (no list)")
    for k in (2, 3, 4, 8):
        for label, ts in (("D1", d1), ("D2", d2)):
            hit = [t for t in ts if any(c.na >= k for cs in t.calls for c in cs)]
            calls = sum(c.na >= k for t in ts for cs in t.calls for c in cs)
            print(f"k={k} {label}: calls with na >= k {calls}; task runs {pf(hit)}")
    fires = [(t, ci, c) for t in d2 for ci, cs in enumerate(t.calls) for c in cs if c.n >= 2 and t.ok]
    later = [(t, c) for t, ci, c in fires if any(x.writes for x in t.calls[ci][c.idx + 1:])]
    print(f"D2 fires in passing runs: {len(fires)} calls; a state change (D1's classifier) follows in the conversation "
          f"for {len(later)} of them, in {len({t.tag for t, _ in later})} of {len({t.tag for t, _, _ in fires})} runs: "
          f"{hist(collections.Counter(t.name for t in {t.tag: t for t, _ in later}.values()))}")
    print(f"  passing runs with a D2 fire and no later state change: "
          f"{sorted({t.tag for t, _, _ in fires} - {t.tag for t, _ in later})}")
    f1 = {t.tag for t in d1 if not t.ok and any(c.n >= 2 for cs in t.calls for c in cs)}
    f2 = {t.tag for t in d2 if not t.ok and any(c.n >= 2 for cs in t.calls for c in cs)}
    print(f"failing runs: D1 {len(f1)}, D2 {len(f2)}; D1 only {sorted(f1 - f2)}; D2 only {sorted(f2 - f1)}")
    print("task | failing runs with a stagnant call D1 / D2 | stagnant calls D1 / D2 | highest na D1 / D2")
    for name in ("undo", "weekdays", "winner", "roman"):
        cell = []
        for ts in (d1, d2):
            sel = [t for t in ts if t.name == name and not t.ok]
            cs = [c for t in sel for x in t.calls for c in x if c.n >= 2]
            cell.append((sum(any(c.n >= 2 for x in t.calls for c in x) for t in sel), len(cs), max((c.na for c in cs), default=0)))
        print(f"  {name} | {cell[0][0]} / {cell[1][0]} | {cell[0][1]} / {cell[1][1]} | {cell[0][2]} / {cell[1][2]}")
    only: dict[str, list[tuple[Task, list[Call], Call]]] = {"D1 only": [], "D2 only": []}
    both = 0
    for t1, t2 in zip(d1, d2, strict=True):
        for cs1, cs2 in zip(t1.calls, t2.calls, strict=True):
            for c1, c2 in zip(cs1, cs2, strict=True):
                both += c1.n >= 2 and c2.n >= 2
                if c1.n >= 2 and c2.n < 2:
                    only["D1 only"].append((t1, cs1, c1))
                elif c2.n >= 2 and c1.n < 2:
                    only["D2 only"].append((t2, cs2, c2))
    print(f"stagnant under both: {both}")
    for label, lst in only.items():
        why: collections.Counter[str] = collections.Counter()
        for t, cs, c in lst:
            mid = cs[c.prev_idx + 1:c.idx]
            if label == "D1 only":
                new = [x for x in mid if x.tool not in READ_ONLY and x.n_req == 1]
                r = ("a new " + "/".join(sorted({"rejected call" if x.rejected else x.cls + " command" for x in new}))
                     + " in between, not a write for D1") if new else "other"
            else:
                r = "a command D1 takes for a write, sent before: " + "/".join(
                    sorted({x.cls for x in mid if x.writes} or {"the earlier occurrence itself"}))
            why[r + (", passing run" if t.ok else ", failing run")] += 1
        print(f"{label}: {len(lst)} calls ({sum(not t.ok for t, _, _ in lst)} failing-run, {sum(t.ok for t, _, _ in lst)} "
              f"passing-run): {hist(why)}")
        shown: set[str] = set()
        for t, cs, c in sorted(lst, key=lambda x: (x[2].idx - x[2].prev_idx, x[0].tag)):
            if t.name in shown or len(shown) >= 3:
                continue
            shown.add(t.name)
            print(f"  example, {t.tag} ({'pass' if t.ok else 'fail'}), answers {cs[c.prev_idx].turn + 1} to {c.turn + 1}: "
                  f"{seq(cs, c.prev_idx, c.idx)}")


if __name__ == "__main__":
    main()
