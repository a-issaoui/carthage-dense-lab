#!/usr/bin/env python3
"""N35 KAT speculative decoding, part 1: what a draft would have had accepted, measured offline on the model's own
greedy outputs (../route/seqs10.json: 10 E2E-2 tasks, 12,525 output tokens, each with its real context). CPU only.

    python3 -B q35_spec_accept.py [TOKENIZER.json]      -> spec_accept.json beside this file

Exact under greedy: the model's next token at every output position is known (it is the transcript), so the number of
drafted tokens a verify pass would accept is counted, not estimated. The loop is the real one: a pass of K drafts
accepts the a leading drafts equal to the model's tokens and yields a + 1 tokens (the token after the accepted run is
the pass's own output); decoding resumes there.

(a) copy-from-context drafts: the suffix of the tokens so far (prefix + inputs + earlier output) is matched against
    every earlier position; the draft is the K tokens that followed the earlier occurrence (a source that reaches the
    present continues into the draft itself, as an LZ77 copy does). Two sources: "longest" = the longest suffix match
    (capped at 32 tokens), the most recent among equals; "recent" = the most recent occurrence of the last n_min
    tokens. A draft is made only when the match is at least n_min tokens.
(b) forced tokens [estimate]: a trigger is a context of 1..6 tokens that, in the OTHER nine tasks, was seen at 10 or
    more output positions of 3 or more tasks and always followed by the same token. A held-out position is "forced"
    when the longest such trigger predicts it, it is predicted correctly, and it lies in the tool-call scaffold (tags,
    parameter names and the newlines between them, found by a regular expression on the decoded text). The method
    cannot tell a grammar's forced token from a habit of the model on ten Python tasks: it is an estimate, and its
    held-out precision is reported.
The token strings come from the model's tokenizer.json, read as JSON only (untrusted data: no code is loaded from it).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROUTE = HERE.parent / "route"
TOKENIZER = "/models/carthage-archive/models/KAT-Coder-V2.5-Dev/tokenizer.json"
MCAP = 32                      # a suffix match is measured up to this many tokens
MAXROWS = 33                   # a pass holds at most 32 drafted or forced rows + the row that feeds them
KS = (4, 8, 16, 32)
NMINS = (2, 3, 4, 6, 8, 12, 16)
TRIG_M, TRIG_COUNT, TRIG_TASKS = 6, 10, 3
EDIT_ARGS = {"old_string", "new_string", "content", "new_source"}
CLASSES = ("scaffold", "edit_args", "bash_command", "bash_description", "path_args", "other_args", "prose")


def load(tokenizer: str = TOKENIZER) -> list[dict]:
    s = json.loads((ROUTE / "seqs10.json").read_text())
    tk = json.loads(Path(tokenizer).read_text())
    inv = {v: k for k, v in tk["model"]["vocab"].items()}
    inv.update({a["id"]: a["content"] for a in tk["added_tokens"]})
    seqs = []
    for name, q in s["sequences"].items():
        ids, part = np.array(q["ids"], np.int64), np.array(q["part"], np.uint8)
        edge = np.flatnonzero(np.diff(np.concatenate([[0], (part == 2).astype(np.int8), [0]])))
        sq = {"name": name, "run": q["run"], "ids": ids, "part": part, "runs": list(zip(edge[::2].tolist(), edge[1::2].tolist())),
              "cut_tool_results": q["tool_results_cut_at_300_chars"]}
        sq["cls"] = classify(sq, inv)
        sq.update(matches(ids, part))
        seqs.append(sq)
    forced_tokens(seqs)
    return seqs


def classify(sq: dict, inv: dict) -> np.ndarray:
    """Per token: the index in CLASSES of an output token (-1 elsewhere), from the decoded text of its generated run."""
    cls = np.full(len(sq["ids"]), -1, np.int8)
    for s, e in sq["runs"]:
        strs = [inv[int(i)].replace("Ġ", " ").replace("Ċ", "\n") for i in sq["ids"][s:e]]
        text = "".join(strs)
        ch = np.full(len(text) + 1, CLASSES.index("prose"), np.int8)
        for m in re.finditer(r"<tool_call>\n<function=([^>\n]+)>\n(.*?)</function>\n</tool_call>", text, re.S):
            ch[m.start():m.end()] = CLASSES.index("scaffold")
            for p in re.finditer(r"<parameter=([^>\n]+)>\n(.*?)\n</parameter>\n", m.group(2), re.S):
                fn, pn = m.group(1), p.group(1)
                c = ("edit_args" if pn in EDIT_ARGS else "path_args" if pn in ("file_path", "path", "notebook_path") else
                     "bash_command" if (fn, pn) == ("Bash", "command") else "bash_description" if pn == "description" else "other_args")
                ch[m.start(2) + p.start(2):m.start(2) + p.end(2)] = CLASSES.index(c)
        for m in re.finditer(r"(?<=</tool_call>)\s+(?=<tool_call>)", text):
            ch[m.start():m.end()] = CLASSES.index("scaffold")
        at = np.cumsum([0] + [len(x) for x in strs])[:-1]
        cls[s:e] = ch[at]
    return cls


def matches(ids: np.ndarray, part: np.ndarray) -> dict:
    """Per output position t: mlen = the longest suffix match of ids[:t] against an earlier position, src_long = the
    position after that earlier occurrence (the most recent one), src_rec[n] = the position after the most recent
    occurrence of the last n tokens (-1: none)."""
    T = len(ids)
    mlen, src_long = np.zeros(T, np.int16), np.full(T, -1, np.int32)
    src_rec = {n: np.full(T, -1, np.int32) for n in NMINS}
    for t in np.flatnonzero(part == 2).tolist():
        ps = np.arange(1, t)
        m, alive = np.zeros(ps.size, np.int16), np.ones(ps.size, bool)
        for d in range(1, min(MCAP, t) + 1):
            alive &= ps >= d
            alive[alive] = ids[ps[alive] - d] == ids[t - d]
            if not alive.any():
                break
            m += alive
        if ps.size and m.max() >= 1:
            mlen[t] = m.max()
            src_long[t] = ps[np.flatnonzero(m == m.max())[-1]]
        for n in NMINS:
            w = np.flatnonzero(m >= n)
            if w.size:
                src_rec[n][t] = ps[w[-1]]
    return {"mlen": mlen, "src_long": src_long, "src_rec": src_rec}


def forced_tokens(seqs: list[dict]) -> None:
    """Leave-one-task-out triggers (module docstring). Sets per sequence: trig_ok / trig_bad (a trigger predicts the
    position, rightly / wrongly) and forced_run[t] = the forced scaffold tokens in a row from t."""
    tabs = []
    for sq in seqs:
        tab: dict = defaultdict(Counter)
        ids = sq["ids"].tolist()
        for s, e in sq["runs"]:
            for t in range(s, e):
                for m in range(1, TRIG_M + 1):
                    tab[tuple(ids[t - m:t])][ids[t]] += 1
        tabs.append(tab)
    for i, sq in enumerate(seqs):
        ids, T = sq["ids"].tolist(), len(sq["ids"])
        ok, bad = np.zeros(T, bool), np.zeros(T, bool)
        memo: dict = {}

        def pred(key: tuple) -> int | None:
            if key not in memo:
                nxt: Counter = Counter()
                tasks = 0
                for j, tab in enumerate(tabs):
                    if j != i and key in tab:
                        nxt.update(tab[key])
                        tasks += 1
                memo[key] = next(iter(nxt)) if len(nxt) == 1 and tasks >= TRIG_TASKS and sum(nxt.values()) >= TRIG_COUNT else None
            return memo[key]
        for s, e in sq["runs"]:
            for t in range(s, e):
                for m in range(TRIG_M, 0, -1):
                    p = pred(tuple(ids[t - m:t]))
                    if p is not None:
                        ok[t], bad[t] = p == ids[t], p != ids[t]
                        break
        forced = ok & (sq["cls"] == CLASSES.index("scaffold"))
        run = np.zeros(T + 1, np.int32)
        for t in range(T - 1, -1, -1):
            run[t] = run[t + 1] + 1 if forced[t] else 0
        sq.update(trig_ok=ok, trig_bad=bad, forced=forced, forced_run=run[:T])


def cprefix(ids: np.ndarray, p: int, t: int, cap: int) -> int:
    n, T = 0, len(ids)
    while n < cap and t + n < T and ids[p + n] == ids[t + n]:
        n += 1
    return n


def simulate(sq: dict, source: str | None, n_min: int = 0, K: int = 0, forced: bool = False, kfun=None) -> list[tuple]:  # noqa: ANN001
    """The decode loop of one task. Events (t, f, k, a, y): a pass at output position t with f forced rows, then k
    drafted rows of which a are accepted, yielding y tokens (y = f + a + 1, cut at the end of the generated run).
    source: "longest" | "recent" | None (no copy drafts). kfun(match length) -> K overrides K."""
    ids, ev = sq["ids"], []
    for s, e in sq["runs"]:
        t = s
        while t < e:
            f = min(int(sq["forced_run"][t]), e - t, MAXROWS - 1) if forced else 0
            t2, k, a = t + f, 0, 0
            if source and t2 < e:
                m = int(sq["mlen"][t2])
                p = int(sq["src_long"][t2]) if source == "longest" else int(sq["src_rec"][n_min][t2])
                if p >= 0 and m >= n_min:
                    k = min(kfun(m) if kfun else K, MAXROWS - 1 - f)
                    a = min(cprefix(ids, p, t2, k), e - t2)
            y = min(f + a + 1, e - t)
            ev.append((t, f, k, a, y))
            t += y
    return ev


def summarise(seqs: list[dict], evs: list[list[tuple]]) -> dict:
    n_out = sum(e - s for sq in seqs for s, e in sq["runs"])
    by_cls, cls_n, acc, per_task = Counter(), Counter(), [], {}
    forced_n = passes = 0
    for sq, ev in zip(seqs, evs, strict=True):
        got = 0
        for c in sq["cls"][sq["part"] == 2].tolist():
            cls_n[c] += 1
        for t, f, k, a, _ in ev:
            passes += 1
            forced_n += f
            if k:
                acc.append(a)
                got += a
                for c in sq["cls"][t + f:t + f + a].tolist():
                    by_cls[c] += 1
        per_task[sq["name"]] = round(got / sum(e - s for s, e in sq["runs"]), 4)
    a = np.array(acc if acc else [0])
    bins = ((0, 0), (1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32))
    return {
        "output_tokens": n_out, "attempts": len(acc), "attempts_per_output_token": round(len(acc) / n_out, 4),
        "share_of_output_from_accepted_drafts": round(float(a.sum()) / n_out if acc else 0.0, 4),
        "mean_accepted_per_attempt": round(float(a.mean()), 3) if acc else 0.0,
        "accepted_quartiles": [int(x) for x in np.percentile(a, [25, 50, 75])],
        "attempts_with_none_accepted": round(float((a == 0).mean()), 4) if acc else 0.0,
        "accepted_run_histogram": {f"{lo}" if lo == hi else f"{lo}-{hi}": int(((a >= lo) & (a <= hi)).sum()) if acc else 0 for lo, hi in bins},
        "model_passes_per_output_token": round(passes / n_out, 4), "forced_tokens": forced_n,
        "per_task_share": per_task, "per_task_share_min_max": [min(per_task.values()), max(per_task.values())],
        "share_from_drafts_by_class": {CLASSES[c]: round(by_cls[c] / cls_n[c], 4) for c in sorted(cls_n)},
    }


def configs() -> list[tuple]:
    """(label, source, n_min, K, kfun)"""
    out = [(f"{src}_n{n}_K{K}", src, n, K, None) for src in ("longest", "recent") for n in NMINS for K in KS]
    out += [(f"longest_n{n}_Kmatch", "longest", n, 0, "match") for n in NMINS]
    return out


def kfun_of(tag):  # noqa: ANN001, ANN201
    return (lambda m: max(2, min(32, m))) if tag == "match" else None


def main() -> int:
    seqs = load(sys.argv[1] if len(sys.argv) > 1 else TOKENIZER)
    n_out = sum(int((sq["part"] == 2).sum()) for sq in seqs)
    cls = np.concatenate([sq["cls"][sq["part"] == 2] for sq in seqs])
    ok = np.concatenate([sq["trig_ok"][sq["part"] == 2] for sq in seqs])
    bad = np.concatenate([sq["trig_bad"][sq["part"] == 2] for sq in seqs])
    scaf = cls == CLASSES.index("scaffold")
    mlen = np.concatenate([sq["mlen"][sq["part"] == 2] for sq in seqs])
    rows = {}
    for label, src, n, K, tag in configs():
        rows[label] = summarise(seqs, [simulate(sq, src, n, K, kfun=kfun_of(tag)) for sq in seqs])
    fr = [simulate(sq, None, forced=True) for sq in seqs]
    runs = np.array([f for ev in fr for _, f, _, _, _ in ev if f])
    per_task_forced = {sq["name"]: round(float(sq["forced"][sq["part"] == 2].mean()), 4) for sq in seqs}
    out = {
        "what": "KAT-Coder-V2.5-Dev: tokens a draft would have had accepted, counted on the model's own greedy outputs",
        "label": "measured on ../route/seqs10.json (10 E2E-2 tasks, exact under greedy) unless a field says estimate",
        "limits": "ten Python edit tasks of one client and one system prompt; tool results past 300 characters are cut in the stored "
                  "transcripts (cut_tool_results per task), so text the model later copied from a long result is missing from the "
                  "context here: the copy acceptance is a lower bound on those tasks; the <|im_end|> that closes a turn is not "
                  "counted as an output token (seqs10.json marks it as input)",
        "output_tokens": n_out, "tasks": {sq["name"]: {"output_tokens": int((sq["part"] == 2).sum()), "turns": len(sq["runs"]),
                                                        "cut_tool_results": sq["cut_tool_results"], "run": sq["run"]} for sq in seqs},
        "output_classes": {"share": {c: round(float((cls == i).mean()), 4) for i, c in enumerate(CLASSES)},
                           "label": "measured: a regular expression over the decoded output (tool-call tags and parameter blocks); "
                                    "edit_args = old_string / new_string / content values, scaffold = tags, names and their newlines"},
        "suffix_match_length_at_output_positions": {f">={n}": round(float((mlen >= n).mean()), 4) for n in (1, *NMINS, 32)},
        "a_copy_from_context": {"parameters": {"n_min": NMINS, "K": KS, "sources": ["longest", "recent"], "match_cap": MCAP,
                                               "Kmatch": "K = the match length, between 2 and 32"}, "rows": rows},
        "b_forced_tokens": {
            "label": "estimate (module docstring: leave-one-task-out triggers of 1..%d tokens seen >= %d times in >= %d other tasks, "
                     "always with the same next token)" % (TRIG_M, TRIG_COUNT, TRIG_TASKS),
            "scaffold_share_of_output": round(float(scaf.mean()), 4),
            "trigger_predicts_any_class": {"share_of_output": round(float((ok | bad).mean()), 4), "right": int(ok.sum()), "wrong": int(bad.sum()),
                                           "held_out_precision": round(float(ok.sum() / max(1, (ok | bad).sum())), 4)},
            "trigger_predicts_scaffold": {"share_of_output": round(float(((ok | bad) & scaf).mean()), 4), "right": int((ok & scaf).sum()),
                                          "wrong": int((bad & scaf).sum()),
                                          "held_out_precision": round(float((ok & scaf).sum() / max(1, ((ok | bad) & scaf).sum())), 4)},
            "forced_share_of_output": round(float((ok & scaf).mean()), 4), "forced_share_of_scaffold": round(float((ok & scaf).sum() / scaf.sum()), 4),
            "forced_share_per_task": per_task_forced, "forced_share_per_task_min_max": [min(per_task_forced.values()), max(per_task_forced.values())],
            "forced_runs": {"count": int(runs.size), "mean_tokens": round(float(runs.mean()), 2), "quartiles": [int(x) for x in np.percentile(runs, [25, 50, 75])],
                            "max": int(runs.max())},
            "right_outside_scaffold_not_counted": int((ok & ~scaf).sum()),
            "note": "tokens a trigger predicts outside the scaffold (the workspace path after file_path, a repeated import) are habits "
                    "of these tasks, not grammar: copy drafts take them, the forced count does not",
        },
        "c_draft_model": "not measurable offline: a draft model's acceptance needs the draft model run on these contexts; "
                         "q35_spec_model.py gives the acceptance it must reach instead (break-even curve)",
    }
    (HERE / "spec_accept.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("a_copy_from_context", "tasks")}, indent=1))
    for label, r in rows.items():
        print(f"{label:22s} share {r['share_of_output_from_accepted_drafts']:.3f} attempts/tok {r['attempts_per_output_token']:.3f} "
              f"mean acc {r['mean_accepted_per_attempt']:5.2f} none {r['attempts_with_none_accepted']:.2f} passes/tok {r['model_passes_per_output_token']:.3f} "
              f"tasks {r['per_task_share_min_max']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
