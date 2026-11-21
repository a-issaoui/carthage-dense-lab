#!/usr/bin/env python3
"""Level B's per-token scores by token type: where in an assistant turn the quantised model's next-token distribution
leaves the reference's (tool-call structure, tool names, parameter keys, parameter values, prose).

The scores are the token files of ../../n35/gguf_levelb/q35_gguf_levelb.py (tokens_SOURCE_vs_REF.npz, keys
TASK.FIELD, one row per scored output position; ../../n35/p11/q35_levelb_native.py score_rows writes the fields):
  kl                KL(ref || model) over the full vocabulary, nats
  nll, nll_ref      the model's and the reference's NLL of the gold token (the recorded transcript's next token)
  changed           the reference's top-1 token id differs from the model's (the gold token plays no part)
  gold_is_top1_ref  the reference's top-1 is the gold token;  gold_is_top1: the model's top-1 is the gold token
  margin            the reference's top logit minus its second;  pos: the gold token's position in the sequence
The gold token of a row is ids[pos] of its task in ../../n35/route/seqs10.json (the sequences every level-B run is
teacher-forced on); its pieces are decoded one id at a time with the model's own tokenizer.json.

Each run of output tokens (part == 2, one assistant turn) is classified on its own text, in the XML dialect of the
model's template (native/anthropic_map.h): <tool_call> <function=NAME> <parameter=KEY> VALUE </parameter> </function>
</tool_call>. classify() is pure; a piece that holds both tag text and content takes the content's class.

  span_breakdown.py TOKENS.npz [...] --out OUT.json
"""
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
SEQS = HERE.parent.parent / "n35/route/seqs10.json"
TOKENIZER = Path("/models/carthage-archive/models/KAT-Coder-V2.5-Dev/tokenizer.json")
OUTPUT = 2  # seqs10.json's part of a token the model wrote

CALL_TAG, TOOL_NAME, PARAM_KEY, VALUE_EDIT, VALUE_OTHER, PROSE, THINKING = (
    "call_tag", "tool_name", "param_key", "param_value_edit", "param_value_other", "prose", "thinking")
CLASSES = (CALL_TAG, TOOL_NAME, PARAM_KEY, VALUE_EDIT, VALUE_OTHER, PROSE, THINKING)
EDIT_KEYS = ("old_string", "new_string")
CALL_OPEN, CALL_CLOSE, FN_OPEN, FN_CLOSE, PARAM_OPEN, PARAM_CLOSE = (
    "<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter=", "</parameter>")
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
MARGIN_LOW = 1.0  # the "close call" bound on the reference's margin, logits: the question's, not a tuned figure


# ---- the classes (pure) ----------------------------------------------------------------------------------------------
def _call(text: str, i: int, out: List[str]) -> int:
    """The inside of a call from text[i] (just after <tool_call>): fills out, returns the index after </tool_call>, or
    len(text) when the text ends first. Whitespace between the elements, and anything that is no element, is call_tag.
    """
    n = len(text)
    while i < n:
        if text.startswith(CALL_CLOSE, i):
            return i + len(CALL_CLOSE)
        opener = FN_OPEN if text.startswith(FN_OPEN, i) else PARAM_OPEN if text.startswith(PARAM_OPEN, i) else ""
        if not opener:  # whitespace, </function>, a cut or malformed tag: out[] is call_tag already
            i += 1
            continue
        a = i + len(opener)
        j = text.find(">", a)
        b = n if j < 0 else j  # a name or key the text cuts runs to its end
        out[a:b] = [TOOL_NAME if opener == FN_OPEN else PARAM_KEY] * (b - a)
        i = min(b + 1, n)
        if opener == FN_OPEN or j < 0:
            continue
        cls = VALUE_EDIT if text[a:b] in EDIT_KEYS else VALUE_OTHER
        e = text.find(PARAM_CLOSE, i)
        if e < 0:  # a cut value: up to the end, less a cut closing tag
            ks = range(min(len(PARAM_CLOSE) - 1, n - i), 0, -1)
            e = n - next((k for k in ks if text.endswith(PARAM_CLOSE[:k])), 0)
        lo = i + 1 if text.startswith("\n", i) and i < e else i  # the template's newline after the key
        hi = e - 1 if e < n and e > lo and text[e - 1] == "\n" else e  # and before the closing tag, once it is there
        out[lo:hi] = [cls] * (hi - lo)
        i = min(e + len(PARAM_CLOSE), n)
    return n


def char_classes(text: str) -> List[str]:
    """One class per character of an assistant turn's text."""
    out, i, n = [PROSE] * len(text), 0, len(text)
    while i < n:
        hits = [(k, tag) for tag in (CALL_OPEN, THINK_OPEN) if (k := text.find(tag, i)) >= 0]
        if not hits:
            break
        k, tag = min(hits)
        if tag == THINK_OPEN:  # a thinking span holds no call, whatever its text looks like
            e = text.find(THINK_CLOSE, k)
            i = n if e < 0 else e + len(THINK_CLOSE)
            out[k:i] = [THINKING] * (i - k)
            continue
        out[k:] = [CALL_TAG] * (n - k)
        i = _call(text, k + len(CALL_OPEN), out)
        out[i:] = [PROSE] * (n - i)
    return out


def classify(tokens: Sequence[str]) -> List[str]:
    """One class of CLASSES per token of an assistant turn, from the tokens' decoded strings. A token takes the class
    of its first character that is not call_tag (`=file` is param_key), or call_tag; an empty token takes its
    neighbour's (the next character's, else the previous one's)."""
    ch = char_classes("".join(tokens))
    out, a = [], 0
    for t in tokens:
        b = a + len(t)
        if a == b:
            out.append(ch[a] if a < len(ch) else ch[-1] if ch else PROSE)
        else:
            out.append(next((c for c in ch[a:b] if c != CALL_TAG), CALL_TAG))
        a = b
    return out


def output_runs(part: Sequence[int]) -> List[Tuple[int, int]]:
    """The [first, end) runs of output tokens of a sequence: its assistant turns."""
    runs, a = [], -1
    for i, p in enumerate(list(part) + [-1]):
        if p == OUTPUT and a < 0:
            a = i
        elif p != OUTPUT and a >= 0:
            runs.append((a, i))
            a = -1
    return runs


# ---- the table -------------------------------------------------------------------------------------------------------
def table(tok: Dict[str, np.ndarray], cls: np.ndarray) -> Dict[str, Dict[str, Any]]:
    """Pooled rows -> per class ("all" first, then the classes present in CLASSES order) the figures of the module's
    text; kl_share is the class's part of the summed KL, top1_agreement the share of rows with changed false."""
    total = float(tok["kl"].sum())
    out: Dict[str, Dict[str, Any]] = {}
    for name in ("all",) + CLASSES:
        m = np.ones(cls.size, bool) if name == "all" else cls == name
        if not m.any():
            continue
        kl, d = tok["kl"][m], (tok["nll"] - tok["nll_ref"])[m]
        out[name] = {"n": int(m.sum()), "kl_mean": float(kl.mean()), "kl_p99": float(np.percentile(kl, 99)),
                     "kl_share": float(kl.sum() / total) if total else 0.0,
                     "top1_agreement": float(1.0 - tok["changed"][m].mean()),
                     "gold_is_top1_ref": float(tok["gold_is_top1_ref"][m].mean()),
                     "gold_is_top1": float(tok["gold_is_top1"][m].mean()),
                     "ref_margin_lt_1": float((tok["margin"][m] < MARGIN_LOW).mean()),
                     "delta_nll_mean": float(d.mean())}
    return out


FIELDS = ("kl", "nll", "nll_ref", "changed", "margin", "gold_is_top1_ref", "gold_is_top1")


def sequence_classes(seqs: Dict[str, Any], tokenizer: Any, task: str) -> Tuple[List[str], Dict[str, Any]]:
    """One task's class per token position ("" outside the output runs) and the census of its turns."""
    s = seqs[task]
    cls = [""] * len(s["ids"])
    census: Dict[str, Any] = {"turns": 0, "calls": 0, "tools": {}, "edit_values": 0, "think_spans": 0}
    for a, b in output_runs(s["part"]):
        toks = [tokenizer.decode([i], skip_special_tokens=False) for i in s["ids"][a:b]]
        cls[a:b] = classify(toks)
        text = "".join(toks)
        census["turns"] += 1
        census["calls"] += text.count(CALL_OPEN)
        census["think_spans"] += text.count(THINK_OPEN)
        census["edit_values"] += sum(text.count(f"{PARAM_OPEN}{k}>") for k in EDIT_KEYS)
        for piece in text.split(FN_OPEN)[1:]:
            name = piece.split(">", 1)[0]
            census["tools"][name] = census["tools"].get(name, 0) + 1
    return cls, census


def breakdown(npz: Any, seqs: Dict[str, Any], tokenizer: Any) -> Dict[str, Any]:
    """One token file -> its table over the pooled rows of its tasks, and the census of the scored text."""
    groups = sorted({k.rsplit(".", 1)[0] for k in npz.files})
    rows: Dict[str, List[np.ndarray]] = {}
    census: Dict[str, Any] = {}
    for g in groups:
        task = g.split(".", 1)[0]
        cls, census[g] = sequence_classes(seqs, tokenizer, task)
        pos = npz[f"{g}.pos"]
        c = np.array(cls)[pos]
        assert (c != "").all(), f"{g}: a row outside the output runs"
        assert (np.array(seqs[task]["part"])[pos] == npz[f"{g}.cat"]).all(), f"{g}: rows off the sequence"
        rows.setdefault("cls", []).append(c)
        for f in FIELDS:
            rows.setdefault(f, []).append(npz[f"{g}.{f}"])
    tok = {k: np.concatenate(v) for k, v in rows.items()}
    total = {k: sum(c[k] for c in census.values()) for k in ("turns", "calls", "edit_values", "think_spans")}
    total["tools"] = {}
    for c in census.values():
        for name, n in c["tools"].items():
            total["tools"][name] = total["tools"].get(name, 0) + n
    return {"tasks": groups, "rows": int(tok["kl"].size), "census": total, "census_by_task": census,
            "classes": table(tok, tok["cls"])}


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("tokens", nargs="+", type=Path, help="token files (TASK.FIELD arrays)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seqs", type=Path, default=SEQS)
    ap.add_argument("--tokenizer", type=Path, default=TOKENIZER, help="the model's tokenizer.json (data only)")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    seqs = json.loads(a.seqs.read_text())["sequences"]
    tokenizer = Tokenizer.from_file(str(a.tokenizer))
    out: Dict[str, Any] = {
        "what": "level B's per-token scores by token type (span_breakdown.py); every figure is [measured]",
        "fields": {"kl_mean / kl_p99": "KL(ref || model), nats", "kl_share": "the class's part of the file's summed KL",
                   "top1_agreement": "share of rows whose model top-1 id equals the reference's (1 - changed)",
                   "gold_is_top1_ref / gold_is_top1": "share of rows whose reference / model top-1 is the "
                                                      "transcript's token",
                   "ref_margin_lt_1": "share of rows whose reference top logit leads its second by less than "
                                      f"{MARGIN_LOW}",
                   "delta_nll_mean": "mean of nll - nll_ref on the transcript's token, nats"},
        "classes": {"call_tag": "<tool_call>, </tool_call>, <function=, <parameter=, >, </parameter>, </function>, "
                                "the whitespace between them and the template's one newline at each end of a value",
                    "param_value_edit": f"values of the keys {', '.join(EDIT_KEYS)}",
                    "param_value_other": "every other value",
                    "prose": "everything outside a call, the newline between two calls included"},
        "sequences": "<repo-root>/research/n5/results/n35/route/seqs10.json",
        "tokenizer": f"<models>/{a.tokenizer.parent.name}/{a.tokenizer.name}", "files": {}}
    for f in a.tokens:
        with np.load(f) as z:
            r = out["files"][f"<scratch>/{f.name}"] = breakdown(z, seqs, tokenizer)
        print(f"{f.name}: {r['rows']} rows, {r['census']['calls']} calls, {r['census']['edit_values']} edit values")
        print(f"  {'class':18} {'n':>5} {'kl_mean':>8} {'kl_p99':>8} {'kl_share':>8} {'top1_agr':>8} {'gold_ref':>8} "
              f"{'gold':>6} {'margin<1':>8} {'d_nll':>8}")
        for name, c in r["classes"].items():
            print(f"  {name:18} {c['n']:5d} {c['kl_mean']:8.4f} {c['kl_p99']:8.4f} {c['kl_share']:8.4f} "
                  f"{c['top1_agreement']:8.4f} {c['gold_is_top1_ref']:8.4f} {c['gold_is_top1']:6.4f} "
                  f"{c['ref_margin_lt_1']:8.4f} {c['delta_nll_mean']:+8.4f}")
    a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
