"""span_breakdown: the class of each token of an assistant turn in the XML tool-call dialect, and the class table."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "research/n5/results/n37/gptq/span_breakdown.py"
_spec = importlib.util.spec_from_file_location("span_breakdown", TOOL)
assert _spec and _spec.loader
S = importlib.util.module_from_spec(_spec)
sys.modules["span_breakdown"] = S
_spec.loader.exec_module(S)

T, N, K, E, O, P, TH = ("call_tag", "tool_name", "param_key", "param_value_edit", "param_value_other", "prose",
                        "thinking")

# the pieces as the KAT tokenizer cuts them (seqs10.json): `=file` and `=new` join the `=` to the key's first piece
READ = ["<tool_call>", "\n", "<", "function", "=", "Read", ">", "\n", "<", "parameter", "=file", "_path", ">", "\n",
        "/tmp", "/w", ".py", "\n", "</", "parameter", ">", "\n", "</", "function", ">", "\n", "</tool_call>"]
READ_C = [T, T, T, T, T, N, T, T, T, T, K, K, T, T, O, O, O, T, T, T, T, T, T, T, T, T, T]
EDIT = ["<tool_call>", "\n", "<", "function", "=", "Edit", ">", "\n",
        "<", "parameter", "=file", "_path", ">", "\n", "a", ".py", "\n", "</", "parameter", ">", "\n",
        "<", "parameter", "=", "old", "_string", ">", "\n",
        "def", " f", "():", "\n", "   ", " pass", "\n", "</", "parameter", ">", "\n",
        "<", "parameter", "=new", "_string", ">", "\n", "x", " =", " 1", "\n", "</", "parameter", ">", "\n",
        "</", "function", ">", "\n", "</tool_call>"]
EDIT_C = [T, T, T, T, T, N, T, T,
          T, T, K, K, T, T, O, O, T, T, T, T, T,
          T, T, T, K, K, T, T,
          E, E, E, E, E, E, T, T, T, T, T,
          T, T, K, K, T, T, E, E, E, T, T, T, T, T,
          T, T, T, T, T]


def test_complete_call_with_prose_around():
    toks = ["I", " will", " edit", ".", "\n\n"] + EDIT + ["\n", "Done", "."]
    assert len(EDIT) == len(EDIT_C)
    assert S.classify(toks) == [P] * 5 + EDIT_C + [P] * 3


def test_two_calls_in_a_row():
    assert len(READ) == len(READ_C)
    assert S.classify(READ + ["\n"] + EDIT) == READ_C + [P] + EDIT_C
    assert S.classify(READ + READ) == READ_C + READ_C


def test_truncated_calls():
    # a prefix of a call keeps the whole call's classes, but for a value's last newline: it is the template's only
    # once the closing tag follows; cut there, it is still value
    for cut in range(len(EDIT) + 1):
        want = EDIT_C[:cut]
        if cut > 1 and EDIT[cut - 1] == "\n" and want[-1] == T and want[-2] in (E, O):
            want[-1] = want[-2]
        assert S.classify(EDIT[:cut]) == want, cut
    # cut inside the closing tag's own text: the partial tag is not value
    cut = ["<tool_call>", "<function=", "Edit", ">", "<parameter=", "old_string", ">", "\n", "a", "\n", "</par"]
    assert S.classify(cut) == [T, T, N, T, T, K, T, T, E, T, T]
    assert S.classify(["<tool_call>", "\n", "<function=", "Ba"]) == [T, T, T, N]
    assert S.classify(["<tool_call>", "<function=Bash>", "<parameter=", "comm"]) == [T, N, T, K]


def test_think_span():
    think = ["<think>", "\n", "plan", ":", " <", "tool", "_call", ">", " later", "\n", "</think>"]
    toks = think + ["\n\n", "ok", "\n"] + READ
    assert S.classify(toks) == [TH] * 11 + [P] * 3 + READ_C
    assert S.classify(["<think>", "never", " closed"]) == [TH] * 3


def test_merged_and_odd_pieces():
    # a piece that holds tag text and content takes the content's class; a value keeps inner newlines and blank lines
    assert S.classify(["<tool_call>\n<function=Bash", ">\n<parameter=command>\n", "ls", "\n\n", "-l\n</parameter>",
                       "\n</function>\n", "</tool_call>"]) == [N, K, O, O, O, T, T]
    # a value with no newline padding, an empty value, an empty piece, and text that only looks like a tag
    assert S.classify(["<tool_call>", "<function=E>", "<parameter=new_string>", "x", "</parameter>",
                       "<parameter=old_string>", "</parameter>", "", "</function>", "</tool_call>"]) == \
        [T, N, K, E, T, K, T, T, T, T]
    assert S.classify(["a", " <", "b", ">", " </", "parameter", ">", ""]) == [P] * 8
    assert S.classify([]) == []
    assert set(S.CLASSES) == {T, N, K, E, O, P, TH}


def test_runs_and_table():
    assert S.output_runs([0, 1, 2, 2, 1, 2, 1, 2, 2]) == [(2, 4), (5, 6), (7, 9)]
    cls = np.array([T, T, E, P])
    tok = {"kl": np.array([0.0, 0.2, 0.6, 0.2]), "nll": np.array([1.0, 1.0, 3.0, 1.0]),
           "nll_ref": np.array([1.0, 0.5, 1.0, 1.0]),
           "changed": np.array([False, True, True, False]), "margin": np.array([5.0, 0.5, 0.1, 2.0]),
           "gold_is_top1_ref": np.array([True, True, True, False]),
           "gold_is_top1": np.array([True, False, False, False])}
    t = S.table(tok, cls)
    assert list(t) == ["all", T, E, P]  # the classes present, in CLASSES order after the total
    assert t[T]["n"] == 2 and abs(t[T]["kl_mean"] - 0.1) < 1e-12 and abs(t[T]["kl_share"] - 0.2) < 1e-12
    assert t[T]["top1_agreement"] == 0.5 and t[T]["ref_margin_lt_1"] == 0.5
    assert abs(t[T]["delta_nll_mean"] - 0.25) < 1e-12
    assert t[T]["gold_is_top1_ref"] == 1.0 and t[T]["gold_is_top1"] == 0.5
    assert t[E]["n"] == 1 and abs(t[E]["kl_share"] - 0.6) < 1e-12 and t[E]["delta_nll_mean"] == 2.0
    assert t["all"]["n"] == 4 and abs(t["all"]["kl_share"] - 1.0) < 1e-12
    assert abs(t["all"]["kl_p99"] - np.percentile(tok["kl"], 99)) < 1e-12
