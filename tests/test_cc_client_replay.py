"""The installed Claude Code against tools/cc_trace.py's scripted fake (N5 G407, G408): the client compacts before the
window with the harness's environment, and recovers from the server's refusal. CPU only, about two minutes; skipped
only when claude, bwrap or strace is missing. The rules are the traced client's (e2e1.TRACED_CLIENT): another installed
version fails here, so a client update is re-traced before the launcher is trusted with it."""
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools/cc_trace.py"
SPEC = importlib.util.spec_from_file_location("cc_trace", TOOL)
assert SPEC and SPEC.loader
ct = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ct)
e2e1 = ct.harness()

pytestmark = pytest.mark.skipif(not all(shutil.which(x) for x in ("claude", "bwrap", "strace")),
                                reason="needs claude, bwrap and strace")


def trace(work: Path, *options: str) -> tuple[dict, list[dict]]:
    subprocess.run([sys.executable, str(TOOL), "replay", "--work", str(work), "--file-kb", "1", "--timeout", "240",
                    *options], check=True, timeout=300, capture_output=True)
    d = json.loads((work / "trace.json").read_text())
    main = [(r, json.loads((work / f"body_{r['seq']:03d}.json").read_text())) for r in d["requests"]
            if r["path"].startswith("/v1/messages?") and r.get("answer") != "count"]
    return d, [dict(r, body=b) for r, b in main]


def test_the_installed_client_is_the_traced_one():
    claude = shutil.which("claude")
    assert claude and ct.client_version(claude, {"PATH": "/usr/local/bin:/usr/bin:/bin"}) == e2e1.TRACED_CLIENT


def is_summary(r: dict) -> bool:
    return "Respond with TEXT ONLY" in json.dumps(r["body"]["messages"][-1])


def test_proactive_compaction_fires_before_the_window(tmp_path):
    """The harness's own CLAUDE_CODE_MAX_CONTEXT_TOKENS at 24,576 against a fake that refuses as G407's server does
    (at N >= W, stating M = W - max_out): the client asks for a summary once the reported usage reaches
    T = D - max_out - 13,000, nothing is refused, and the summary request fits M with the instruction counted by the
    30B's tokenizer (the fake counts characters / 3.5); a second compaction follows the first (no thrash)."""
    window = 24576
    m = window - e2e1.MAX_TOKENS_CAP
    d, rs = trace(tmp_path / "w", "--turns", "110", "--window", str(window), "--limit", str(window - 1),
                  "--overflow-msg", f"prompt is too long: {{n}} tokens > {m} maximum")
    first = next(i for i, r in enumerate(rs) if is_summary(r))
    t = e2e1.declared_window(window) - e2e1.MAX_TOKENS_CAP - e2e1.CLIENT_COMPACT_MARGIN
    assert rs[first - 1]["usage_in"] <= t < rs[first - 1]["usage_in"] + e2e1.CLIENT_LATE_TOKENS
    assert not [r for r in rs if r["answer"].startswith("400")]
    instruction = (ROOT / "research/n5/results/claude_backend/cc_trace/summary_instruction.txt").read_text()
    assert rs[first]["est_tokens"] - ct.est_tokens({"messages": instruction}) + e2e1.SUMMARY_INSTRUCTION_TOKENS <= m
    summaries = [r for r in rs if is_summary(r)]
    assert len(summaries) >= 2 and all(r["answer"] == "SUMMARY" for r in summaries)  # two compactions in a row
    assert d["rc"] == 0 and rs[-1]["answer"] == "text"
    assert not d["outside_connects"]


def test_reactive_compaction_keeps_the_newest_turns(tmp_path):
    """No proactive compaction (the variable unset): the server's 'prompt is too long: N tokens > M maximum' makes the
    client summarise a prefix and send the newest tool result again after the summary; the task finishes."""
    d, rs = trace(tmp_path / "w", "--turns", "30", "--limit", "8000", "--unset", "CLAUDE_CODE_MAX_CONTEXT_TOKENS")
    answers = [r["answer"] for r in rs]
    refused = next(i for i, a in enumerate(answers) if a.startswith("400"))
    assert answers[refused + 1] == "SUMMARY", answers[refused:refused + 3]
    newest = [b for m in rs[refused]["body"]["messages"] if isinstance(m["content"], list)
              for b in m["content"] if b.get("type") == "tool_result"][-1]
    text = json.dumps(newest["content"])[1:-1]  # the file's whole text: each data file is distinct
    after = json.dumps(rs[refused + 2]["body"]["messages"])
    assert len(text) > 500 and newest["tool_use_id"] in after and text in after
    assert "continued from a previous conversation" in after
    assert d["rc"] == 0 and answers[-1] == "text"


def test_tool_results_are_capped(tmp_path):
    """N5 G413: the harness's caps reach the client: a 40 kB file through cat (saved to a file, a preview sent) and a 12 kB one (whole) and a 60 kB Read come back within
    tool_result_cap (Bash in characters, Read refused above the cap in tokens: an error result, not the file)."""
    cap = e2e1.tool_result_cap(24576)
    _, rs = trace(tmp_path / "b", "--turns", "1", "--file-kb", "40", "--bash", "cat data00.txt")
    out = [b for m in rs[-1]["body"]["messages"] if isinstance(m["content"], list) for b in m["content"]
           if b.get("type") == "tool_result"][-1]
    text = out["content"] if isinstance(out["content"], str) else "".join(x.get("text", "") for x in out["content"])
    # above the cap the client saves the output to a file and sends a preview of about 2.4 kB (cc_trace b_* runs)
    assert "quick brown fox" in text and "<persisted-output>" in text and len(text) < 4000, (len(text), text[-200:])
    _, rs = trace(tmp_path / "s", "--turns", "1", "--file-kb", "12", "--bash", "cat data00.txt")
    out = [b for m in rs[-1]["body"]["messages"] if isinstance(m["content"], list) for b in m["content"]
           if b.get("type") == "tool_result"][-1]
    text = out["content"] if isinstance(out["content"], str) else "".join(x.get("text", "") for x in out["content"])
    assert "<persisted-output>" not in text and 12000 < len(text) <= cap  # under the cap: the whole output
    _, rs = trace(tmp_path / "r", "--turns", "1", "--file-kb", "60")
    out = [b for m in rs[-1]["body"]["messages"] if isinstance(m["content"], list) for b in m["content"]
           if b.get("type") == "tool_result"][-1]
    assert len(json.dumps(out["content"])) < 4 * cap
