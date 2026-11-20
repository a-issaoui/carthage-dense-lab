"""N5 G532's breaker read-out (research/n5/results/n35/breaker/tools/analyse.py): the per-task attribution of repeats
from the client-side transcript. CPU only."""
import importlib.util
import json

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("breaker_analyse", ROOT / "research/n5/results/n35/breaker/tools/analyse.py")
assert SPEC and SPEC.loader
analyse = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analyse)


def _record(task: str, *texts: str) -> dict:
    """One request of `task` whose answer is one text block per text."""
    frames: list = []
    for text in texts:
        frames += [[0.0, "content_block_start", {"content_block": {"type": "text", "text": ""}}],
                   [0.1, "content_block_delta", {"delta": {"type": "text_delta", "text": text}}],
                   [0.2, "content_block_stop", {}]]
    return {"task": task, "request": {"messages": [{"role": "user", "content": "go"}]}, "status": 200, "frames": frames}


def test_a_repeat_is_counted_within_one_task_never_across_two(tmp_path):
    """Codex round 4 (#4): task B's first answer equal to task A's last one is no repeat (B has no answer before it in
    its own conversation); the same answer twice in B is one."""
    raw = tmp_path / "raw_turns.jsonl"
    rows = [_record("a", "one"), _record("a", "Done."), _record("b", "Done."), _record("b", "Done."),
            _record("a", "Done.")]  # an interleaved request of a: its own previous answer was 'Done.'
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = analyse.events(raw)
    assert {k: (v["requests"], v["repeats"]) for k, v in got.items()} == {"a": (3, 1), "b": (2, 1)}, got


def test_an_ended_repeat_that_keeps_its_prose_is_an_end_by_its_last_block():
    """Codex round 6 (#2): the server keeps the text an ended answer had before its calls and appends the notice as the
    last text block, so an end is the answer whose last block is the notice, in the wording the measured rows were
    served (kept: the committed transcripts hold it) or the server's current one. A notice quoted inside a longer
    block, or followed by another block, is not one."""
    server = (ROOT / "native/server_main.cpp").read_text()
    assert [t for t in analyse.END_TEXTS if f'REPEAT_END_TEXT = "{t}";' in server] == [analyse.END_TEXTS[-1]]
    assert len(analyse.END_TEXTS) == 2 and "token for token" in analyse.END_TEXTS[0]


def test_an_ended_repeat_with_leading_prose_is_counted(tmp_path):
    raw = tmp_path / "raw_turns.jsonl"
    old, new = analyse.END_TEXTS
    rows = [_record("a", "I will run it."), _record("a", "I will run it.", new), _record("a", old),
            _record("b", "The log says: " + new), _record("b", new, "And more.")]
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = analyse.events(raw)
    assert {k: (v["requests"], v["repeats"], v["ended"]) for k, v in got.items()} == {"a": (3, 2, 2), "b": (2, 0, 0)}, got


def _looping(task: str) -> dict:
    """A request whose last two assistant tool turns are the same call with the same result."""
    ms: list = [{"role": "user", "content": "go"}]
    for i in range(2):
        ms.append({"role": "assistant", "content": [{"type": "tool_use", "id": f"t{i}", "name": "Bash", "input": {"command": "ls"}}]})
        ms.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": "a.txt"}]})
    return dict(_record(task, "Done."), request={"messages": ms})


@pytest.mark.parametrize("mode, nudged", [("count", 0), ("end", 0), ("off", 0), (None, 0), ("nudge", 1), ("nudge:2", 1)])
def test_a_nudge_is_counted_only_in_the_arm_that_nudges(tmp_path, mode, nudged):
    """Codex round 7: the same transcript (two identical tool turns) is a nudge only where the server appends the
    reminder (--repeat-turn nudge; the startup line's 'nudge:N'); under count the report showed nudges while
    carthage_repeat_nudge_total was 0."""
    raw = tmp_path / "raw_turns.jsonl"
    raw.write_text(json.dumps(_looping("a")) + "\n")
    assert analyse.events(raw, mode)["a"]["nudged"] == nudged
