"""X5 GER: PCIe-streamed layers computed with the CPU residual's exact arithmetic on the GPU (native/bpts.cu
launch_ger; build/test_ger_ref checks the kernel against the CPU residual byte for byte). End to end on the 7B at the
default LO 240: with 6 or 14 streamed layers the tokens AND the fold of every prefill / verification logits row
(CARTHAGE_GATE_DIGEST) equal the default path's (no streaming) - placement no longer changes the numerics; with GER off
(the full W4 GEMV, CARTHAGE_GER=0) the digest differs (the check sees the old path's different rounding). GPU: run
under tools/measuring_lock.py run --."""
import json
import os
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build/carthage-bpts")
CBIN = os.path.join(ROOT, "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin")
PROMPTS = os.path.join(ROOT, "research/x5/results/l1_specplain_prompts.json")


def session(stream, ger=True):
    with open(PROMPTS) as f:
        cases = [c["prompt"][:900] for c in json.load(f)["cases"]]
    env = dict(os.environ, CARTHAGE_LO_CACHE_MB="240", CARTHAGE_GATE_DIGEST="1", CARTHAGE_STREAM_LAYERS=str(stream),
               CARTHAGE_GER="1" if ger else "0", CARTHAGE_DRAFT_TAU="0.4")
    stdin = "".join(f"G 64 {' '.join(map(str, ids))}\n" for ids in cases)
    p = subprocess.run([BIN, "session", CBIN, "3", "1024"], input=stdin, capture_output=True, text=True, env=env,
                       timeout=1800)
    assert p.returncode == 0, p.stderr[-2000:]
    rows = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]
    assert len(rows) == len(cases)
    return [r["tok"] for r in rows], rows[-1]["logits_fnv64"]


@pytest.fixture(scope="module")
def default():
    for p in (BIN, CBIN, PROMPTS):
        assert os.path.exists(p), f"missing {p}"  # fail, not skip (ROADMAP V7)
    return session(0)


@pytest.mark.parametrize("stream", [6, 14])
def test_streamed_layers_equal_the_default_path(default, stream):
    toks, dig = session(stream)
    assert toks == default[0], f"{stream} streamed layers: tokens differ from the default path"
    assert dig == default[1], f"{stream} streamed layers: logits digest {dig} != default {default[1]}"


def test_the_old_streamed_path_differs(default):
    _, dig = session(14, ger=False)
    assert dig != default[1], "the full-W4 streamed path should round differently (the check must see it)"
