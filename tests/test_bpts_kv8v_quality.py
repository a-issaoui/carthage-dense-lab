"""N5 G208 stage 1, tests first: FIXES G236 / design I.6 "NaN / saturation": a non-finite logit at any scored or
generated position fails the 7B's quality modes (ppl, ppllong, specplain), in both cache formats. The NaN is injected
by a test-only knob the design does not name (tests_first.md): CARTHAGE_TEST_NAN_LOGITS=r:i puts a NaN at vocabulary
index i (default 0) of the r-th logits row the engine produces (prefill and verify rows counted from 0, on the device,
so the device-argmax path of specplain sees it too). i runs over 0, V / 2 and V - 1, so a finite check that reads only
logits[0] (or any one index) fails. Without the knob each mode passes (the controls run today).
GPU: run under tools/measuring_lock.py run --."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from g208_pending import BIN, CBIN, ROOT, require_feature, require_kv_knob

sys.path.insert(0, str(ROOT / "tools"))
import vram_model_bpts as vm  # noqa: E402  (the .cbin header reader)

TOKENS = ROOT / "models/wikitext2-test.qwen25.i32"


def run(args, env_extra, timeout=1200):
    assert BIN.exists() and CBIN.exists(), "missing build/carthage-bpts or the 7B"  # fail, not skip
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    env.update({"CARTHAGE_LO_CACHE_MB": "0", "CARTHAGE_DRAFT_TAU": "0.4", **env_extra})
    return subprocess.run([str(BIN), *args], capture_output=True, text=True, timeout=timeout, env=env, cwd=ROOT)


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    d = tmp_path_factory.mktemp("g236")
    t = np.fromfile(TOKENS, dtype=np.int32)
    win = d / "win.txt"
    win.write_text(" ".join(map(str, t[:1024].tolist())) + "\n")
    prompts = d / "prompts.json"
    prompts.write_text(json.dumps({"cases": [{"name": "wt2", "prompt": t[:300].tolist()}]}))
    return {"ppl": ["ppl", str(CBIN), str(TOKENS), "1"], "ppllong": ["ppllong", str(CBIN), str(win), "1024", "512"],
            "specplain": ["specplain", str(CBIN), str(prompts), "16", "3"]}


MODES = ["ppl", "ppllong", "specplain"]
# a row the mode scores or generates from: ppl's chunk rows 256..510 are scored; ppllong's prefill row is the first
# scored one (row 0) and its verify rows follow; specplain's plain decode (generate_plain) starts at row 0 (prefill)
ROW = {"ppl": 300, "ppllong": 3, "specplain": 2}
WHERE = ["first", "middle", "last"]  # the vocabulary index of the NaN: 0, V / 2, V - 1


def nan_index(where):
    assert CBIN.exists(), f"missing {CBIN}"  # fail, not skip
    v = vm.header(str(CBIN))["config"]["vocab"]
    return {"first": 0, "middle": v // 2, "last": v - 1}[where]


def g236():
    """The feature as a whole: the shared scorer, its use by the modes and the device injection hook, part of stage 1
    (round 5 #2: the stage marker CARTHAGE_BPTS_KV is in the gate). Pending only while none of them exists; a partial
    implementation, or the stage landing without G236, is a failure."""
    require_feature(("native/engine_bpts.cu", "CARTHAGE_BPTS_KV"), ("native/bpts_score.h", ""),
                    ("native/bpts_main.cpp", "bpts_score.h"), ("native/engine_bpts.cu", "CARTHAGE_TEST_NAN_LOGITS"))


@pytest.mark.parametrize("mode", MODES)
def test_quality_mode_passes_without_the_injection(inputs, mode):
    r = run(inputs[mode], {})
    assert r.returncode == 0, r.stderr[-2000:]


@pytest.mark.parametrize("where", WHERE)
@pytest.mark.parametrize("kv", ["fp16", "kv8v"])
@pytest.mark.parametrize("mode", MODES)
def test_a_nan_logit_fails_the_quality_mode(inputs, mode, kv, where):
    g236()
    if kv == "kv8v":
        require_kv_knob()
    r = run(inputs[mode], {"CARTHAGE_TEST_NAN_LOGITS": f"{ROW[mode]}:{nan_index(where)}", "CARTHAGE_BPTS_KV": kv})
    assert r.returncode > 0, f"{mode} exited {r.returncode} with a NaN logit (0 = passed, < 0 = a signal): {r.stdout[-1000:]}"
    assert "non-finite logit" in r.stderr, r.stderr[-1500:]


def test_the_injection_knob_is_a_test_class_knob():
    g236()
    knobs = json.loads((ROOT / "tools/knob_registry.json").read_text())["knobs"]
    assert knobs["CARTHAGE_TEST_NAN_LOGITS"]["class"] == "test"


@pytest.mark.parametrize("kv", ["fp16", "kv8v"])
def test_a_nan_in_a_k3_verify_row_fails_specplain(inputs, kv):
    """Engine review round 2 (C2): specplain's plain run (16 tokens) produces at most 17 logits rows, so row 30 is a
    row of the K3 run that follows; the run fails there too, not only in the plain decode. A pass here would mean row 30
    does not exist or is not checked."""
    g236()
    if kv == "kv8v":
        require_kv_knob()
    r = run(inputs["specplain"], {"CARTHAGE_TEST_NAN_LOGITS": f"30:{nan_index('middle')}", "CARTHAGE_BPTS_KV": kv})
    assert r.returncode > 0, f"specplain exited {r.returncode} with a NaN in a K3 row: {r.stdout[-1000:]}"
    assert "non-finite logit" in r.stderr and "case 0" not in r.stdout, (r.stdout[-500:], r.stderr[-1500:])
