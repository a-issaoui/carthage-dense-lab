"""U06 (Codex U06d #2): the opt-in 0.6B levers through the REAL engine path - Engine::forward, CUDA graph capture and
replay, the linear_q routing - not only the raw launchers: a carthage-native session on the served 0.6B (O14 recipe)
must generate exactly the default tokens with each flag on (and the unset default is the reference)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
EXE = ROOT / "build/carthage-native"
CBIN = ROOT / "models/cbin/qwen3-0.6b-gptq-had-v8-head4.cbin"
pytestmark = pytest.mark.skipif(not (EXE.exists() and CBIN.exists()), reason="engine / 0.6B cbin not built here")
FLAGS = [  # ATT_QFUSE / NQ_ILV are default ON since 2026-10-18 (PREREG_U06D): the reference is the default, each is
         # switched OFF here; PAIR_SILUFUSE (opt-in, the 0.6B serving config, PREREG_U06E) switched ON. GS1, ROPE_EARLY
         # and ROPEFUSE were removed (no gain / slower)
         ("CARTHAGE_ATT_QFUSE", "0"), ("CARTHAGE_NQ_ILV", "0"), ("CARTHAGE_PAIR_SILUFUSE", "1")]
COMBOS = [{"CARTHAGE_PAIR_SILUFUSE": "1", "CARTHAGE_ATT_QFUSE": "0", "CARTHAGE_NQ_ILV": "0"}]


def session(extra):
    import serving_env as SE
    manifest = ROOT / "results/phase3/reference/qwen3-0.6b/manifest.json"
    if manifest.is_file():
        prompts_raw = json.loads(manifest.read_text())["w1"][:2]
    else:
        # Standalone source archives deliberately exclude historical result data.  The flag test needs stable valid
        # tokens, not a particular corpus, so generate two distinct prompts with a fixed LCG instead of silently
        # skipping the real graph-replay test.
        prompts_raw = []
        state = 20261020
        for _ in range(2):
            prompt = []
            for _ in range(256):
                state = (state * 1103515245 + 12345) & 0xFFFFFFFF
                prompt.append(1000 + ((state >> 8) % 20000))
            prompts_raw.append(prompt)
    # two prompts in one process: the second replays the captured decode graphs
    prompts = "".join("G 64 " + " ".join(map(str, p[:256])) + "\n" for p in prompts_raw)
    # CARTHAGE_DT1F=0: since G196 the default fp16 decode takes the tiled DT1F kernel (reassociation tier), which
    # ATT_QFUSE=0 also deselects (engine_forward.cu); U06d's byte-identity claim is about the fused kv1 path (q68b)
    env = dict(SE.without_omp(dict(os.environ)), **SE.omp(CBIN), CARTHAGE_DT1F="0", **extra)
    r = subprocess.run([str(EXE), "session", str(CBIN), "1", "1024"], input=prompts, capture_output=True, text=True,
                       env=env, timeout=600)
    assert r.returncode == 0, r.stderr[-800:]
    return [json.loads(l)["tok"] for l in r.stdout.splitlines() if l.startswith("{")], r.stderr


@pytest.fixture(scope="module")
def reference():
    toks, _ = session({})
    assert len(toks) == 2 and all(len(t) == 64 for t in toks)
    return toks


@pytest.mark.parametrize("flag,value", FLAGS)
def test_flag_tokens_identical(reference, flag, value):
    toks, err = session({flag: value})
    assert toks == reference, f"{flag}={value} changed the generated tokens"
    assert "refused" not in err, err[-400:]  # the flag must be accepted, not silently off


@pytest.mark.parametrize("extra", COMBOS, ids=lambda d: "+".join(f"{k[9:]}={v}" for k, v in d.items()))
def test_flag_combo_tokens_identical(reference, extra):
    toks, err = session(extra)
    assert toks == reference, f"{extra} changed the generated tokens"
    assert "refused" not in err, err[-400:]
