"""X5 L1: the ported 7B GPU + CPU engine (build/libcarthage_bpts.so, Qwen2.5-7B BPTS) through its Python binding: exact
self-speculation (K3, the served draft threshold) emits the plain verify model's tokens (K0) on a W1 passage and a short
chat prompt, and its passes really drafted. Needs the GPU, the library and the 7B artifact; run under
tools/measuring_lock.py run --."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime import native_bpts  # noqa: E402

CBIN = os.path.join(ROOT, "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin")
MANIFEST = os.path.join(ROOT, "reports/baselines/reference/qwen2.5-7b/manifest.json")


@pytest.fixture(scope="module")
def eng():
    for p in (CBIN, MANIFEST, native_bpts.LIB):
        assert os.path.exists(p), f"missing {p}"  # fail, not skip (ROADMAP V7)
    os.environ.setdefault("CARTHAGE_DRAFT_TAU", "0.4")  # the served config (read when the engine is created)
    e = native_bpts.NativeBpts(CBIN, max_len=1024, lo_cache_mb=240)
    yield e
    e.close()


def gen(eng, ids, n, K):
    out = []
    _, st = eng.stream(ids, n, K=K, on_token=lambda t: out.append(t) or True)
    return out, st


def test_speculative_equals_plain(eng):
    with open(MANIFEST) as f:
        w1 = json.load(f)["w1"][0]
    chat = [151644, 872, 198, 3838, 374, 264, 5175, 1965, 30, 151645, 198, 151644, 77091, 198]  # "What is a hash table?"
    for ids in (w1, chat):
        plain, _ = gen(eng, ids, 64, 0)
        spec, st = gen(eng, ids, 64, 3)
        assert spec == plain
        assert st["drafted"] > 0 and st["accepted"] > 0 and st["passes"] < len(spec)
