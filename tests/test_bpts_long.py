"""X5 L4: the 7B engine beyond its stored 4,096-position RoPE table (tools/rope_extend.py sidecar, CARTHAGE_ROPE_TABLE).
Refused without the table or with one whose first rows differ from the model's; with it, positions below 4,096 are
unchanged (prefill logits and tokens identical at max_len 4,096 and 6,144, the same LO cache), speculation stays
exact beyond 4,096 (K3 tokens == the verification model's own K0 tokens on a 5,000-token prompt) and the 6,144-position
engine fits the 3,400 MiB cap at LO 0. GPU: run under tools/measuring_lock.py run --."""
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime import native_bpts  # noqa: E402

CBIN = os.path.join(ROOT, "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin")
ROPE = os.path.join(ROOT, "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.rope8192.bin")
VOCAB = 152064


@pytest.fixture(scope="module")
def text():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "models/hf/Qwen2.5-1.5B-Instruct"))
    # a pinned snapshot (N5 G37): docs/ROADMAP.md as of a3fc500, so editing the roadmap never changes this test's input
    with open(os.path.join(ROOT, "tests/data/prompt_text_a.md")) as f:
        return tok(f.read(), add_special_tokens=False)["input_ids"]


def engine(max_len, rope=None):
    for p in (CBIN, ROPE, native_bpts.LIB):
        assert os.path.exists(p), f"missing {p}"  # fail, not skip (ROADMAP V7)
    os.environ.setdefault("CARTHAGE_DRAFT_TAU", "0.4")
    if rope is None:
        os.environ.pop("CARTHAGE_ROPE_TABLE", None)
    else:
        os.environ["CARTHAGE_ROPE_TABLE"] = rope
    try:
        return native_bpts.NativeBpts(CBIN, max_len=max_len, lo_cache_mb=0)
    finally:
        os.environ.pop("CARTHAGE_ROPE_TABLE", None)


def gen(e, ids, n, K=3):
    out = []
    e.stream(ids, n, K=K, on_token=lambda t: out.append(t) or True)
    return out, e.last_prefill_logits(VOCAB)


def test_refused_without_or_with_a_wrong_table(tmp_path):
    with pytest.raises(RuntimeError, match="RoPE table"):
        engine(6144)
    bad = tmp_path / "rope.bin"
    shutil.copy(ROPE, bad)
    with open(bad, "r+b") as f:  # flip one bit of the first stored cos row (after the 32-byte header)
        f.seek(32 + 2 * 128 + 1)
        b = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([b[0] ^ 1]))
    with pytest.raises(RuntimeError, match="differ"):
        engine(6144, str(bad))


def test_short_prompts_unchanged_and_long_prompts_exact(text):
    ids = text[1000:1600]
    e = engine(4096)
    try:
        ref = gen(e, ids, 48)
    finally:
        e.close()
    e = engine(6144, ROPE)
    try:
        used = float(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True).stdout.split()[0])
        assert used <= 3400, f"{used} MiB at max_len 6144, LO 0"
        got = gen(e, ids, 48)
        assert got[0] == ref[0] and got[1] == ref[1], "positions below 4,096 changed"
        long_ids = text[3000:8000]
        spec, _ = gen(e, long_ids, 64, K=3)
        plain, _ = gen(e, long_ids, 64, K=0)
        assert spec == plain and len(spec) > 0, "speculation beyond 4,096 positions differs from the verification model"
    finally:
        e.close()


def test_generation_to_the_last_position_is_exact(text):
    """X5 cap policy: the engine uploads only max_len rows of the sidecar (here 4,608 of the 8,192-row file): a
    generation that crosses the stored table's end (4,096) and runs until the context is full reads only rows below
    max_len - K3 (prefill, verification, draft chains) equals the verification model alone (K0), and stops at the end."""
    e = engine(4608, ROPE)
    try:
        ids = text[2000:2000 + 4560]
        spec, _ = gen(e, ids, 200, K=3)
        plain, _ = gen(e, ids, 200, K=0)
        assert spec == plain, "speculation at the end of a sidecar context differs from the verification model"
        assert len(ids) + len(spec) >= 4608 - 2, (len(ids), len(spec))  # it ran into the end of the context
    finally:
        e.close()
