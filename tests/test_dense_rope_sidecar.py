"""N1: the dense engine beyond its stored RoPE table (Qwen3-0.6B: 4,096 rows) with a tools/rope_extend.py sidecar
(CARTHAGE_ROPE_TABLE), as the 7B's X5 L4. Refused without it, with a sidecar whose first rows differ from the model's,
one shorter than max_len, a truncated one and a missing file. With it, positions below 4,096 are unchanged (prefill
logits and greedy tokens bit-identical at max_len 4,096 without the sidecar and 8,192 with it) and generation runs past
4,096. GPU: run under tools/measuring_lock.py run --."""
import os
import re
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime import native_dense  # noqa: E402

CBIN = os.path.join(ROOT, "models/cbin/qwen3-0.6b-gptq-had.cbin")
TOK = os.path.join(ROOT, "models/hf/Qwen3-0.6B")


@pytest.fixture(scope="module")
def ids():
    from runtime.native_tokenizer import NativeTokenizer
    with open(os.path.join(ROOT, "data/wikitext2-test.raw")) as f:
        return NativeTokenizer(TOK).encode(f.read()[:200000], add_special_tokens=False)


@pytest.fixture(scope="module")
def rope(tmp_path_factory):
    for p in (CBIN, native_dense.LIB):
        assert os.path.exists(p), f"missing {p}"  # fail, not skip (ROADMAP V7)
    d = tmp_path_factory.mktemp("rope")
    for rows in (6144, 8192):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools/rope_extend.py"), CBIN, str(rows),
                            str(d / f"r{rows}.bin")], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
    return d


def engine(max_len, table=None, cbin=CBIN):
    os.environ.pop("CARTHAGE_ROPE_TABLE", None)
    if table is not None:
        os.environ["CARTHAGE_ROPE_TABLE"] = str(table)
    try:
        return native_dense.NativeDense(str(cbin), max_len=max_len)
    finally:
        os.environ.pop("CARTHAGE_ROPE_TABLE", None)


def alone(d):
    """The model in a directory of its own: no sidecar next to it (the shipped directory holds one, N5 G400)."""
    d.mkdir(exist_ok=True)
    link = d / os.path.basename(CBIN)
    if not link.exists():
        link.symlink_to(CBIN)
    return link


def test_refusals(rope, tmp_path):
    with pytest.raises(RuntimeError, match="exceeds the stored RoPE table"):
        engine(8192, cbin=alone(tmp_path / "alone"))
    with pytest.raises(RuntimeError, match="cannot open"):
        engine(8192, tmp_path / "missing.bin")
    with pytest.raises(RuntimeError, match="not an extension"):
        engine(8192, rope / "r6144.bin")  # fewer rows than max_len
    bad = tmp_path / "bad.bin"
    shutil.copy(rope / "r8192.bin", bad)
    with open(bad, "r+b") as f:  # flip one bit of a stored sin row (header 32 bytes, then 8,192 cos rows)
        f.seek(32 + 8192 * 128 * 2 + 100 * 128 * 2 + 7)
        b = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([b[0] ^ 1]))
    with pytest.raises(RuntimeError, match="differ from the model's table"):
        engine(8192, bad)
    cut = tmp_path / "cut.bin"
    cut.write_bytes((rope / "r8192.bin").read_bytes()[:-2])
    with pytest.raises(RuntimeError, match="truncated"):
        engine(8192, cut)


def test_below_the_stored_rows_unchanged_and_generation_beyond(rope, ids):
    prompts = [ids[:300], ids[:4096 - 9]]
    a = engine(4096)
    try:
        ref = [a.debug_generate(p, 8)[1:] for p in prompts]
    finally:
        a.close()
    b = engine(8192, rope / "r8192.bin")
    try:
        for p, r in zip(prompts, ref, strict=True):
            assert b.debug_generate(p, 8)[1:] == r  # tokens and every logit byte
        _, toks, _ = b.debug_generate(ids[:8192 - 9], 8)  # positions 8,183 .. 8,191
        assert len(toks) == 8
    finally:
        b.close()


def test_a_list_of_sidecars_takes_the_one_that_extends_this_model(rope, ids):
    # N5 B4: a target and its draft model share CARTHAGE_ROPE_TABLE; each engine takes the file that extends its own
    # table. Qwen2.5-1.5B's sidecar (head_dim 128, 8,192 stored rows) does not extend this model's 4,096-row table.
    other = os.path.join(ROOT, "models/cbin/qwen2.5-1.5b-m0.rope32768.bin")
    assert os.path.exists(other), f"missing {other}"
    with pytest.raises(RuntimeError, match="not an extension"):
        engine(8192, other)
    with pytest.raises(RuntimeError, match="no file of the list extends"):
        engine(8192, f"{other}:{rope / 'r6144.bin'}")
    single = engine(8192, rope / "r8192.bin")
    try:
        ref = single.debug_generate(ids[:5000], 4)[1:]
    finally:
        single.close()
    listed = engine(8192, f"{other}:{rope / 'r8192.bin'}")
    try:
        assert listed.debug_generate(ids[:5000], 4)[1:] == ref  # tokens and every logit byte
    finally:
        listed.close()


def test_the_sidecar_next_to_the_model_is_found(rope, ids, tmp_path):
    """N5 G400: without the variable, MODEL.rope*.bin next to the cbin is tried through the same checks."""
    named = engine(8192, rope / "r8192.bin")
    try:
        ref = named.debug_generate(ids[:5000], 4)[1:]
    finally:
        named.close()
    cbin = alone(tmp_path / "m")
    stem = cbin.name[:-len(".cbin")]
    shutil.copy(rope / "r6144.bin", tmp_path / "m" / f"{stem}.rope6144.bin")  # too short: skipped, today's refusal
    shutil.copy(rope / "r8192.bin", tmp_path / "m" / "other.rope8192.bin")  # another model's name: not a candidate
    with pytest.raises(RuntimeError, match="exceeds the stored RoPE table"):
        engine(8192, cbin=cbin)
    shutil.copy(rope / "r8192.bin", tmp_path / "m" / f"{stem}.rope8192.bin")
    found = engine(8192, cbin=cbin)
    try:
        assert found.debug_generate(ids[:5000], 4)[1:] == ref  # tokens and every logit byte
    finally:
        found.close()
    os.rename(tmp_path / "m" / f"{stem}.rope8192.bin", tmp_path / "m" / f"{stem}.rope.bin")  # the bare name counts
    engine(8192, cbin=cbin).close()
    with pytest.raises(RuntimeError, match="cannot open"):  # a named file is the only one tried
        engine(8192, tmp_path / "missing.bin", cbin=cbin)


def test_a_window_whose_kv_cannot_fit_is_refused_with_the_longest(monkeypatch):
    """N5 G400: fp16 K and V of 40,960 positions are 4.4 GiB on this model; the refusal names what fits, not CUDA's error."""
    sidecar = os.path.join(ROOT, "models/cbin/qwen3-0.6b-gptq-had.rope40960.bin")
    assert os.path.exists(sidecar), f"missing {sidecar}"
    monkeypatch.setenv("CARTHAGE_KV8V", "0")
    try:
        e = engine(40960, sidecar)
    except RuntimeError as x:
        m = re.search(r"max_len 40960: the KV cache needs \d+ MiB and \d+ MiB of device memory are free; at most (\d+) "
                      r"positions fit", str(x))
        assert m, str(x)
        assert 1024 <= int(m.group(1)) < 40960
    else:
        e.close()
        pytest.skip("this device holds the fp16 KV of 40,960 positions")
