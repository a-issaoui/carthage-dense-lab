"""The native engine rejects corrupt files and out-of-range inputs with an error instead of crashing or reading
out of bounds (audit 2026-10-02, results/codex_audit 01#1, #2, #4)."""
import os
import json
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "build", "carthage-native")
MODEL = os.path.join(ROOT, "models", "cbin", "qwen3-0.6b-gptq-had-v8.cbin")
pytestmark = pytest.mark.skipif(not (os.path.exists(EXE) and os.path.exists(MODEL)), reason="needs build + model")


def run(*args, timeout=300):
    return subprocess.run([EXE, *args], capture_output=True, text=True, timeout=timeout,
                          env=dict(os.environ, CARTHAGE_MAX_LEN="512"))


def truncated(tmp_path, nbytes):
    p = tmp_path / f"cut{nbytes}.cbin"
    with open(MODEL, "rb") as f:
        p.write_bytes(f.read(nbytes))
    return str(p)


def header_len():
    with open(MODEL, "rb") as f:
        f.seek(8)
        return int.from_bytes(f.read(8), "little")


def test_truncated_header_rejected(tmp_path):
    r = run("bench", truncated(tmp_path, 16 + header_len() // 2), "16", "4")
    assert r.returncode != 0 and r.returncode > 0, r.returncode  # an error exit, not a signal (SIGBUS / SIGSEGV)
    assert "truncated" in r.stderr


def test_truncated_blob_rejected(tmp_path):
    r = run("bench", truncated(tmp_path, 16 + header_len() + 4096), "16", "4")
    assert r.returncode > 0, r.returncode
    assert "outside the file" in r.stderr


def test_out_of_range_token_rejected(tmp_path):
    items = tmp_path / "items.txt"
    items.write_text("1 2 3 | 4\n1 2 999999999 | 5\n")
    r = run("llscore", MODEL, str(items), str(tmp_path / "out.txt"))
    assert r.returncode > 0, r.returncode
    assert "token id out of range" in r.stderr


def test_semantic_linear_shape_rejected(tmp_path):
    """A tensor can be byte-safe yet overflow a statically sized activation if its declared N is corrupt."""
    bad = tmp_path / "bad-shape.cbin"
    data = bytearray(open(MODEL, "rb").read())
    hlen = int.from_bytes(data[8:16], "little")
    header = json.loads(data[16:16 + hlen])
    name = "layers.0.q"
    linear = header["linears"][name]
    original = linear["n"]
    assert original >= 1000
    # Keep the packed tensors internally consistent so the file passes lin()'s byte-level checks and reaches the
    # independent semantic-buffer check.  Reducing N by four preserves W4's N % 4 contract and leaves only unused
    # bytes in the original aligned blob slots; no following tensor offset needs to move.
    corrupt_n = original - 4
    linear["n"] = corrupt_n
    for suffix in ("qweight", "scales", "offsets"):
        tensor = header["tensors"][f"{name}.{suffix}"]
        tensor["shape"][-1] = corrupt_n
        tensor["nbytes"] = (
            linear["k"] * corrupt_n * linear["bits"] // 8
            if suffix == "qweight"
            else linear["k"] // linear["group"] * corrupt_n * 2
        )
    encoded = json.dumps(header).encode()
    # json.dumps is also what the converter uses; all substituted decimal fields preserve their original lengths.
    assert len(encoded) == hlen
    data[16:16 + hlen] = encoded
    bad.write_bytes(data)
    r = run("bench", str(bad), "16", "4")
    assert r.returncode > 0, r.returncode
    assert "layers.0.q: shape" in r.stderr


# ---- red-team 2026-10-26 (findings 04.x): CLI inputs ------------------------------------------------------------

def test_llscore_missing_input_keeps_existing_output(tmp_path):
    out = tmp_path / "out.txt"
    out.write_text("previous results\n")
    r = run("llscore", MODEL, str(tmp_path / "missing.txt"), str(out))
    assert r.returncode > 0 and "cannot open" in r.stderr, r.stderr[-800:]
    assert out.read_text() == "previous results\n"  # used to be truncated before the input was checked


def test_llscore_out_of_range_continuation_rejected(tmp_path):
    items = tmp_path / "items.txt"
    items.write_text("1 2 3 | 4 999999999\n")  # the last continuation id is only scored, never fed to the engine
    r = run("llscore", MODEL, str(items), str(tmp_path / "out.txt"))
    assert r.returncode > 0 and "continuation token id out of range" in r.stderr, r.stderr[-800:]


@pytest.mark.parametrize("line", ["1 999999999999999999 2 | 4", "1 2 x | 4", "1 2 | 4 -"])
def test_llscore_malformed_ids_rejected(tmp_path, line):
    items = tmp_path / "items.txt"
    items.write_text(line + "\n")
    r = run("llscore", MODEL, str(items), str(tmp_path / "out.txt"))
    assert r.returncode > 0 and "not a list of int32 token ids" in r.stderr, r.stderr[-800:]



@pytest.mark.parametrize("bad", ["1 2 x | 4", "1 2 3"])  # bad ids part-way, a line without the "|" separator
def test_llscore_malformed_line_keeps_existing_output(tmp_path, bad):
    items, out = tmp_path / "items.txt", tmp_path / "out.txt"
    items.write_text("1 2 3 | 4 5\n\n" + bad + "\n")
    out.write_text("previous results\n")
    r = run("llscore", MODEL, str(items), str(out))
    assert r.returncode > 0, r.stderr[-800:]
    assert out.read_text() == "previous results\n"  # round-2: the output is written to a temporary file, then renamed

def test_session_malformed_prompt_rejected():
    r = subprocess.run([EXE, "session", MODEL, "1", "512"], input="G 2 1 2 99999999999 3\n", capture_output=True,
                       text=True, timeout=300)
    assert r.returncode > 0 and "not a list of int32 token ids" in r.stderr, r.stderr[-800:]


def session_b_digest(prompts):
    cmd = f"B 3 {len(prompts)}\n" + "".join(" ".join(map(str, p)) + "\n" for p in prompts)
    r = subprocess.run([EXE, "session", MODEL, str(len(prompts)), "512"], input=cmd, capture_output=True, text=True,
                       timeout=300, env=dict(os.environ, CARTHAGE_GATE_DIGEST="1"))
    assert r.returncode == 0, r.stderr[-800:]
    return next(json.loads(l)["logits_fnv64"] for l in r.stdout.splitlines() if "logits_fnv64" in l)


def test_session_batch_digest_covers_the_logits():
    a = session_b_digest([[1, 2, 3], [4, 5, 6, 7]])
    b = session_b_digest([[1, 2, 3], [4, 5, 6, 8]])
    assert a != "cbf29ce484222325" and a != b  # was always the FNV offset basis
    assert a == session_b_digest([[1, 2, 3], [4, 5, 6, 7]])


@pytest.mark.parametrize("lens", ["-1", "0", "16,-4", "x", "16junk", "99999999999", "2147483647"])
def test_prefillprof_nonpositive_length_rejected(lens):
    r = run("prefillprof", MODEL, lens, "1")
    assert r.returncode > 0 and "lengths >= 1" in r.stderr, r.stderr[-800:]


@pytest.mark.parametrize("trace", ["0 0 4\n", "0 8 0\n", "100 8 4\n0 8 4\n", "-1 8 4\n", "0 8 4\njunk\n100 8 4\n",
                                   "0 8 4 9\n", "0 8\n", "\n"])
def test_servesim_invalid_trace_rejected(tmp_path, trace):
    t = tmp_path / "trace.txt"
    t.write_text(trace)
    r = run("servesim", MODEL, str(t), "2", str(tmp_path / "out.txt"))
    assert r.returncode > 0 and "servesim: " in r.stderr, r.stderr[-800:]


def test_batchprof_zero_passes_rejected():
    r = run("batchprof", MODEL, "2", "0")
    assert r.returncode > 0 and "passes >= 1" in r.stderr, r.stderr[-800:]


ORACLE = os.path.join(ROOT, "models", "cbin", "qwen3-0.6b-gptq-had")


@pytest.mark.skipif(not os.path.exists(ORACLE + ".json"), reason="needs the qwen3-0.6b-gptq-had oracle")
@pytest.mark.parametrize("offset", [-1, 10**9])
def test_oracle_row_outside_blob_rejected(tmp_path, offset):
    with open(ORACLE + ".json") as f:
        o = json.load(f)
    o["cases"] = o["cases"][:1]
    o["cases"][0]["prefill_logits"] = offset
    (tmp_path / "o.json").write_text(json.dumps(o))
    (tmp_path / "o.f32").write_bytes(b"\0" * (4 * o["vocab"]))  # one row only
    r = run("test", ORACLE + ".cbin", str(tmp_path / "o"))
    assert r.returncode > 0 and "logits row outside" in r.stderr, r.stderr[-800:]
