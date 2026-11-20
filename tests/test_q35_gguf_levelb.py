"""N5 G631: the GGUF Level B row (research/n5/results/n35/gguf_levelb/q35_gguf_levelb.py). CPU only.

  the batching   the server's prompt batches: n_batch, the checkpoint breaks n_ubatch + 4 and 4 before a prompt's end
  the commands   tf_llama's command lines feed every token of a task once, in order, and write exactly the rows of
                 Level B's serve schedule (one per output token)
  the header     the bounded GGUF reader on synthetic files: values, arrays, tensors; garbage and lies refused
  the scorer     on G614's stored native logits against Level B's W4 oracle it reproduces the committed record
                 (pooled +0.00321, its interval, KL, top-1, per task) - skipped where those files are absent; from
                 G544's per-token arrays the summary reproduces +0.00264"""
import importlib
import io
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "research/n5/results/n35/gguf_levelb"
sys.path.insert(0, str(D))
G: Any = importlib.import_module("q35_gguf_levelb")


# ---- the batching --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n, want", [
    (1, [1]), (3, [3]), (4, [4]), (5, [1, 4]), (10, [6, 4]), (516, [512, 4]), (517, [1, 512, 4]),
    (600, [84, 512, 4]), (2048, [1532, 512, 4]), (2600, [2048, 36, 512, 4]), (5000, [2048, 2048, 388, 512, 4])])
def test_server_batches(n: int, want: list) -> None:
    got = G.server_batches(n)
    assert got == want and sum(got) == n and max(got) <= G.N_BATCH


def test_server_batches_against_the_server_loop() -> None:
    """A transcription of update_slots' loop (tools/server/server-context.cpp 4490-4558, checkpoints on, no spans)."""
    def loop(n: int, n_batch: int, n_ubatch: int) -> list:
        out, done = [], 0
        while done < n:
            size = 0
            while done < n and size < n_batch:
                size += 1
                done += 1
                if any(n == done + min(n_batch, off) for off in (4 + n_ubatch, 4)):
                    break
            out.append(size)
        return out
    for n_batch, n_ubatch in ((2048, 512), (64, 16), (8, 8), (5, 2)):
        for n in range(1, 700):
            assert G.server_batches(n, n_batch, n_ubatch) == loop(n, n_batch, n_ubatch), (n, n_batch, n_ubatch)


# ---- the commands --------------------------------------------------------------------------------------------------
def test_client_lines_feed_every_token_and_write_the_serve_rows() -> None:
    LB = G._lb()
    tasks = LB.load_tasks(G.TASKS)
    for name, t in tasks.items():
        for limit in (0, 1, 64, 300):
            tt = G.truncate(t, limit) if limit else t
            cmds, rows = LB.schedule(tt["part"], "serve")
            ls = G.client_lines(tt["ids"], cmds)
            assert ls[0] == "R" and G.lines_rows(ls) == len(rows)
            fed = [int(x) for ln in ls[1:] for x in ln.split()[1:]]
            last_out = max(i for i, p in enumerate(tt["part"]) if p == G.OUTPUT) if G.OUTPUT in tt["part"] else -1
            assert fed == tt["ids"][:len(fed)] and len(fed) == (last_out if last_out >= 0 else 0), name
            # each B1 closes a P piece, and the rows it and the S lines write follow the schedule's positions
            at, written = 0, []
            for ln in ls[1:]:
                k = len(ln.split()) - 1
                if ln.startswith("B1"):
                    written.append(at + k - 1)
                elif ln.startswith("S"):
                    written += list(range(at, at + k))
                at += k
            assert written == rows, name
            assert all(len(ln.split()) - 1 <= G.N_BATCH for ln in ls[1:])
            if limit:
                assert sum(p == G.OUTPUT for p in tt["part"]) == min(limit, sum(p == G.OUTPUT for p in t["part"]))
                assert tt["part"][-1] == G.OUTPUT or len(tt["ids"]) == len(t["ids"])
        assert sum(1 for p in t["part"] if p == G.OUTPUT) == len(LB.schedule(t["part"], "serve")[1])


# ---- the header ----------------------------------------------------------------------------------------------------
def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def _gguf(kvs: list, tensors: list, n_kv: Any = None) -> bytes:
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs) if n_kv is None else n_kv)
    for k, body in kvs:
        out += _s(k) + body
    for name, dims, typ, off in tensors:
        out += _s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<IQ", typ, off)
    return out


def test_gguf_header_reads_values_arrays_tensors() -> None:
    toks = struct.pack("<IIQ", 9, 8, 3) + _s("a") + _s("Ġb") + _s("<|im_end|>")
    raw = _gguf([("general.architecture", struct.pack("<I", 8) + _s("qwen35moe")),
                 ("qwen35moe.block_count", struct.pack("<II", 4, 40)),
                 ("x.f", struct.pack("<If", 6, 0.5)),
                 ("tokenizer.ggml.tokens", toks),
                 ("tokenizer.ggml.scores", struct.pack("<IIQ", 9, 6, 2) + struct.pack("<ff", 1.0, 2.0))],
                [("output.weight", [2048, 248320], 14, 0), ("blk.0.ffn_up_exps.weight", [2048, 512, 256], 12, 64)])
    h = G.read_gguf_header(io.BytesIO(raw))
    assert h["kv"]["general.architecture"] == "qwen35moe" and h["kv"]["qwen35moe.block_count"] == 40
    assert h["kv"]["x.f"] == 0.5 and h["kv"]["tokenizer.ggml.tokens"] == ["a", "Ġb", "<|im_end|>"]
    assert h["kv"]["tokenizer.ggml.scores"] == {"array_len": 2, "type": 6}
    assert [(t["name"], t["type"], t["dims"]) for t in h["tensors"]] == [
        ("output.weight", "Q6_K", [2048, 248320]), ("blk.0.ffn_up_exps.weight", "Q4_K", [2048, 512, 256])]


@pytest.mark.parametrize("raw", [
    b"GGML" + b"\0" * 20,                                                         # not a GGUF
    _gguf([("k", struct.pack("<I", 8) + struct.pack("<Q", 1 << 40))], []),        # a string of 1 TB
    _gguf([("k", struct.pack("<IIQ", 9, 4, 1 << 40))], []),                       # an array of 2^40
    _gguf([("k", struct.pack("<IIQ", 9, 9, 1))], []),                             # an array of arrays
    _gguf([("k", struct.pack("<I", 99))], []),                                    # an unknown type
    _gguf([], [], n_kv=1 << 40),                                                  # 2^40 keys
    _gguf([], [("t", [1] * 9, 0, 0)]),                                            # nine dimensions
    _gguf([("k", struct.pack("<I", 8) + _s("abc"))], [])[:-2]])                   # truncated
def test_gguf_header_refuses(raw: bytes) -> None:
    with pytest.raises(ValueError):
        G.read_gguf_header(io.BytesIO(raw))


# ---- the scorer ----------------------------------------------------------------------------------------------------
NATIVE_FILES = (G.NATIVE_DIR / "levelb_native_levers.f32", G.NATIVE_DIR / "levelb_native_levers.json", G.W4_HIDDEN)


def test_summary_reproduces_g544_from_its_tokens() -> None:
    if not G.NATIVE_FULL_TOKENS.exists():
        pytest.skip("G544's per-token arrays are not on this host")
    LB = G._lb()
    z = np.load(G.NATIVE_FULL_TOKENS)
    runs = [{"task": n, "mode": "serve"} for n in G.TASKS]
    per = [{k: z[f"{n}.serve.{k}"] for k in ("nll", "nll_ref", "kl", "changed", "margin", "entropy", "cat")}
           for n in G.TASKS]
    got = G.output_summary(LB, runs, per)["output"]
    want = json.loads(G.NATIVE_FULL_RECORD.read_text())["serve"]["output"]
    assert got == want
    assert round(got["pooled"], 4) == 0.0026


@pytest.mark.skipif(not all(p.exists() for p in NATIVE_FILES) or os.environ.get("G631_SCORER") != "1",
                    reason="G614's logits (9.4 GB) and the W4 oracle: set G631_SCORER=1 on the host that has them")
def test_scorer_reproduces_g614_from_its_logits() -> None:
    """The whole chain on the stored native logits: the record's serve block, exactly."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    LB = G._lb()
    rec = json.loads((G.NATIVE_DIR / "levelb_native_levers.json").read_text())
    runs = [r for r in rec["runs"] if r["mode"] == "serve"]
    ref = G.W4Ref(LB)
    got = G.logits_reader(G.NATIVE_DIR / "levelb_native_levers.f32", ref.vocab,
                          {(r["task"], r["mode"]): r["first_row"] for r in rec["runs"]})
    per = G.score_runs(LB, runs, LB.load_tasks(G.TASKS), ref, got)
    out = G.output_summary(LB, runs, per)
    want = json.loads(G.NATIVE_RECORD.read_text())["serve"]
    assert out["output"] == want["output"] and out["output_classes"] == want["output_classes"]
    assert round(out["output"]["pooled"], 5) == 0.00321
