"""Baseline comparison shared definitions: model, token stream, passages, perplexity chunks.

Copied 2026-10-26 from the historical tree's bench/phase3/common.py (/home/anarchy/Dev/gpu @ deea3db, Phase 3 protocol
rev 3, docs/phase3/PROTOCOL.md there). Changes: repository paths; the one cell this repository serves (Qwen3-0.6B, from
its local checkpoint, byte-identical to the one the reference was computed from); LONG passages (2,048 and 4,096-token
prompts) for the long-context decode workload, which Phase 3 did not measure.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WIKI = ROOT / "data/wikitext2-test.raw"
WIKI_SHA = "bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a"
REF = ROOT / "reports/baselines/reference"
RUNS = ROOT / "reports/baselines/runs"
THIRD = ROOT / "third_party"

# cell id -> source checkpoint, reference dtype (protocol section 2: the original bf16 weights computed in fp32)
MODELS = {"qwen3-0.6b": (str(ROOT / "models/hf/Qwen3-0.6B"), "float32")}

N_CHUNKS, CHUNK, FIRST = 40, 512, 256          # llama-perplexity -c 512 semantics
SMOKE = (20480, 256)
W1 = [(21504 + 512 * i, 512) for i in range(3)]
W2 = [(24576 + 128 * j, 128) for j in range(8)]
LONG = {2048: (32768, 2048), 4096: (36864, 4096)}  # one passage per length, disjoint from the others


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ids_sha(ids) -> str:
    return sha(" ".join(map(str, ids)).encode())


def file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def tokenizer(cell):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODELS[cell][0], trust_remote_code=False)


def bos_of(tok):
    """BOS id if the tokenizer's default encode adds one, else None."""
    probe = tok.encode("a")
    return probe[0] if tok.bos_token_id is not None and probe and probe[0] == tok.bos_token_id else None


def stream(tok):
    text = WIKI.read_bytes()
    if sha(text) != WIKI_SHA:
        raise SystemExit("wikitext file hash mismatch")
    return tok.encode(text.decode())


def window(ids, start, n, bos):
    x = list(ids[start:start + n])
    if len(x) != n:
        raise SystemExit(f"stream too short for window {start}+{n}")
    if bos is not None:
        x[0] = bos
    return x


def chunks(ids, bos):
    return [window(ids, CHUNK * c, CHUNK, bos) for c in range(N_CHUNKS)]


def manifest(cell):
    return json.loads((REF / cell / "manifest.json").read_text())
