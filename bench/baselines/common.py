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
MODELS = {"qwen3-0.6b": (str(ROOT / "models/hf/Qwen3-0.6B"), "float32"),
          "qwen3-0.6b-wt2val": (str(ROOT / "models/hf/Qwen3-0.6B"), "float32")}
for _m in ("1.5b", "3b"):  # ROADMAP M0 (GATES amendment 2026-10-28b): the same chunks, each model's own tokenizer
    MODELS[f"qwen2.5-{_m}"] = MODELS[f"qwen2.5-{_m}-wt2val"] = (str(ROOT / f"models/hf/Qwen2.5-{_m.upper()}-Instruct"),
                                                                 "float32")
MODELS["qwen2.5-7b"] = (str(ROOT / "models/hf/Qwen2.5-1.5B-Instruct"), "float32")  # X5 L1: the tokenizer only (shared)
# cell id -> its text (default WikiText-2 test). wt2val: the held-out WikiText-2 validation split of GATES amendment
# 2026-10-27b (perplexity only; ggml-org/ci wikitext-2-raw-v1.zip wiki.valid.raw with blank lines dropped)
TEXTS = {"qwen3-0.6b-wt2val": (ROOT / "data/wikitext2-valid.raw",
                               "8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f")}
TEXTS.update({c: TEXTS["qwen3-0.6b-wt2val"] for c in MODELS if c.endswith("-wt2val")})


def text_of(cell):
    return TEXTS.get(cell, (WIKI, WIKI_SHA))

N_CHUNKS, CHUNK, FIRST = 40, 512, 256          # llama-perplexity -c 512 semantics
SMOKE = (20480, 256)
W1 = [(21504 + 512 * i, 512) for i in range(3)]
W2 = [(24576 + 128 * j, 128) for j in range(8)]
# one passage per length, disjoint from the others (N1, 2026-11-03: 8,192 / 16,384 / 32,000 for full native context;
# 32,000 + the 256 positions run.py adds fits a 32,768-position engine)
LONG = {2048: (32768, 2048), 4096: (36864, 4096), 8192: (40960, 8192), 16384: (49152, 16384), 32000: (65536, 32000)}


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


def stream(tok, cell="qwen3-0.6b"):
    path, want = text_of(cell)
    text = path.read_bytes()
    if sha(text) != want:
        raise SystemExit(f"{path}: text file hash mismatch")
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
