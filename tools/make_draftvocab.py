"""N5 G221: build the draft-vocabulary sidecar of a 7B BPTS .cbin: every token id of [0, V) ranked by the sum of its
per-source relative frequencies (each source weighs equally; exploratory coverage on GSM8K C, research/n5/plans/
2026-11-10_g221_draft_head.md), ties by lower id, interleaved with the tokenizer's id (merge) order. The engine drafts with the head's columns for the first N ids
(CARTHAGE_DRAFT_VOCAB_N), sorted ascending at load; verify keeps the full head, so the emitted tokens never change.
Inputs come only from ALLOW (canonical name, path, pinned sha256), resolved inside ROOTS; anything in DENY (the
evaluation streams and the G221 confirmation set) is refused. The file binds the .cbin by its size and the sha256 of
its header + tensor index (bytes [0, data offset)); the full-file sha256 is research/n5/models.sha256's job.
Layout (little endian): MAGIC, u32 version, u32 V, u32 count, u32 manifest_len, u64 cbin_size,
32 B cbin index sha256, 32 B manifest sha256, the manifest (JSON), zero pad to 4, int32 ids[count]; exact size.
  python3 tools/make_draftvocab.py MODEL.cbin OUT.draftvocab.bin
"""
import hashlib
import json
import os
import struct
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAGIC = b"CDVOCAB1"
HEADER = 8 + 4 * 4 + 8 + 32 + 32
GENERATOR = "make_draftvocab 2"
ROOTS = (ROOT, "/models")
ALLOW = {
    "wikitext2-train": ("data/wikitext2-train.raw",
                        "fc1dd2874bf42e945db9bd38e856ae18010f5c088e7446c706c5ba2f39310ee3"),
    # the served file's own GSM8K D outputs (queue 57; D is development evidence)
    "gsm8k-D-outputs-c1": ("reports/baselines/runs/carthage-bpts-r1gh-q25-7b/qwen2.5-7b/gsm8k/d1/driver.jsonl",
                           "739c31780f989204a5db4fddf01e4337a4aadf879ac461d3363d8f8158f23549"),
    # the qwen2.5-7b cell's tokenizer (bench/baselines/common.py), byte-identical to the 7B's own tokenizer.json
    "tokenizer": ("models/hf/Qwen2.5-1.5B-Instruct/tokenizer.json",
                  "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
}
DENY = {
    "6146bca074f4c6c5e07de7e96cc968adab3833dbdafeda21830f27558eea3d9b": "GSM8K train (the G221 confirmation source)",
    "bcbdbf44b3ff8918a1f3a87f161c3232c6ffd404874ecf41a4b537f57cf2d6cf": "GSM8K C prompts",
    "bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a": "WikiText-2 test",
    "999e4053bac19f6b028e6615fbb8a9f29c6b6ebc1f91a7da9e5c7f401fb784e7": "WikiText-2 test (token ids)",
    "ebe8f8ed7bb2f416123b04e3dcd374eb1ef62b67e04a613653e33872904510b4": "the specplain bench prompts",
}


def check_input(path: str, sha: str) -> bytes:
    """The bytes of an allowlisted input (read once, so what is hashed is what is used): inside ROOTS, content == its
    pin, never a denied stream."""
    real = os.path.realpath(path)
    if not any(real == r or real.startswith(os.path.realpath(r) + os.sep) for r in ROOTS):
        raise ValueError(f"{path}: resolves outside the approved roots ({real})")
    with open(real, "rb") as f:
        data = f.read()
    got = hashlib.sha256(data).hexdigest()
    if got in DENY:
        raise ValueError(f"{path}: refused, {DENY[got]}")
    if got != sha:
        raise ValueError(f"{path}: sha256 {got} != pinned {sha}")
    return data


def rank(sources: list, V: int) -> np.ndarray:
    """All ids of [0, V) by the sum of per-source relative frequencies, descending; ties by lower id."""
    score = np.zeros(V)
    for s in sources:
        if len(s) and (s.min() < 0 or s.max() >= V):
            raise ValueError("token id out of [0, V)")
        c = np.bincount(s, minlength=V).astype(np.float64)
        if c.sum():
            score += c / c.sum()
    return np.lexsort((np.arange(V), -score)).astype(np.int32)


def interleave(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Two rankings of [0, V) merged by taking from each in turn, skipping ids already taken."""
    V = len(a)
    if len(b) != V or not (np.sort(a) == np.arange(V)).all() or not (np.sort(b) == np.arange(V)).all():
        raise ValueError("interleave: two permutations of the same [0, V)")
    seen, out = np.zeros(V, bool), []
    for x, y in zip(a.tolist(), b.tolist(), strict=True):
        for z in (x, y):
            if not seen[z]:
                seen[z] = True
                out.append(z)
    return np.array(out, np.int32)


def cbin_index(path: str) -> tuple:
    """(file size, sha256 of the header + tensor index: bytes [0, data offset), the parsed header), from one read."""
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        head = f.read(16)
        if len(head) < 16 or head[:8] != b"CBIN0001":
            raise ValueError(f"{path}: not a CBIN0001 file")
        hlen = struct.unpack("<Q", head[8:])[0]
        if hlen > size - 16:
            raise ValueError(f"{path}: header length past the end")
        blob = 16 + hlen
        blob += (256 - blob % 256) % 256
        if blob > size:
            raise ValueError(f"{path}: no tensor region after the header")
        f.seek(0)
        index = f.read(blob)
    return size, hashlib.sha256(index).hexdigest(), json.loads(index[16:16 + hlen])


def write(path: str, ids: np.ndarray, cbin_size: int, cbin_index_sha256: str, manifest: dict) -> None:
    man = json.dumps(manifest, sort_keys=True).encode()
    hdr = MAGIC + struct.pack("<IIIIQ", 1, len(ids), len(ids), len(man), cbin_size)
    hdr += bytes.fromhex(cbin_index_sha256) + hashlib.sha256(man).digest()
    with open(path, "wb") as f:
        f.write(hdr + man + b"\0" * ((4 - len(man) % 4) % 4) + ids.astype("<i4").tobytes())


def read(path: str) -> dict:
    """Parse and validate: exact size, version 1, count == V and the ids a permutation of [0, V)."""
    raw = open(path, "rb").read()
    if len(raw) < HEADER or raw[:8] != MAGIC:
        raise ValueError(f"{path}: not a draft-vocabulary sidecar")
    ver, V, count, mlen, csize = struct.unpack_from("<IIIIQ", raw, 8)
    off = HEADER + (mlen + 3) // 4 * 4
    if ver != 1 or count < 1 or count != V or len(raw) != off + 4 * count:
        raise ValueError(f"{path}: bad version / count / size")
    ids = np.frombuffer(raw, "<i4", count, off)
    if ids.min() < 0 or ids.max() >= V or len(np.unique(ids)) != count:
        raise ValueError(f"{path}: ids out of range or duplicated")
    man = raw[HEADER:HEADER + mlen]
    if hashlib.sha256(man).digest() != raw[64:96]:
        raise ValueError(f"{path}: manifest hash mismatch")
    return {"version": ver, "V": V, "count": count, "cbin_size": csize, "cbin_index_sha256": raw[32:64].hex(),
            "manifest_sha256": raw[64:96].hex(), "manifest": json.loads(man), "ids": ids}


def main(argv: list) -> None:
    cbin, out = argv
    if os.path.exists(out) and any(os.path.samefile(out, x) for x in
                                   [cbin] + [os.path.join(ROOT, p) for p, _ in ALLOW.values()]):
        raise ValueError(f"{out}: the output is the model or an input")
    data = {k: check_input(os.path.join(ROOT, p), s) for k, (p, s) in ALLOW.items()}
    size, idx, header = cbin_index(cbin)
    V = int(header["config"]["vocab"])
    from tokenizers import Tokenizer
    tok = Tokenizer.from_str(data["tokenizer"].decode("utf-8"))
    wt = np.array(tok.encode(data["wikitext2-train"].decode("utf-8"), add_special_tokens=False).ids, np.int64)
    d = np.array([t for line in data["gsm8k-D-outputs-c1"].decode().splitlines() for r in [json.loads(line)]
                  if r["kind"] == "gsm8k" for t in r["tok"]], np.int64)
    # G221 (4): the corpora lack chat / markdown tokens (' **', '  '), which the served traffic is full of: the corpus
    # ranking is interleaved with the tokenizer's merge order (id order, the BPE training corpus's frequency prior);
    # coverage at 32k [measured, exploratory]: GSM8K C 99.54 -> 99.35%, chat outputs 87.5-93.8 -> 97.9%
    manifest = {"generator": GENERATOR, "weighting": "sum of per-source relative frequencies, ties by lower id, "
                                                     "interleaved with id order",
                "inputs": [{"name": k, "path": p, "sha256": s} for k, (p, s) in sorted(ALLOW.items())],
                "tokens": {"wikitext2-train": len(wt), "gsm8k-D-outputs-c1": len(d)}}
    write(out, interleave(rank([wt, d], V), np.arange(V, dtype=np.int32)), size, idx, manifest)
    print(f"{out}: V {V}, wikitext2-train {len(wt):,} + D outputs {len(d):,} tokens, cbin index {idx[:12]}")


if __name__ == "__main__":
    main(sys.argv[1:])
