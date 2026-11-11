"""N5 G208 Q0a: the long-context windows for `carthage-bpts ppllong` (design I.6 R9), tokenized for Qwen2.5.

tools/longctx_gate.py's items are Qwen3 token ids (its TOKENIZER), so the 7B needs its own set: the same two corpora
(WikiText-2 test, the repository source corpus), the same rule (consecutive non-overlapping windows from the start),
the Qwen2.5 tokenizer (models/hf/Qwen2.5-1.5B-Instruct: the Qwen2.5 family shares it; research/x5/long_ctx_cap.py
uses it for the 7B). One line of space-separated ids per window, plus items.json with each file's sha256.
    python3 research/n5/results/g208/q0a/make_items.py WINDOW WINDOWS
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(__file__).resolve().parent / "items"
TOKENIZER = ROOT / "models/hf/Qwen2.5-1.5B-Instruct"
CORPORA = {"wt2": ROOT / "data/wikitext2-test.raw", "src": ROOT / "data/carthage-source-eval.raw"}


def main():
    from transformers import AutoTokenizer

    window, count = int(sys.argv[1]), int(sys.argv[2])
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER), local_files_only=True)
    manifest = {"window": window, "tokenizer": str(TOKENIZER.relative_to(ROOT)), "corpora": {}}
    staged = {}
    for name, path in CORPORA.items():
        ids = tok(path.read_text(encoding="utf-8"), add_special_tokens=False)["input_ids"]
        rows = [ids[i:i + window] for i in range(0, len(ids) - window + 1, window)][:count]
        if len(rows) < count:
            raise SystemExit(f"{name}: {len(ids)} tokens hold {len(rows)} windows of {window}, {count} wanted")
        staged[name] = text = "".join(" ".join(map(str, r)) + "\n" for r in rows)
        manifest["corpora"][name] = {"source": str(path.relative_to(ROOT)),
                                     "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                     "tokens": len(ids), "windows": len(rows),
                                     "file": f"items_{name}_{window}.txt",
                                     "sha256": hashlib.sha256(text.encode()).hexdigest()}
        print(f"{name}: {len(ids)} tokens -> {len(rows)} windows of {window}")
    # consistency with the 7B's ppl token file (models/wikitext2-test.qwen25.i32, the G204 / queue 56 input)
    ref = np.fromfile(ROOT / "models/wikitext2-test.qwen25.i32", dtype=np.int32)
    head = [int(t) for t in staged["wt2"].split("\n", 1)[0].split()[:4096]]
    manifest["wt2_prefix_equals_qwen25_i32"] = bool(np.array_equal(ref[:len(head)], np.array(head, dtype=np.int32)))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in staged.items():
        (OUT / f"items_{name}_{window}.txt").write_text(text)
    (OUT / f"items_{window}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
