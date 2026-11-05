#!/usr/bin/env python3
"""N5 A18 / G157: the data for an offline speculation study.

  python3 tools/spec_streams.py prompts TEXTS.json TOKENIZER.json OUT.json [--base SP1.json]
        token ids per prompt: a user turn in the Qwen2.5 chat template, as SP1's prompts (no system turn); --base
        prepends SP1's already-tokenized prompts (S6's five tasks), so one file holds the whole workload (CPU only)
  python3 tools/spec_streams.py streams MODEL PROMPTS.json OUT.json [--max-new 256]
        each prompt's plain greedy continuation through the C ABI (NativeDense.stream, the certified session sequence)
  python3 tools/spec_streams.py draft-tf DRAFT PROMPTS.json STREAMS.json OUT.json
        the draft model's teacher-forced argmax after every prefix prompt + stream[:i] (i = 0 .. len - 1)

Why offline works: verification is exact, so a drafted token is accepted iff it equals the target's greedy token
given the target's own prefix. A chain of drafts extends only through accepted (= target) tokens, so any predictor's
acceptance at any K follows from the target's stream; a neural draft's from its teacher-forced argmax on that stream.
streams and draft-tf use the GPU: run them under tools/measuring_lock.py. Each output names the model's sha256."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.bench_stats import file_sha256  # noqa: E402

TEMPLATE = "<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"  # SP1's format (prompts_qwen25.json)


def build_prompts(texts: dict, encode, base: dict | None = None) -> dict:
    """{'eos': [...], 'prompts': [{'name', 'ids'}]}: base's prompts first, then each text through the template."""
    out = {"eos": list(base["eos"]) if base else [151645, 151643],
           "prompts": [dict(p) for p in base["prompts"]] if base else []}
    names = {p["name"] for p in out["prompts"]}
    for p in texts["prompts"]:
        if p["name"] in names:
            raise ValueError(f"duplicate prompt name {p['name']!r}")
        out["prompts"].append({"name": p["name"], "ids": encode(TEMPLATE.format(text=p["text"]))})
        names.add(p["name"])
    return out


def cmd_prompts(a) -> int:
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(a.tokenizer))
    base = json.loads(a.base.read_text()) if a.base else None
    out = build_prompts(json.loads(a.texts.read_text()), lambda s: tk.encode(s, add_special_tokens=False).ids, base)
    a.out.write_text(json.dumps(out) + "\n")
    print(f"{len(out['prompts'])} prompts -> {a.out}")
    return 0


def cmd_streams(a) -> int:
    from runtime.native_dense import NativeDense
    P = json.loads(a.prompts.read_text())
    eng = NativeDense(str(a.model), max_len=max(len(p["ids"]) for p in P["prompts"]) + a.max_new + 8)
    out = {"model": str(a.model), "model_sha256": file_sha256(a.model), "max_new": a.max_new, "eos": P["eos"],
           "streams": []}
    try:
        for p in P["prompts"]:
            toks: list[int] = []
            eng.stream(p["ids"], a.max_new, stop_ids=P["eos"], on_token=lambda t, acc=toks: acc.append(t) or True)
            out["streams"].append({"name": p["name"], "prompt": p["ids"], "out": toks})
            print(f"{p['name']}: {len(toks)} tokens")
    finally:
        eng.close()
    a.out.write_text(json.dumps(out) + "\n")
    return 0


def cmd_draft_tf(a) -> int:
    from runtime.native_dense import NativeDense
    S = json.loads(a.streams.read_text())
    P = json.loads(a.prompts.read_text())  # Codex A18 #2: the streams must come from these prompts
    if [(p["name"], p["ids"]) for p in P["prompts"]] != [(x["name"], x["prompt"]) for x in S["streams"]]:
        sys.exit(f"draft-tf: {a.streams} was not recorded from {a.prompts}")
    n = max(len(s["prompt"]) + len(s["out"]) for s in S["streams"])
    eng = NativeDense(str(a.draft), max_len=n + 8)
    out = {"draft": str(a.draft), "draft_sha256": file_sha256(a.draft), "target_sha256": S["model_sha256"],
           "argmax": []}
    try:
        for s in S["streams"]:
            seq, am = s["prompt"] + s["out"], []
            for i in range(len(s["out"])):  # the draft's argmax for out[i], given prompt + out[:i]
                lg = eng.prefill_logits(seq[:len(s["prompt"]) + i])
                am.append(max(range(len(lg)), key=lg.__getitem__))
            out["argmax"].append({"name": s["name"], "argmax": am})
            print(f"{s['name']}: {sum(x == y for x, y in zip(am, s['out'], strict=True))} / {len(am)} first-token matches")
    finally:
        eng.close()
    a.out.write_text(json.dumps(out) + "\n")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="data for an offline speculation study (N5 A18 / G157)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("texts", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path)
    p = sub.add_parser("streams")
    p.add_argument("model", type=Path)
    p.add_argument("prompts", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--max-new", type=int, default=256)
    p = sub.add_parser("draft-tf")
    p.add_argument("draft", type=Path)
    p.add_argument("prompts", type=Path)
    p.add_argument("streams", type=Path)
    p.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    return {"prompts": cmd_prompts, "streams": cmd_streams, "draft-tf": cmd_draft_tf}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
