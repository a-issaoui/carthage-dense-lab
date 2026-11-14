"""G228: the 7B's greedy tokens from one build tree (its own runtime/native_bpts.py and build/libcarthage_bpts.so), for a
cross-build identity check (CUDA 13.2 vs 13.3): the bench prompts (research/x5/results/l1_specplain_prompts.json), N
tokens each, K3 (speculative) and K0 (plain), at the served config; JSON on stdout.
  python3 research/n5/results/g228/xbuild_tokens.py TREE N [PROMPTS]"""
import json
import os
import sys


def main(tree: str, n: int, limit: int) -> None:
    sys.path.insert(0, tree)
    from runtime import native_bpts
    assert os.path.realpath(native_bpts.LIB).startswith(os.path.realpath(tree)), native_bpts.LIB
    prompts = [c["prompt"] for c in json.load(open(os.path.join(tree, "research/x5/results/l1_specplain_prompts.json")))["cases"]]
    e = native_bpts.NativeBpts(os.path.join(tree, "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin"), max_len=2048,
                               lo_cache_mb=240)
    out = {}
    try:
        for K in (3, 0):
            rows = []
            for ids in prompts[:limit]:
                toks = []
                e.stream(ids, n, K=K, on_token=lambda t, o=toks: o.append(t) or True)
                rows.append(toks)
            out[f"K{K}"] = rows
    finally:
        e.close()
    print(json.dumps({"lib": native_bpts.LIB, "tokens": out}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1000)
