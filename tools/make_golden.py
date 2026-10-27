#!/usr/bin/env python3
"""Golden .cbin files (docs/FORMAT.md, ROADMAP V3): a tiny seeded Qwen3-style model written by today's writers, committed
with the outputs today's reader produces, so a later reader is checked against an old file and a later writer against
the committed bytes (tests/test_format_golden.py).

The model (vocab 512, hidden 128, 2 layers, head_dim 64 (the INT8-cache paths need 64 or 128), random weights, seed 0) goes through `tools/convert.py` (W4 g64,
W8 V, tied W8 head) and `tools/make_hb_cbin.py` (W6 tied head, the qhigh layout), so the file holds every linear format
the dense reader loads. Paths are replaced by fixed names so the bytes do not depend on where it was built.

    python3 tools/make_golden.py                       # write tests/golden/v1/qwen3-tiny.cbin + ids.txt
    python3 tools/make_golden.py --expect              # also record the native reader's outputs (GPU; measuring lock)
    python3 tools/make_golden.py --out-dir DIR         # rebuild elsewhere (the writer-stability test)
"""
import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from cbin_checksum import seal  # noqa: E402

NAME = "qwen3-tiny.cbin"
EXE = os.path.join(ROOT, "build", "carthage-native")
ITEMS = "1 2 3 4 5 6 7 8 | 9 10 11 12\n100 200 300 | 400 500\n511 0 17 | 42\n"
MAX_LEN = 512  # covers detgen's 240-token prompts + 16 generated tokens; the stored RoPE table covers it


def build(out_dir):
    import torch
    import transformers as t
    torch.manual_seed(0)
    cfg = t.Qwen3Config(vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                        num_attention_heads=2, num_key_value_heads=1, head_dim=64, max_position_embeddings=MAX_LEN,
                        rms_norm_eps=1e-6, tie_word_embeddings=True, initializer_range=0.1)
    m = t.AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        hf, base, out = os.path.join(tmp, "hf"), os.path.join(tmp, "base.cbin"), os.path.join(out_dir, NAME)
        m.save_pretrained(hf)
        run = lambda *a: subprocess.run([sys.executable, *a], cwd=ROOT, check=True, capture_output=True)  # noqa: E731
        run("tools/convert.py", hf, base, "--bits", "4", "--group", "64", "--head-bits", "8",
            "--max-len", str(MAX_LEN), "--bits-overrides", '{"v": 8}')
        run("tools/make_hb_cbin.py", base, out + ".tmp", "--recipe", '{"head": "w6"}', "--source", hf)

        def fixed_names(h):
            h["source"] = "golden:qwen3-tiny"
            h["ir"]["source"]["path"] = "golden:qwen3-tiny"
            h["recipe_5_2d"]["base"] = "base.cbin"
        seal(out + ".tmp", fixed_names)
        os.replace(out + ".tmp", out)
    rng = random.Random(0)  # detgen prompts: CARTHAGE_BATCH_IDS, 4 x 241 ids inside the vocabulary
    with open(os.path.join(out_dir, "ids.txt"), "w") as f:
        f.write(" ".join(str(rng.randrange(512)) for _ in range(4 * 241)) + "\n")
    with open(os.path.join(out_dir, "items.txt"), "w") as f:
        f.write(ITEMS)
    return out


# reader configurations recorded: the defaults, the recommended launch flags (README), and those with the INT8-V cache
RECOMMENDED = {"CARTHAGE_PAIR_SILUFUSE": "1", "CARTHAGE_O_RESFUSE": "1", "CARTHAGE_D_RESFUSE": "1",
               "CARTHAGE_HEAD_ARGMAX": "1", "CARTHAGE_TRW1": "1"}
CONFIGS = {"default": {}, "recommended": RECOMMENDED, "recommended_kv8v": {**RECOMMENDED, "CARTHAGE_KV8V": "1"}}


def reader_outputs(golden_dir, tmp, flags):
    """What the native reader computes on the golden file: llscore lines and 16 greedy steps x 4 users + digest."""
    path = os.path.join(golden_dir, NAME)
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    env.update(flags)
    env.update(CARTHAGE_MAX_LEN=str(MAX_LEN), CARTHAGE_GATE_DIGEST="1",
               CARTHAGE_BATCH_IDS=os.path.join(golden_dir, "ids.txt"))
    ll, dg = os.path.join(tmp, "ll.txt"), os.path.join(tmp, "dg.txt")
    for argv in (["llscore", path, os.path.join(golden_dir, "items.txt"), ll], ["detgen", path, dg, "16"]):
        r = subprocess.run([EXE, *argv], env=env, capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError(f"{argv[0]}: rc {r.returncode}: {r.stderr[-500:]}")
    return {"llscore": open(ll).read().splitlines(), "detgen": open(dg).read().splitlines()}


def gpu_arch():
    """The architecture of the device the reader runs on (CUDA device 0 under CUDA_VISIBLE_DEVICES), not nvidia-smi's
    first physical GPU."""
    r = subprocess.run([os.path.join(ROOT, "build", "cudaprops")], capture_output=True, text=True, timeout=60)
    if r.returncode:
        raise RuntimeError(f"build/cudaprops: rc {r.returncode}: {r.stderr[-300:]}")
    major, minor = json.loads(r.stdout)["devices"][0]["cc"]
    return f"sm_{major}{minor}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "tests", "golden", "v1"))
    ap.add_argument("--expect", action="store_true")
    a = ap.parse_args()
    out = build(a.out_dir)
    sha = hashlib.sha256(open(out, "rb").read()).hexdigest()
    print(f"wrote {out} ({os.path.getsize(out)} B, sha256 {sha})")
    if a.expect:
        import torch
        import transformers
        with tempfile.TemporaryDirectory() as tmp:
            outs = {name: reader_outputs(a.out_dir, tmp, flags) for name, flags in CONFIGS.items()}
        exp = {"file": NAME, "file_sha256": sha, "max_len": MAX_LEN, "outputs": {gpu_arch(): outs},
               "writer": {"torch": torch.__version__, "transformers": transformers.__version__,
                          "python": platform.python_version()}}
        with open(os.path.join(a.out_dir, "expected.json"), "w") as f:
            json.dump(exp, f, indent=1)
            f.write("\n")
        print(json.dumps(outs, indent=1))


if __name__ == "__main__":
    main()
