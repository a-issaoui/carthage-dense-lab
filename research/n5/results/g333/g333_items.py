"""N5 G333 (plans/2026-11-13_g333_reassociation_gate.md): the task-text windows of the reassociation gate (CPU only).

  g333_items.py OUT_DIR   GSM8K in the benchmark's own format, `Question: ...\\nAnswer: <gold solution>\\n\\n` for the
                          pinned set D items, then set C's, in order, tokenised as one stream and cut into 512-id ppllong windows at
                          stride 256 (the last 256 are scored, so every token after the first 256 is scored once);
                          the first 400 windows -> OUT_DIR/task512_gsm8k.txt

The gold solutions come from the local copy of the pinned dataset commit (offline); each row is checked against the
pinned item (question and gold number) before it is used.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
W, STRIDE, N = 512, 256, 400


def windows(ids: list[int], w: int = W, stride: int = STRIDE, n: int = N) -> list[list[int]]:
    """The first n windows of w ids at the given stride; a stream too short for n windows is an error."""
    out = [ids[s:s + w] for s in range(0, len(ids) - w + 1, stride)][:n]
    if len(out) < n:
        raise SystemExit(f"{len(ids)} tokens hold {len(out)} windows of {w} at stride {stride}, {n} needed")
    return out


def stream() -> str:
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    import datasets
    sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "bench/baselines")]
    import gsm8k
    import gsm8k_eval as ge
    test = datasets.load_dataset("openai/gsm8k", "main", revision=ge.EXT_REV)["test"]
    its = gsm8k.items("D")[0] + gsm8k.items("C")[0]  # D alone holds 380 windows
    parts = []
    for it in its:
        t = test[it["i"]]
        if not it["prompt"].endswith(f"Question: {t['question']}\nAnswer:") or ge.gold(t["answer"]) != it["gold"]:
            raise SystemExit(f"the local dataset does not reproduce pinned item {it['i']}")
        parts.append(f"Question: {t['question']}\nAnswer: {ge.clean(t['answer'])}\n\n")
    return "".join(parts)


def main(out: Path) -> None:
    sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "bench/baselines")]
    import gsm8k
    text = stream()
    t = gsm8k.tok()
    ids = t.encode(text, add_special_tokens=False)
    if t.decode(ids, skip_special_tokens=True) != text:
        raise SystemExit("the tokenizer does not round-trip the task text")
    ws = windows(ids)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "task512_gsm8k.txt"
    f.write_text("".join(" ".join(map(str, w)) + "\n" for w in ws))
    print(f"{f}: {len(ws)} windows of {W} (stride {STRIDE}) from {len(ids)} tokens")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
