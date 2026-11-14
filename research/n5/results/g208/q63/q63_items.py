"""N5 G208 queue 63: the ppllong inputs that Q0a did not freeze (CPU only).

  q63_items.py ppl512 OUT_DIR   the 583 WikiText-2 ppl chunks (models/wikitext2-test.qwen25.i32, 512 ids each, the
                                `carthage-bpts ppl` chunks) as ppllong windows: OUT_DIR/ppl512_wt2.txt
  q63_items.py req P N OUT       one `carthage-bpts session` request line ('G N' + the first P ids of the token file),
                                for the profiler rows that run the binary directly (python dies under ncu)
  q63_items.py cap N OUT_DIR    16 windows of N ids per corpus (research/n5/results/g208/q0a/make_items.py's rule and
                                tokenizer, written to OUT_DIR, not Q0a's items/), plus each window's last 12,288 ids
                                (the fp16 left-truncated comparator of design I.6's diagnostic beyond 12,288)
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
TRUNC = 12288
PPL_CHUNKS = 583  # `carthage-bpts ppl`'s 583 chunks of the 298,938-token file (queues 56 / 58 [measured])


def ppl512(out: Path, src: Path = ROOT / "models/wikitext2-test.qwen25.i32") -> Path:
    ids = np.fromfile(src, dtype=np.int32)
    n = len(ids) // 512
    if n != PPL_CHUNKS:  # Codex q63 r1 #9: a truncated token file must not pass as the 583-chunk gate
        raise SystemExit(f"{len(ids)} tokens hold {n} chunks of 512, {PPL_CHUNKS} expected")
    f = out / "ppl512_wt2.txt"
    f.write_text("".join(" ".join(map(str, ids[c * 512:(c + 1) * 512].tolist())) + "\n" for c in range(n)))
    print(f"{f}: {n} chunks of 512")
    return f


def request(p: int, n: int, out: Path, src: Path = ROOT / "models/wikitext2-test.qwen25.i32") -> None:
    ids = np.fromfile(src, dtype=np.int32)
    if not 0 < p <= len(ids) or n < 1:
        raise SystemExit(f"request {p}:{n}: the token file holds {len(ids)} ids")
    out.write_text(f"G {n} " + " ".join(map(str, ids[:p].tolist())) + "\n")


def truncate(src: Path, dst: Path, keep: int = TRUNC) -> None:
    rows = [ln.split() for ln in src.read_text().splitlines() if ln.strip()]
    if any(len(r) < keep for r in rows):
        raise SystemExit(f"{src}: a window is shorter than {keep}")
    dst.write_text("".join(" ".join(r[-keep:]) + "\n" for r in rows))


def cap(n: int, out: Path) -> None:
    sys.path.insert(0, str(ROOT / "research/n5/results/g208/q0a"))
    import make_items  # Q0a's maker, pointed at OUT_DIR (one implementation of the window rule)
    make_items.OUT = out
    sys.argv = ["make_items.py", str(n), "16"]
    make_items.main()
    for c in ("wt2", "src"):
        truncate(out / f"items_{c}_{n}.txt", out / f"items_{c}_{n}_last{TRUNC}.txt")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["ppl512"] and len(a) == 2:
        Path(a[1]).mkdir(parents=True, exist_ok=True)
        ppl512(Path(a[1]))
    elif a[:1] == ["req"] and len(a) == 4:
        request(int(a[1]), int(a[2]), Path(a[3]))
    elif a[:1] == ["cap"] and len(a) == 3:
        Path(a[2]).mkdir(parents=True, exist_ok=True)
        cap(int(a[1]), Path(a[2]))
    else:
        raise SystemExit(__doc__)
