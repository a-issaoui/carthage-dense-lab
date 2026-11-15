"""Queue z's read-out: two E2E rows and a reference row, turn for turn (N5 G384, G378 e).

Usage: qz_compare.py A.json B.json REF.json. Exit 0 when A equals B on every task.
"""
import json
import sys

# text is a cut snippet; text_sha256 covers the whole answer (absent from rows before queue z: None on both sides)
KEYS = ("text", "text_sha256", "tool_uses", "prompt_tokens", "output_tokens", "stop_reason")


def tasks(path: str) -> dict[str, list[dict]]:
    return {t["name"]: t["turns"] for t in json.load(open(path))["tasks"]}


def first_diff(x: list[dict], y: list[dict], legacy: bool = False) -> str:
    """'' when the turns are equal, else where they part. legacy: one side may predate the digest."""
    for i, (p, q) in enumerate(zip(x, y, strict=False)):
        if p.get("request", {}).get("tool_results") != q.get("request", {}).get("tool_results"):
            return f"turn {i} tool_results"
        for k in KEYS:
            if k == "text_sha256" and None in (p.get(k), q.get(k)):
                if legacy:
                    continue
                return f"turn {i} text_sha256 missing"
            if p.get(k) != q.get(k):
                return f"turn {i} {k}"
    return "" if len(x) == len(y) else f"{len(x)} turns against {len(y)}"


def cost(turns: list[dict]) -> tuple[float, float, int]:
    """Request wall seconds, decode seconds and output tokens of a task's turns."""
    out = sum(t["output_tokens"] for t in turns)
    return sum(t["wall_s"] for t in turns), sum(t["output_tokens"] / t["decode_tok_s"] for t in turns), out


def compare(name: str, x: dict[str, list[dict]], y: dict[str, list[dict]], legacy: bool = False) -> bool:
    diffs = {n: first_diff(x[n], y[n], legacy) for n in x if n in y}
    same = [n for n, d in diffs.items() if not d]
    wx, dx, ox = (sum(v) for v in zip(*(cost(x[n]) for n in same), strict=True)) if same else (0, 0, 0)
    wy, dy, _ = (sum(v) for v in zip(*(cost(y[n]) for n in same), strict=True)) if same else (0, 0, 0)
    print(f"== {name}: {len(same)} of {len(diffs)} tasks equal turn for turn;",
          "differing:", {n: d for n, d in diffs.items() if d} or "none")
    if same and wy and dy:
        print(f"   on the equal tasks ({ox} output tokens): request wall {wx:.1f} s against {wy:.1f} s "
              f"({100 * (wx / wy - 1):+.2f}%), decode {1000 * dx / ox:.2f} ms/token against {1000 * dy / ox:.2f} "
              f"({100 * (dx / dy - 1):+.2f}%) [measured]")
    return len(same) == len(diffs) == len(x) == len(y)


def main() -> int:
    a, b, ref = (tasks(p) for p in sys.argv[1:4])
    ok = compare("row a against row b", a, b)
    compare("row a against the reference", a, ref, legacy=True)
    compare("row b against the reference", b, ref, legacy=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
