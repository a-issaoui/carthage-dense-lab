"""G221 queue 61 verdict by its frozen rule (research/n5/gpu_queue61.sh header): exact on both sets AND, per set, the K3
tok/s ratio 32k / off has a 95% Welch-t lower bound > 1.0 (3 + 3 runs; the ratio's CI is the difference's CI divided by
the off mean, as queue 56's K3 check).
  python3 research/n5/results/g221/q61_verdict.py research/n5/results/q61"""
import math
import re
import sys
from pathlib import Path

from scipy import stats


def k3(path: Path) -> float:
    m = re.search(r"^K=3: ([0-9.]+) tok/s", path.read_text(), re.M)
    if not m:
        raise SystemExit(f"{path}: no K=3 row")
    return float(m.group(1))


def welch(a: list, b: list) -> tuple:
    """(mean(b) / mean(a), 95% CI of that ratio) from the Welch-t CI of mean(b) - mean(a)."""
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a) / (len(a) - 1)
    vb = sum((x - mb) ** 2 for x in b) / (len(b) - 1)
    se = math.sqrt(va / len(a) + vb / len(b))
    df = se ** 4 / ((va / len(a)) ** 2 / (len(a) - 1) + (vb / len(b)) ** 2 / (len(b) - 1)) if se else float("inf")
    h = stats.t.ppf(0.975, df) * se if se else 0.0
    return mb / ma, ((mb - ma - h) / ma + 1, (mb - ma + h) / ma + 1)


def main(d: str) -> None:
    r = Path(d)
    exact = all("PASS: speculative output == plain" in (r / f"specplain_{s}.log").read_text() for s in ("bench", "gsm"))
    ok = exact
    print(f"exact on both sets: {exact}")
    for s in ("bench", "gsm"):
        off = [k3(r / f"bench_{s}_n0_{i}.log") for i in (1, 2, 3)]
        on = [k3(r / f"bench_{s}_n32768_{i}.log") for i in (1, 2, 3)]
        ratio, (lo, hi) = welch(off, on)
        ok &= lo > 1.0
        print(f"{s}: off {off} on {on} | 32k / off {ratio:.4f} [{lo:.4f}, {hi:.4f}] -> {'pass' if lo > 1.0 else 'fail'}")
    print("G221 at N 32768:", "ACCEPTED" if ok else "REJECTED (closes with the feature off)")


if __name__ == "__main__":
    main(sys.argv[1])
