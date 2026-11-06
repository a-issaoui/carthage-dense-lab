#!/usr/bin/env python3
"""N5 E53: the release gate's sanitizer case for the C ABI (libcarthage_dense.so), the paths carthage-native llscore
never runs: a plain stream, prefix reuse at align 64 and warm (EC1 / H03), lookup + a draft model (G157c, passes of <= 8
rows: CUDA graphs) and a 9-row verify pass (eager). Every speculative stream must equal the plain one.

  compute-sanitizer --tool=T python3 tools/capi_sanitize_case.py MODEL IDS.txt N

IDS.txt: whitespace-separated token ids (at least N); the release gate passes its long window and sizes N per tool
(tools/release_gate.py sanitize). CARTHAGE_DENSE_LIB selects the library under test. Exits 1 on a token difference."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GEN = 24  # tokens per stream: several verify passes at K <= 8


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        sys.exit(__doc__)
    from runtime.native_dense import RECOMMENDED_DRAFT_K, RECOMMENDED_LOOKUP, RECOMMENDED_LOOKUP_NGRAM, NativeDense
    model, n = argv[0], int(argv[2])
    ids = [int(t) for t in Path(argv[1]).read_text().split() if t.lstrip("-").isdigit()][:n]
    if len(ids) < n or n <= 2 * GEN:
        sys.exit(f"{argv[1]}: need {n} > {2 * GEN} token ids, found {len(ids)}")
    head = ids[:n - 2 * GEN]
    e = NativeDense(model, max_len=n + GEN + 8)
    bad = []
    try:
        def gen(p, m, **kw):
            out: list[int] = []
            e.stream(p, m, (), on_token=lambda t: out.append(t) or True, **kw)
            return out
        plain = gen(head, GEN)
        e.set_reuse(64)  # the second request reuses the first's prefix; warm re-prefills a prompt ahead of a request
        try:
            gen(ids[:n - GEN], 8)
            e.warm(ids)
            if gen(head, GEN) != plain:
                bad.append("reuse")
        finally:
            e.set_reuse(0)
        e.set_draft(model, RECOMMENDED_DRAFT_K)
        e.set_lookup(RECOMMENDED_LOOKUP, RECOMMENDED_LOOKUP_NGRAM)
        try:
            if gen(head, GEN) != plain:
                bad.append("lookup+draft")
        finally:
            e.set_lookup(0)
            e.set_draft(None, 0)
        if gen(head, GEN, lookup=8, prediction=plain) != plain:  # 9 rows per pass: eager
            bad.append("nine_rows")
        stats = e.verify_stats()
    finally:
        e.close()
    print(json.dumps({"n": n, "differing": bad, **stats}))
    return 1 if bad or stats["max_verify_rows"] != 9 or not stats["eager_verify_passes"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
