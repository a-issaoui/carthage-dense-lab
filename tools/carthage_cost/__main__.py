import argparse
import json
import statistics as st
import sys
from pathlib import Path

from carthage_cost import data, fit


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="carthage_cost")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="each one-row capture predicted from the others")
    v.add_argument("--hold", choices=("cbin", "shape"), default="shape")
    v.add_argument("--rows", action="store_true", help="D20's M > 1 stage (held out by shape) instead of one-row decode")
    v.add_argument("--form", choices=("d19", "d19kb", "d19blk"), default="d19blk")
    v.add_argument("--out", help="write the report as JSON")
    q = sub.add_parser("predict", help="captures still to run (a spec manifest whose plans exist), from every capture")
    q.add_argument("specs", help="a manifest of specs: captures.json's fields + tokens (decodeprof --iterations)")
    q.add_argument("--form", choices=("d19", "d19kb", "d19blk"), default="d19blk")
    q.add_argument("--out", required=True, help="write the predictions as JSON")
    a = ap.parse_args(argv)
    if a.cmd == "predict":
        m1 = [r for r in (data.rows(c) for c in data.captures()) if r["rows_m"] == 1]
        rep = fit.predict_specs(fit.fit(m1, a.form), data.captures(Path(a.specs)))
        with open(a.out, "w") as f:
            json.dump(rep, f, indent=1)
        for name, r in rep["specs"].items():
            print(f"{name:32s} " + (f"token {r['token_us']:8.1f} us" if r["token_us"] else f"UNPREDICTED {r['unpredicted']}"))
        return 0 if all(r["token_us"] for r in rep["specs"].values()) else 1
    if a.rows:
        rep = fit.validate_rows([data.rows(c) for c in data.captures()], a.form)
        errs = [abs(r["token_error"]) for r in rep["captures"].values()]
        for name, r in rep["captures"].items():
            print(f"{name:32s} M {r['rows']:2d} token {r['token_us']:8.1f} us  pred {r['token_pred_us']:8.1f}  "
                  f"{r['token_error']:+6.2%}  coverage {r['coverage']:.1%}")
        print(f"form {a.form}, M > 1 stage, hold shape: mean {st.mean(errs):.2%}, worst {max(errs):.2%}")
        if a.out:
            with open(a.out, "w") as f:
                json.dump(rep, f, indent=1)
        return 0
    clock = {c["capture"]: data.sm_clock(c) for c in data.captures()}
    rep = fit.validate([data.rows(c) for c in data.captures()], a.hold, a.form)
    worst = 0.0
    cls = []
    for name, r in rep["captures"].items():
        worst = max(worst, abs(r["token_error"]))
        g = [(k, c) for k, c in r["classes"].items() if c["level"] == "gemv"]
        cls += [abs(c["error"]) for _, c in r["classes"].items()]
        print(f"{name:32s} token {r['token_us']:8.1f} us  pred {r['token_pred_us'] + r['unpredicted_us']:8.1f}  {r['token_error']:+6.2%}  "
              f"coverage {r['coverage']:.1%}  GEMV classes worst "
              f"{max((abs(c['error']) for _, c in g), default=0):.1%}  "
              + (f"SM {ck[0]:6.1f} MHz (min {ck[1]:.0f})" if (ck := clock.get(name)) else "SM clock -"))
    print(f"form {a.form}, hold {a.hold}: worst token {worst:.2%}; launch classes |error| median {st.median(cls):.1%}, "
          f"<= 4%: {sum(e <= 0.04 for e in cls)} / {len(cls)}; out of scope (M > 1): {len(rep['out_of_scope'])}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rep, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
