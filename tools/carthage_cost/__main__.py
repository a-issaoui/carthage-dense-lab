import argparse
import json
import statistics as st
import sys

from carthage_cost import data, fit


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="carthage_cost")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="each one-row capture predicted from the others")
    v.add_argument("--hold", choices=("cbin", "shape"), default="shape")
    v.add_argument("--form", choices=("d19", "d19kb"), default="d19kb")
    v.add_argument("--out", help="write the report as JSON")
    a = ap.parse_args(argv)
    rep = fit.validate([data.rows(c) for c in data.captures()], a.hold, a.form)
    worst = 0.0
    cls = []
    for name, r in rep["captures"].items():
        worst = max(worst, abs(r["token_error"]))
        g = [(k, c) for k, c in r["classes"].items() if c["level"] == "gemv"]
        cls += [abs(c["error"]) for _, c in r["classes"].items()]
        print(f"{name:32s} token {r['token_us']:8.1f} us  pred {r['token_pred_us'] + r['unpredicted_us']:8.1f}  {r['token_error']:+6.2%}  "
              f"coverage {r['coverage']:.1%}  GEMV classes worst "
              f"{max((abs(c['error']) for _, c in g), default=0):.1%}")
    print(f"form {a.form}, hold {a.hold}: worst token {worst:.2%}; launch classes |error| median {st.median(cls):.1%}, "
          f"<= 4%: {sum(e <= 0.04 for e in cls)} / {len(cls)}; out of scope (M > 1): {len(rep['out_of_scope'])}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rep, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
