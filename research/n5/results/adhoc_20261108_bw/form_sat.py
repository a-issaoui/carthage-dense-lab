import sys, statistics as st
import numpy as np
sys.path.insert(0, "tools")
from carthage_cost import data, fit, terms
def sat(f, p):  # d19kb with the fixed cost saturating in the launch's bytes (a small launch overlaps its ramp)
    t0, bw, bsm, dr, bh = p
    bsm_b = bsm * f["bits"] / 4
    imb = np.ceil(f["ngroups"] / f["ks"]) * f["ks"] / f["ngroups"]
    sm = np.minimum(f["grid"], f["sms"]) * bsm_b / imb
    mb = f["b"] / 1e6
    return t0 * mb / (mb + bh) + f["b"] / (np.minimum(bw, sm) * 1e3) + dr * imb * (f["b"] / f["grid"]) / (bsm_b * 1e3)
def sat2(f, p):
    t0, bw, bh = p
    mb = f["b"] / 1e6
    return t0 * mb / (mb + bh) + f["b"] / (bw * 1e3)
terms.GEMV["sat"] = (sat, (3.3, 184.0, 25.0, 0.15, 0.3))
terms.GEMV["sat2"] = (sat2, (3.3, 184.0, 0.3))
caps = [data.rows(c) for c in data.captures()]
m1 = [c for c in caps if c["rows_m"] == 1]
for form in sys.argv[1:]:
    print(form, "in-sample fit", [round(v, 3) for v in fit.fit_gemv(m1, form)], flush=True)
    for hold in ("shape", "cbin"):
        rep = fit.validate(caps, hold, form)
        errs = [abs(r["token_error"]) for r in rep["captures"].values()]
        cls = [abs(c["error"]) for r in rep["captures"].values() for c in r["classes"].values()]
        w = max(rep["captures"].items(), key=lambda kv: abs(kv[1]["token_error"]))
        print(f"{form:6s} {hold:5s} worst {max(errs):.2%} ({w[0]}) mean {st.mean(errs):.2%} classes<=4% {sum(e<=0.04 for e in cls)}/{len(cls)}", flush=True)
