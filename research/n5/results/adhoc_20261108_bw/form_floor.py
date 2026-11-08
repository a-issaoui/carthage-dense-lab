import sys, statistics as st
import numpy as np
sys.path.insert(0, "tools")
from carthage_cost import data, fit, terms
def floor(f, p):  # a launch floor, a ramp the launch pays as its bytes fill the DRAM pipe, then the bandwidth
    tf, tau, bw, bh = p
    mb = f["b"] / 1e6
    return tf + tau * mb / (mb + bh) + f["b"] / (bw * 1e3)
def floorkb(f, p):  # the same with d19kb's SM-bound rate and drain (W8 / small grids)
    tf, tau, bw, bh, bsm, dr = p
    bsm_b = bsm * f["bits"] / 4
    imb = np.ceil(f["ngroups"] / f["ks"]) * f["ks"] / f["ngroups"]
    sm = np.minimum(f["grid"], f["sms"]) * bsm_b / imb
    mb = f["b"] / 1e6
    return tf + tau * mb / (mb + bh) + f["b"] / (np.minimum(bw, sm) * 1e3) + dr * imb * (f["b"] / f["grid"]) / (bsm_b * 1e3)
terms.GEMV["floor"] = (floor, (2.5, 1.0, 184.0, 0.3))
terms.GEMV["floorkb"] = (floorkb, (2.5, 1.0, 184.0, 0.3, 25.0, 0.13))
caps = [data.rows(c) for c in data.captures()]
m1 = [c for c in caps if c["rows_m"] == 1]
for form in sys.argv[1:]:
    print(form, "in-sample fit", [round(v, 3) for v in fit.fit_gemv(m1, form)], flush=True)
    for hold in ("shape", "cbin"):
        rep = fit.validate(caps, hold, form)
        errs = [abs(r["token_error"]) for r in rep["captures"].values()]
        cls = [abs(c["error"]) for r in rep["captures"].values() for c in r["classes"].values()]
        w = max(rep["captures"].items(), key=lambda kv: abs(kv[1]["token_error"]))
        print(f"{form:7s} {hold:5s} worst {max(errs):.2%} ({w[0]}) mean {st.mean(errs):.2%} classes<=4% {sum(e<=0.04 for e in cls)}/{len(cls)}", flush=True)
