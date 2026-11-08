import sys, statistics as st
import numpy as np
sys.path.insert(0, "tools")
from carthage_cost import data, fit, terms
_feat = terms.gemv_features
def feat(cap, l):
    return _feat(cap, l) | {"slots": cap["sms"] * l["bps"]}
terms.gemv_features = feat
def wave(f, p):  # d19kb with the drain priced at the block's shared-bandwidth duration
    t0, bw, bsm, dr = p
    bsm_b = bsm * f["bits"] / 4
    imb = np.ceil(f["ngroups"] / f["ks"]) * f["ks"] / f["ngroups"]
    sm = np.minimum(f["grid"], f["sms"]) * bsm_b / imb
    rate = np.minimum(bw, sm)
    return t0 + f["b"] / (rate * 1e3) + dr * imb * (f["b"] / f["grid"]) * np.minimum(f["grid"], f["slots"]) / (rate * 1e3)
def both(f, p):
    t0, bw, bsm, dr, dw = p
    return terms.gemv_d19kb(f, (t0, bw, bsm, dr)) + wave(f, (0.0, bw, bsm, dw)) - 0.0
terms.GEMV["wave"] = (wave, (2.6, 185.0, 15.0, 0.05))
terms.GEMV["both"] = (both, (2.6, 185.0, 15.0, 0.5, 0.05))
caps = [data.rows(c) for c in data.captures()]
for form in sys.argv[1:]:
    for hold in ("shape", "cbin"):
        rep = fit.validate(caps, hold, form)
        errs = [abs(r["token_error"]) for r in rep["captures"].values()]
        cls = [abs(c["error"]) for r in rep["captures"].values() for c in r["classes"].values()]
        print(f"{form:6s} {hold:5s} worst {max(errs):.2%} mean {st.mean(errs):.2%} classes<=4% {sum(e<=0.04 for e in cls)}/{len(cls)}", flush=True)
m1 = [c for c in caps if c["rows_m"] == 1]
for form in sys.argv[1:]:
    print(form, [round(v, 3) for v in fit.fit_gemv(m1, form)])
