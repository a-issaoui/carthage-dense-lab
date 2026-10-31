"""Codex r1 on a6dfc58 (prediction): P1 #1 clear the pending prediction before validating a replacement; #2 handle
n == 0 explicitly. Applied after the step 0 chain (editing native/capi_dense.cpp mid-chain would fail the source-stamp
check of every remaining Carthage run)."""
from pathlib import Path

p = Path(__file__).resolve().parents[3] / "native/capi_dense.cpp"
s = p.read_text()
old = '''        Dense& d = *(Dense*)e;
        if (n > d.eng.max_len()) throw std::invalid_argument("prediction longer than max_len");
        const int V = d.eng.config().vocab;
        for (int i = 0; i < n; ++i)
            if (ids[i] < 0 || ids[i] >= V) throw std::invalid_argument("prediction token out of range");
        d.pred.assign(ids, ids + n);
        return 0;'''
new = '''        Dense& d = *(Dense*)e;
        d.pred.clear();  // a rejected replacement must not leave an earlier prediction in place (Codex r1 #1)
        if (n == 0) return 0;
        if (n > d.eng.max_len()) throw std::invalid_argument("prediction longer than max_len");
        const int V = d.eng.config().vocab;
        for (int i = 0; i < n; ++i)
            if (ids[i] < 0 || ids[i] >= V) throw std::invalid_argument("prediction token out of range");
        d.pred.assign(ids, ids + n);
        return 0;'''
assert s.count(old) == 1
p.write_text(s.replace(old, new))
print("applied")
