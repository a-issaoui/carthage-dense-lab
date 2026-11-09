"""Tier 1 byte-identity for a DT1 kernel change: every release-gate check that runs DT1 (the shipped Qwen2.5 rows
around each switch; the 0.6B long tfscore under rec_fp16 / rec_kv8v), reference binary vs candidate."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, "tools")
import release_gate as rg
ref, cand = Path(sys.argv[1]), Path(sys.argv[2])
def run_all(exe, tmp):
    res = {}
    run = rg._runner(exe, res)
    rg.shipped_checks(run, tmp, {}, rg.switches(cand))
    for c in rg.LONG_CONFIGS:
        for corpus in ("wt2", "src"):
            lines = "".join((rg.LONG / f"items_{corpus}.txt").read_text().splitlines(keepends=True)[:2])
            run(f"tfscore/{c}/{corpus}", ["tfscore", str(rg.MODEL), str(4096 - 512), str(4096 + 8)],
                rg.clean_env(rg.CONFIGS[c], 4104), stdin=lines)
    return res
with tempfile.TemporaryDirectory() as t:
    a = Path(t) / "a"; b = Path(t) / "b"; a.mkdir(); b.mkdir()
    ra, rb = run_all(ref, a), run_all(cand, b)
diff = sorted(k for k in ra if ra[k] != rb.get(k))
print(f"checks {len(ra)} differing {diff}")
sys.exit(1 if diff else 0)
