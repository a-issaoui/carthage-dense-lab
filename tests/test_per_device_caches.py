"""G192: the GEMV dispatch keeps no device fact frozen from the first CUDA device used (CPU only, a source guard: this
host has one GPU, so a two-device run cannot be tested here). Device facts (SM count, occupancies) are cached per device."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / "kernels/carthage_qlinear.cu", ROOT / "kernels/carthage_qlinear_hb.cu"]


def test_no_function_static_sm_count():
    for f in FILES:
        bad = re.findall(r"static\s+(?:const\s+)?int\s+sms\s*=", f.read_text())
        assert not bad, f"{f.name}: a function-static SM count is the first device's (G192)"


def test_no_function_static_occupancy_in_the_pf_rule():
    src = FILES[0].read_text()
    body = src[src.index("static int gemv_pf_depth(int grid, int sms) {"):src.index("// G191: gemv_pf_depth's rule")]
    assert not re.search(r"static\s+const\s+int\s+(plain|pf\[)", body), "gemv_pf_depth caches occupancy per process"
