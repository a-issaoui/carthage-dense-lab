"""N5 A8: the recommended lookup policy keeps every verify pass inside the dense CUDA graphs (M = K + 1 <= GRAPH_MAX_ROWS)
and is the Python layer's per-request default. CPU only: reads the engine's constant from its source."""
import re
import sys

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime import native_dense  # noqa: E402


def graph_max_rows() -> int:
    m = re.search(r"GRAPH_MAX_ROWS\s*=\s*(\d+)", (ROOT / "native/engine_internal.h").read_text())
    assert m, "GRAPH_MAX_ROWS not found in native/engine_internal.h"
    return int(m.group(1))


def test_the_recommended_policy_fits_the_graphs():
    """The adaptive policy drafts at most |K| tokens; with the current token a pass has |K| + 1 rows."""
    assert native_dense.RECOMMENDED_LOOKUP < 0  # adaptive
    assert abs(native_dense.RECOMMENDED_LOOKUP) + 1 <= graph_max_rows()


def test_the_per_request_default_is_the_recommended_ngram():
    assert native_dense.RECOMMENDED_LOOKUP_NGRAM == 0
    src = (ROOT / "runtime/native_dense.py").read_text()
    assert "self._lookup, self._lookup_ngram = 0, 0" in src  # stream(lookup=K) without set_lookup uses ngram 0
    assert re.search(r"def set_lookup\(self, k: int, ngram: int = 0\)", src)


@pytest.mark.xfail(strict=True, reason="FIXES A8: the C++ server's comment still recommends --lookup -16 (17-row passes); "
                   "the fix rides with the next engine change. When it lands this test passes and strict=True fails the "
                   "suite until the marker is removed, so the deferral cannot be forgotten.")
def test_the_cpp_server_recommends_the_policy():
    """Codex q32 #3: every entry point names the one policy, the C++ server included."""
    src = (ROOT / "native/server_main.cpp").read_text()
    assert "--lookup -16" not in src and "--lookup -7 --lookup-ngram 0" in src
