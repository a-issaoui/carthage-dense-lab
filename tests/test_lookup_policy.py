"""N5 A8: the recommended lookup policy keeps every verify pass inside the dense CUDA graphs (M = K + 1 <= GRAPH_MAX_ROWS)
and is the Python layer's per-request default. CPU only: reads the engine's constant from its source."""
import re
import sys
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


def test_the_recommended_draft_k_fits_the_graphs():
    """N5 G157c: a draft-model pass verifies the current token + K drafts (tests/test_verify_stats.py observes it)."""
    assert 0 < native_dense.RECOMMENDED_DRAFT_K and native_dense.RECOMMENDED_DRAFT_K + 1 <= graph_max_rows()


def test_the_per_request_default_is_the_recommended_ngram():
    assert native_dense.RECOMMENDED_LOOKUP_NGRAM == 0
    src = (ROOT / "runtime/native_dense.py").read_text()
    assert "self._lookup, self._lookup_ngram = 0, 0" in src  # stream(lookup=K) without set_lookup uses ngram 0
    assert re.search(r"def set_lookup\(self, k: int, ngram: int = 0\)", src)


def test_the_cpp_server_recommends_the_policy():
    """Codex q32 #3: every entry point names the one policy, the C++ server included."""
    src = (ROOT / "native/server_main.cpp").read_text()
    assert "--lookup -16" not in src and "--lookup -7 --lookup-ngram 0" in src


def test_the_server_policy_table_is_recorded_and_fits_the_graphs():
    """N5 G163: tools/hardware_profiles/spec_policy.json (carthage-server --spec-policy). Every entry names its GPU, the
    model and draft by their current header identity, an existing evidence file, and keeps every pass in the graphs
    (lookup drafts |k| or the draft model K per pass, plus the current token)."""
    import json
    from tools.serve_plan import header_identity
    v = json.loads((ROOT / "tools/hardware_profiles/spec_policy.json").read_text())
    assert v["format"] == "carthage-spec-policy/1" and v["policies"]
    for e in v["policies"]:
        assert e["gpu"]["name"] and re.fullmatch(r"\d+\.\d+", e["gpu"]["cc"]), e
        files = [(e["model"]["name"], e["model"])] + ([(e["draft"]["file"], e["draft"])] if e["draft"] else [])
        for name, rec in files:
            have = header_identity(str(ROOT / "models/cbin" / name))
            assert (have["bytes"], have["header_fnv1a64"]) == (rec["bytes"], rec["header_fnv1a64"]), name
        evidence = re.search(r"research/\S+\.json", e["evidence"])
        assert evidence and (ROOT / evidence.group(0)).is_file(), e["evidence"]
        k = max(abs(e["lookup"]["k"]), e["draft"]["k"] if e["draft"] else 0)
        assert 0 < k and k + 1 <= graph_max_rows(), e
