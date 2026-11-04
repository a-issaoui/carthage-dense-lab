"""ROADMAP A0: docs/ARCHITECTURES.md / reports/architectures.json are what tools/arch_inventory.py generates at the
pinned revisions, and every dense type listed as refused is refused by the converter's config resolution (CPU only)."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import arch_inventory as A  # noqa: E402

INV = json.loads((ROOT / "reports/architectures.json").read_text())


def test_the_committed_inventory_is_the_generated_one():
    import transformers
    assert transformers.__version__ == A.PIN["transformers"], "transformers moved: regenerate at a new pin, reviewed"
    assert A.llama_revision() == A.PIN["llama.cpp"], "third_party/llama.cpp is not at the pinned commit"
    assert json.loads(json.dumps(A.build(), sort_keys=True)) == INV
    assert (ROOT / "docs/ARCHITECTURES.md").read_text() == A.render(INV) + "\n"


def test_every_listed_refusal_is_refused_at_load_by_discovery(tmp_path):
    from transformers import CONFIG_MAPPING

    from ir.discover import DiscoveryError
    from runtime.engine import ModelConfig
    refused = [k for k, r in INV["hf"].items() if r["carthage"].startswith("refused")]
    assert len(refused) > 40
    unbuildable = set()
    for mt in refused:
        try:
            cfg = CONFIG_MAPPING[mt]().to_dict()
        except Exception:  # noqa: BLE001 - recorded and compared with the inventory's own evidence below
            unbuildable.add(mt)
            continue
        d = tmp_path / mt
        d.mkdir()
        cls = INV["hf"][mt]["class"]
        (d / "config.json").write_text(json.dumps(dict(cfg, model_type=mt, architectures=[cls])))
        want = ("multimodal wrapper config" if "text_config" in cfg else
                re.escape(f"0 convention entries match architecture '{cls}' / model_type '{mt}'"))
        with pytest.raises(DiscoveryError, match=want):
            ModelConfig.resolve(str(d))
    # exactly the types whose default configuration the inventory itself could not build (and classified by review)
    assert unbuildable == {k for k in refused if "not constructible" in " ".join(A.hf_registry()[1][k]["evidence"])}


def test_certified_types_are_classified_and_none_is_an_encoder_or_multimodal():
    certified = {k for k, r in INV["hf"].items() if r["carthage"] == "certified"}
    assert {"qwen2", "qwen3", "llama", "mistral", "gemma2", "gemma3_text", "phi3", "granite", "olmo2"} <= certified
    assert all(INV["hf"][k]["disposition"] in ("dense", "moe", "recurrent") for k in certified)


def test_check_reports_exactly_the_unclassified_entries(capsys, monkeypatch):
    monkeypatch.setattr(A, "build", lambda: dict(INV, transformers_found=A.PIN["transformers"]))
    monkeypatch.setattr(sys, "argv", ["arch_inventory.py", "--check"])
    with pytest.raises(SystemExit) as e:
        A.main()
    out = capsys.readouterr().out.split()
    want = sorted(f"{s}:{k}" for s in ("hf", "llama") for k, r in INV[s].items() if r["disposition"] == "UNCLASSIFIED")
    assert sorted(out) == want and e.value.code == (1 if want else 0)


def test_llama_cpp_evidence_comes_from_each_architectures_own_definition():
    assert INV["llama"]["qwen3"]["file"].endswith("models/qwen3.cpp")
    assert INV["llama"]["qwen3moe"]["expert_tensors"] and not INV["llama"]["qwen3"]["expert_tensors"]
    assert "only the dense variant is in scope" in INV["llama"]["llama"]["reason"]  # llama.cpp's llama loads Mixtral too


def test_the_native_column_is_the_engines_allowlist():
    """N5 E13: "ir-path" says nothing about the C++ runtime; the Native column is native/engine_load.cu's allowlist, and
    the committed inventory must match it (regenerate with tools/arch_inventory.py when the allowlist changes)."""
    native = A.native_types()
    assert {"qwen2", "qwen3", "llama", "gpt_neox", "stablelm"} <= native
    stale = sorted(k for k, r in INV["hf"].items() if r.get("native") != (k in native))
    assert not stale, f"reports/architectures.json's native flags are stale for {stale}"
    md = (Path(A.OUT_MD)).read_text()
    assert "| `gpt_neox` | GPTNeoXForCausalLM | dense | ir-path | yes |" in md
