"""ROADMAP A1: the loader's consumption audit - a checkpoint tensor the engine never reads stops the load (naming it), a
missing one is a named error, and a tied model's stored head copy is the one deliberate exception, as in transformers.
GPU (the engine loads to CUDA): run under the measuring lock."""
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import a2_oracle as A  # noqa: E402

from runtime.engine import CarthageEngine  # noqa: E402


def fixture(tmp_path, family, edit):
    d = tmp_path / family
    A.build_fixture(family, str(d))
    f = d / "model.safetensors"
    sd = load_file(str(f))
    edit(sd)
    save_file(sd, str(f), metadata={"format": "pt"})
    return str(d)


def load(d):
    assert torch.cuda.is_available(), "needs the GPU (ROADMAP rule 8: fail, never skip)"
    return CarthageEngine(d, bits=8, group=64, max_len=128, use_cuda_graph=False)


@pytest.mark.parametrize("name", ["model.layers.0.mlp.extra_proj.weight", "model.extra_scale", "lm_head.bias"])
def test_a_tensor_the_engine_never_reads_stops_the_load(tmp_path, name):
    d = fixture(tmp_path, "llama", lambda sd: sd.__setitem__(name, torch.ones(4, 192)))
    with pytest.raises(ValueError, match=f"does not use: .*{name.replace('.', '[.]')}"):
        load(d)


def test_a_missing_tensor_is_a_named_error(tmp_path):
    d = fixture(tmp_path, "llama", lambda sd: sd.pop("model.layers.1.input_layernorm.weight"))
    with pytest.raises(ValueError, match="'model.layers.1.input_layernorm.weight' is missing"):
        load(d)


def test_a_tied_models_stored_head_copy_is_not_read_as_in_transformers(tmp_path):
    def add_head(sd):
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"].clone()
    load(fixture(tmp_path, "qwen3", add_head))  # tied: accepted
    d = fixture(tmp_path / "u", "llama", lambda sd: sd.__setitem__("lm_head.extra.weight", torch.ones(4, 192)))
    with pytest.raises(ValueError, match="does not use"):  # untied: no such exception
        load(d)


def test_the_tied_head_exception_applies_only_to_tied_models():
    from runtime.engine import ReadTracker, unread_tensors
    w = ReadTracker({"model.embed_tokens.weight": "f", "lm_head.weight": "f",
                     "model.layers.3.self_attn.rotary_emb.inv_freq": "f", "bogus.rotary_emb.inv_freq": "f"})
    _ = w["model.embed_tokens.weight"]
    assert unread_tensors(w, tied=True) == ["bogus.rotary_emb.inv_freq"]  # only the exact per-layer buffer is exempt
    del w["bogus.rotary_emb.inv_freq"]
    assert unread_tensors(w, tied=True) == []
    assert unread_tensors(w, tied=False) == ["lm_head.weight"]  # untied: an unread head is a real omission


def test_two_stored_tensors_under_one_canonical_name_are_refused(tmp_path, monkeypatch):
    import runtime.engine as E
    monkeypatch.setattr(E, "canonical_name", lambda k: "model.norm.weight" if k.endswith("norm.weight") else k)
    d = tmp_path / "m"
    d.mkdir()
    save_file({"model.norm.weight": torch.ones(4), "backbone.norm.weight": torch.ones(4)}, str(d / "model.safetensors"))
    eng = object.__new__(E.CarthageEngine)
    eng.path = str(d)
    with pytest.raises(ValueError, match="both map to 'model.norm.weight'"):
        eng._tensors()
