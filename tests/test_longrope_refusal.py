"""ROADMAP Track A (lesson of 2026-10-28): LongRoPE in transformers switches between short and long factors by
sequence length; one stored table can only be exact within the original context, so conversion beyond it is
refused, and within it the frequencies equal transformers' own short-factor computation (CPU only)."""
import math

import pytest
import torch

from runtime.engine import rope_frequencies

HEAD = 8


def phi3_like():
    c = {"max_position_embeddings": 131072, "original_max_position_embeddings": 4096, "hidden_size": 32,
         "num_attention_heads": 4, "rope_theta": 10000.0,
         "rope_scaling": {"type": "longrope", "short_factor": [1.0, 1.1, 1.3, 1.7],
                          "long_factor": [2.0, 4.0, 8.0, 16.0]}}
    return c, c["rope_scaling"]


def test_longrope_is_refused_from_one_position_beyond_the_original_context():
    c, sc = phi3_like()
    rope_frequencies(c, HEAD, 10000.0, sc, 4096, "cpu")  # exactly the original context: accepted
    with pytest.raises(ValueError, match="longrope beyond the original context"):
        rope_frequencies(c, HEAD, 10000.0, sc, 4097, "cpu")


def test_the_original_length_resolves_as_transformers_and_conflicts_are_refused():
    c, sc = phi3_like()
    del c["original_max_position_embeddings"]  # transformers then uses max_position_embeddings and the scaling factor
    with pytest.raises(ValueError, match="no factor"):
        rope_frequencies(c, HEAD, 10000.0, sc, 4096, "cpu")
    c3, sc3 = phi3_like()
    c3["original_max_position_embeddings"] = None  # present but null: transformers branches on presence and fails
    with pytest.raises(ValueError, match="not an integer"):
        rope_frequencies(c3, HEAD, 10000.0, sc3, 4096, "cpu")
    c2, sc2 = phi3_like()
    sc2["original_max_position_embeddings"] = 2048  # transformers ignores this copy: ambiguous, refused
    with pytest.raises(ValueError, match="differs from the config"):
        rope_frequencies(c2, HEAD, 10000.0, sc2, 2048, "cpu")


def test_short_factor_frequencies_by_hand():
    c, sc = phi3_like()
    inv, att = rope_frequencies(c, HEAD, 10000.0, sc, 4096, "cpu")
    expect = 1.0 / (torch.tensor(sc["short_factor"]) * 10000.0 ** (torch.arange(0, HEAD, 2).float() / HEAD))
    assert torch.allclose(inv, expect, rtol=0, atol=0)
    assert att == pytest.approx(math.sqrt(1 + math.log(131072 / 4096) / math.log(4096)))


def test_longrope_within_the_original_context_matches_transformers_short_factors():
    from transformers import Phi3Config
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    c, sc = phi3_like()
    inv, att = rope_frequencies(c, HEAD, 10000.0, sc, 4096, "cpu")
    cfg = Phi3Config(**{k: v for k, v in c.items()})
    ref, ref_att = ROPE_INIT_FUNCTIONS["longrope"](cfg, "cpu", seq_len=4096)
    assert torch.equal(inv, ref) and att == pytest.approx(ref_att)


def test_minicpm3_follows_its_own_static_longrope():
    # MiniCPM3's remote MiniCPMLongRoPE builds one table at construction: long factors iff max_position_embeddings >
    # the original length kept inside rope_scaling; beyond max_position_embeddings it rebuilds per length (refused)
    sc = {"type": "longrope", "short_factor": [1.0, 1.1, 1.3, 1.7], "long_factor": [2.0, 4.0, 8.0, 16.0],
          "original_max_position_embeddings": 1024}
    base = 10000.0 ** (torch.arange(0, HEAD, 2).float() / HEAD)
    for max_pos, fac in ((1024, "short_factor"), (4096, "long_factor")):
        c = {"model_type": "minicpm3", "max_position_embeddings": max_pos, "rope_scaling": sc}
        for max_len in (512, max_pos):
            inv, att = rope_frequencies(c, HEAD, 10000.0, sc, max_len, "cpu")
            assert torch.equal(inv, 1.0 / (torch.tensor(sc[fac]) * base))
            assert att == pytest.approx(math.sqrt(1 + math.log(max_pos / 1024) / math.log(1024)))
        with pytest.raises(ValueError, match="beyond max_position_embeddings"):
            rope_frequencies(c, HEAD, 10000.0, sc, max_pos + 1, "cpu")
