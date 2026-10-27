import json
from pathlib import Path

import pytest
import torch

from research.mtp.eagle3_chain_screen import assert_document_disjoint, build_samples, candidate_vocabulary


ROOT = Path(__file__).resolve().parents[1]


def test_sample_alignment() -> None:
    # Feature value identifies [token row, depth]; final depth is depth 2.
    features = torch.zeros(1, 10, 3, 2, dtype=torch.float16)
    for row in range(10):
        for depth in range(3):
            features[0, row, depth] = row * 10 + depth
    tokens = torch.arange(11).reshape(1, 11)
    context, inputs, labels, future = build_samples(features, tokens, start_row=2, drafts=2)
    assert len(context) == 6
    assert inputs[0].tolist() == [3, 4]
    assert labels[0].tolist() == [4, 5]
    assert context[0, :, 0].tolist() == [20, 21, 22]
    assert future[0, :, 0].tolist() == [32, 42]


def test_candidate_vocabulary_contains_all_calibration_tokens() -> None:
    inputs = torch.tensor([[9, 9], [7, 9]])
    labels = torch.tensor([[5, 7], [5, 9]])
    selected = candidate_vocabulary(inputs, labels, size=6, vocab=12)
    assert selected[:3].tolist() == [9, 5, 7]
    assert {5, 7, 9}.issubset(set(selected.tolist()))


def test_document_disjoint_uses_underlying_corpus_not_item_file() -> None:
    calibration = [(Path("calibration"), {"_source_text_sha256": "corpus", "document_ids": [1, 2]})]
    evaluations = {"heldout": (Path("heldout"), {"_source_text_sha256": "corpus", "document_ids": [3, 4]})}
    assert_document_disjoint(calibration, evaluations)
    evaluations["heldout"][1]["document_ids"] = [2, 4]
    with pytest.raises(RuntimeError, match="document overlap"):
        assert_document_disjoint(calibration, evaluations)


def test_saved_per_document_acceptance_reaggregates_exactly() -> None:
    path = ROOT / "research/mtp/eagle3/results/chain_docs80_v32k_w512_e5_per_document.json"
    report = json.loads(path.read_text())
    assert report["schema"] == "carthage.eagle3_style_chain_per_document.v1"
    for domain in report["results"].values():
        histogram = [0, 0, 0, 0]
        examples = 0
        for document in domain["documents"]:
            assert sum(document["histogram"]) == document["examples"]
            emitted = 1 + sum(i * count for i, count in enumerate(document["histogram"])) / document["examples"]
            assert emitted == pytest.approx(document["emitted_tokens_per_pass"])
            histogram = [left + right for left, right in zip(histogram, document["histogram"], strict=True)]
            examples += document["examples"]
        pooled = 1 + sum(i * count for i, count in enumerate(histogram)) / examples
        assert pooled == pytest.approx(domain["pooled_emitted_tokens_per_pass"])
