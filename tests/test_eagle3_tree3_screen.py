import torch

from research.mtp.eagle3_tree3_screen import accepted_prefix, summarize, topk_hit


def test_accepted_prefix_stops_at_first_mismatch():
    labels = torch.tensor([[1, 2, 3], [1, 2, 3], [1, 2, 3], [1, 2, 3]])
    predictions = torch.tensor([[1, 2, 3], [1, 9, 3], [9, 2, 3], [1, 2, 9]])
    assert accepted_prefix(labels, predictions).tolist() == [3, 1, 0, 2]


def test_summarize_counts_and_zero_cost_rate():
    result = summarize(torch.tensor([0, 1, 1, 3]), nodes=3, verify_ms=4.0)
    assert result["accepted_draft_prefix_histogram"] == [1, 2, 0, 1]
    assert result["accepted_drafts_mean"] == 1.25
    assert result["emitted_tokens_per_pass"] == 2.25
    assert result["tok_s_zero_draft_cost_ceiling"] == 562.5


def test_topk_hit_does_not_consume_candidates_beyond_budget():
    labels = torch.tensor([4, 7])
    predictions = torch.tensor([[1, 2, 3, 4], [7, 6, 5, 4]])
    assert topk_hit(labels, predictions, 3).tolist() == [0, 1]
    assert topk_hit(labels, predictions, 4).tolist() == [1, 1]
