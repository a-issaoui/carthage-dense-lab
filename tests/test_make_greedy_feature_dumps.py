import json

import numpy as np

import pytest

from tools.make_greedy_feature_dumps import parse_indices, parse_items, parse_w1, validate_dump


def test_parse_items_and_indices(tmp_path) -> None:
    items = tmp_path / "items.llscore"
    items.write_text("1 2 | 3 4\n5 | 6 7\n")
    assert parse_items(items) == [[1, 2, 3, 4], [5, 6, 7]]
    assert parse_indices(None, 0, 2, 2) == [0, 1]
    assert parse_indices("1,0", 99, 99, 2) == [1, 0]


@pytest.mark.parametrize("raw", ["", "1,1", "-1", "2"])
def test_bad_indices_rejected(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_indices(raw or None, -1 if not raw else 0, 0 if not raw else 1, 2)


def test_parse_w1_ignores_runtime_noise_and_orders_prompts() -> None:
    record1 = {"rep": 0, "prompt": 1, "t": [0.1, 0.2], "tok": [7, 8]}
    record0 = {"rep": 0, "prompt": 0, "t": [0.1, 0.2], "tok": [5, 6]}
    text = "GPU banner\n" + json.dumps(record1) + "\nprofile note\n" + json.dumps(record0) + "\n"
    assert parse_w1(text, 2, 2) == [[5, 6], [7, 8]]


def test_parse_w1_rejects_missing_or_wrong_length() -> None:
    with pytest.raises(ValueError):
        parse_w1(json.dumps({"rep": 0, "prompt": 0, "tok": [1]}), 1, 2)


def test_validate_dump_checks_exact_layout_and_finiteness(tmp_path) -> None:
    dump = tmp_path / "features.bin"
    values = np.arange(2 * 3 * 4, dtype=np.float16)
    dump.write_bytes(values.tobytes())
    result = validate_dump(dump, 2, {"hidden": 4, "layers": 2, "vocab": 99})
    assert result["bytes"] == 48
    dump.write_bytes(values[:-1].tobytes())
    with pytest.raises(ValueError, match="expected"):
        validate_dump(dump, 2, {"hidden": 4, "layers": 2, "vocab": 99})
    values[-1] = np.inf
    dump.write_bytes(values.tobytes())
    with pytest.raises(ValueError, match="non-finite"):
        validate_dump(dump, 2, {"hidden": 4, "layers": 2, "vocab": 99})
