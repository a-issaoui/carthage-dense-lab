import argparse

import pytest

from tools.analyze_ncu_pc_samples import Region, classify, parse_region


def test_parse_region_and_classify():
    region = parse_region("store:1114-1114")
    assert region == Region("store", 1114, 1114)
    assert classify("/repo/kernels/carthage_qlinear.cu", 1114,
                    "kernels/carthage_qlinear.cu", [region], "loop") == "store"
    assert classify("/cuda/cuda_fp16.hpp", 778,
                    "kernels/carthage_qlinear.cu", [region], "loop") == "loop"


@pytest.mark.parametrize("value", ["", "x", "x:2", "x:3-2", ":1-2", "x:0-2"])
def test_reject_invalid_region(value):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_region(value)
