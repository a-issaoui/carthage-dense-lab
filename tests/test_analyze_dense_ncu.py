import pytest

from tools.analyze_dense_ncu import canonical, modeled_time, read_profile_wall_ms, role


def test_role_accepts_ncu_and_nsys_template_spellings():
    assert role("void qgemv2_tri_kernel<4>(...) ") == "qkv_w4_v"
    assert role("void qgemv2_tri_kernel<(int)8>(...)") == "qkv_w8_v"
    assert role("void qgemv2_resnorm_quant_kernel<(bool)1, (int)0>(...)") == "residual_rotated"
    assert role("void qgemv2_pair_silu_quant_kernel<4, 2, 1>(...)") == "gate_up"
    assert role("unrelated_kernel()") is None


def test_canonical_removes_template_cast_noise():
    assert canonical("x<(int)4, (bool)1>") == "x<4,1>"


def test_modeled_time_never_slows_category_above_target():
    categories = [
        {"role": "head", "nsys_us_per_token": 100.0, "dram_throughput_pct": 95.0},
        {"role": "body", "nsys_us_per_token": 200.0, "dram_throughput_pct": 60.0},
    ]
    assert modeled_time(categories, 90.0) == pytest.approx(100.0 + 200.0 * 60.0 / 90.0)


def test_modeled_time_can_freeze_selected_roles():
    categories = [
        {"role": "residual", "nsys_us_per_token": 800.0, "dram_throughput_pct": 60.0},
        {"role": "gate_up", "nsys_us_per_token": 700.0, "dram_throughput_pct": 75.0},
    ]
    assert modeled_time(categories, 95.0, frozen_roles={"residual"}) == pytest.approx(
        800.0 + 700.0 * 75.0 / 95.0
    )


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ('{"K": 1, "ms": 2.9134}', 2.9134),
        ('{"context": 128, "tokens": 20, "ms_per_token": 2.8441}', 2.8441),
    ],
)
def test_read_profile_wall_ms_accepts_vprof_and_decodeprof(tmp_path, line, expected):
    log = tmp_path / "profile.log"
    log.write_text("profiler preamble\n" + line + "\n")
    assert read_profile_wall_ms(log) == pytest.approx(expected)


def test_read_profile_wall_ms_rejects_missing_or_ambiguous_records(tmp_path):
    log = tmp_path / "profile.log"
    log.write_text("no target json\n")
    with pytest.raises(ValueError, match="exactly one"):
        read_profile_wall_ms(log)
    log.write_text('{"K":1,"ms":2.9}\n{"K":1,"ms":3.0}\n')
    with pytest.raises(ValueError, match="exactly one"):
        read_profile_wall_ms(log)


def test_production_normalization_scales_relative_not_absolute_saving():
    profile_ms = 3.0
    reference_ms = 2.7
    saved_us = 300.0
    fraction = saved_us / (profile_ms * 1000.0)
    assert reference_ms * (1.0 - fraction) == pytest.approx(2.43)


def test_role_maps_every_qgemv_variant():
    assert role("void qgemv2_pair_kernel<4, 1, 2, false>(...)") == "pair_unfused"
    assert role("void qgemv2_head_argmax_largegroup_kernel(...)") == "head_ha2"
    assert role("void qgemv2_resnorm_ilp3_kernel<true>(...)") == "residual_ilp3"
    assert role("void qgemv2_resnorm_splitk_kernel(...)") == "residual_splitk"
    assert role("void qgemv2_pair_silu_quant_prefetch_kernel<2, true>(...)") == "gate_up_prefetch"
    assert role("void qgemv2_kernel<4, 1, 2>(...)") == "qgemv_other"


def test_iterations_come_from_the_nsys_sidecar(tmp_path):
    import json as _json
    from tools.analyze_dense_ncu import resolve_iterations
    csv = tmp_path / "run.kernels.csv"
    csv.write_text("")
    with pytest.raises(ValueError, match="required"):
        resolve_iterations(csv, None)
    assert resolve_iterations(csv, 5) == 5
    (tmp_path / "run.metadata.json").write_text(_json.dumps({"tool": "nsys", "iterations": 20}))
    assert resolve_iterations(csv, None) == 20
    with pytest.raises(ValueError, match="disagrees"):
        resolve_iterations(csv, 1)
