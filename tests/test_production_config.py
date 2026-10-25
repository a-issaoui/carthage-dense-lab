from runtime.production_config import (
    QWEN3_06B_ACCEPTED_ARTIFACT,
    QWEN3_06B_ACCEPTED_ENV,
    QWEN3_06B_RECOMMENDED_ENV,
    accepted_environment,
    apply_accepted_environment,
)


def test_known_artifact_has_measured_runtime_configuration():
    from runtime.production_config import QWEN3_06B_SPEED_ARTIFACT
    assert accepted_environment(QWEN3_06B_ACCEPTED_ARTIFACT) == QWEN3_06B_RECOMMENDED_ENV
    assert accepted_environment(QWEN3_06B_SPEED_ARTIFACT) == QWEN3_06B_ACCEPTED_ENV  # KV8V not gated on it


def test_unknown_artifact_does_not_inherit_model_specific_flags():
    assert accepted_environment("some-other-dense-model.cbin") == {}


def test_explicit_environment_override_wins():
    env = {"CARTHAGE_D_RESFUSE": "0"}
    effective = apply_accepted_environment(QWEN3_06B_ACCEPTED_ARTIFACT, env)
    assert env["CARTHAGE_D_RESFUSE"] == "0"
    assert effective["CARTHAGE_D_RESFUSE"] == "0"
    for key, value in QWEN3_06B_RECOMMENDED_ENV.items():
        assert key in env
        if key != "CARTHAGE_D_RESFUSE":
            assert env[key] == value


def test_artifact_is_identified_by_header_not_name(tmp_path, monkeypatch):
    import runtime.production_config as pc
    monkeypatch.setattr(pc, "current_gpu", lambda: ("NVIDIA GeForce GTX 1650", "7.5"))
    real = pc.Path("models/cbin") / QWEN3_06B_ACCEPTED_ARTIFACT
    if real.is_file():  # a renamed copy of the header keeps the configuration
        renamed = tmp_path / "renamed.cbin"
        with open(real, "rb") as f:
            head = f.read(16)
            import struct
            (n,) = struct.unpack("<Q", head[8:16])
            renamed.write_bytes(head + f.read(n))
        assert accepted_environment(renamed) == QWEN3_06B_RECOMMENDED_ENV
    impostor = tmp_path / QWEN3_06B_ACCEPTED_ARTIFACT  # same name, different contents
    impostor.write_bytes(b"CBIN0001" + (2).to_bytes(8, "little") + b"{}")
    assert accepted_environment(impostor) == {}


def test_configuration_is_not_applied_on_another_gpu(monkeypatch):
    import runtime.production_config as pc
    monkeypatch.setattr(pc, "current_gpu", lambda: ("NVIDIA GeForce RTX 3060", "8.6"))
    assert accepted_environment(QWEN3_06B_ACCEPTED_ARTIFACT) == {}


def test_variant_gpu_names_do_not_match(monkeypatch):
    import runtime.production_config as pc
    monkeypatch.setattr(pc, "current_gpu", lambda: ("NVIDIA GeForce GTX 1650 Ti", "7.5"))
    assert accepted_environment(QWEN3_06B_ACCEPTED_ARTIFACT) == {}
