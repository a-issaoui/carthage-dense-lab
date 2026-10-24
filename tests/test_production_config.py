from runtime.production_config import (
    QWEN3_06B_ACCEPTED_ARTIFACT,
    QWEN3_06B_ACCEPTED_ENV,
    accepted_environment,
    apply_accepted_environment,
)


def test_known_artifact_has_measured_runtime_configuration():
    assert accepted_environment(QWEN3_06B_ACCEPTED_ARTIFACT) == QWEN3_06B_ACCEPTED_ENV


def test_unknown_artifact_does_not_inherit_model_specific_flags():
    assert accepted_environment("some-other-dense-model.cbin") == {}


def test_explicit_environment_override_wins():
    env = {"CARTHAGE_D_RESFUSE": "0"}
    effective = apply_accepted_environment(QWEN3_06B_ACCEPTED_ARTIFACT, env)
    assert env["CARTHAGE_D_RESFUSE"] == "0"
    assert effective["CARTHAGE_D_RESFUSE"] == "0"
    for key, value in QWEN3_06B_ACCEPTED_ENV.items():
        assert key in env
        if key != "CARTHAGE_D_RESFUSE":
            assert env[key] == value
