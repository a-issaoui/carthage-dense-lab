from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_no_production_repo_dependency():
    source_roots = [ROOT / name for name in ("native", "kernels", "runtime", "tools", "scripts", "w3c")]
    source_roots += [ROOT / "research" / "w3" / "w3c", ROOT / "research" / "w3" / "bench"]
    checked = [ROOT / "Makefile", ROOT / "setup.py", ROOT / "research" / "w3" / "Makefile"]
    suffixes = {".py", ".cu", ".cuh", ".cpp", ".h"}
    checked += [path for base in source_roots for path in base.rglob("*")
                if path.is_file() and path.suffix in suffixes]
    forbidden = ("/home/anarchy/Dev/" + "gpu", "~/Dev/" + "gpu", "$(HOME)/Dev/" + "gpu")
    for path in checked:
        source = path.read_text(errors="ignore")
        assert not any(marker in source for marker in forbidden), path


def test_all_weight_formats_are_present():
    assert (ROOT / "w3c" / "asym_format.py").is_file()
    assert (ROOT / "kernels" / "w3c_gemv.cu").is_file()
    qlinear = (ROOT / "kernels" / "carthage_qlinear.cu").read_text()
    high_bits = (ROOT / "kernels" / "carthage_qlinear_hb.cu").read_text()
    assert "QGEMV2(4" in qlinear and "QGEMV2(8" in qlinear
    assert "bits == 6" in high_bits and "launch_qlinear_hb" in high_bits


def test_converter_defaults_to_w4():
    source = (ROOT / "tools" / "convert.py").read_text()
    assert 'ap.add_argument("--bits", type=int, default=4)' in source


def test_research_paths_are_local():
    for path in (ROOT / "w3c" / "paths.py", ROOT / "research" / "w3" / "w3c" / "paths.py"):
        source = path.read_text()
        assert '"models", "hf", "Qwen3-0.6B"' in source


def test_nested_w3_build_uses_vendored_w4_kernel():
    source = (ROOT / "research" / "w3" / "Makefile").read_text()
    assert "$(PROJECT_ROOT)/kernels/carthage_qlinear.cu" in source
    assert "GPU_ROOT" not in source


def test_quality_harness_and_tokenizers_are_local():
    source = (ROOT / "tools" / "quality.py").read_text()
    assert "ROOT / \"models\" / \"hf\"" in source
    for name in ("Qwen3-0.6B", "Qwen2.5-1.5B-Instruct"):
        assert (ROOT / "models" / "hf" / name / "tokenizer.json").is_file()


def test_core_sources_are_vendored():
    required = [
        "native/carthage_native.cpp",
        "native/capi_dense.cpp",
        "native/engine_load.cu",
        "native/engine_forward.cu",
        "kernels/carthage_qlinear.cu",
        "kernels/carthage_attention.cu",
        "runtime/native_dense.py",
        "tools/convert.py",
    ]
    assert all((ROOT / name).is_file() for name in required)


def test_python_extension_links_norm_kernel():
    setup = (ROOT / "setup.py").read_text()
    assert "'kernels/carthage_norm.cu'" in setup
