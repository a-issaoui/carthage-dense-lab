"""Standalone W3 research paths: code and default data resolve inside this repository."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(os.path.dirname(ROOT))
BF16_MODEL = os.path.join(PROJECT_ROOT, "models", "hf", "Qwen3-0.6B")
SHIPPED_CBIN = os.path.join(PROJECT_ROOT, "models", "cbin", "qwen3-0.6b-gptq-had-v8.cbin")
WT2_TRAIN = os.path.join(PROJECT_ROOT, "data", "wikitext2-train.raw")
WT2_TEST = os.path.join(PROJECT_ROOT, "data", "wikitext2-test.raw")

ARTIFACTS = os.path.join(ROOT, "artifacts")
CORPUS = os.path.join(ARTIFACTS, "corpus")
ACTS = os.path.join(ARTIFACTS, "acts")
RESULTS = os.path.join(ROOT, "results")


def out_dir(path: str) -> str:
    """Creates and returns an output directory, refusing anything outside this project."""
    path = os.path.abspath(path)
    assert path.startswith(ROOT + os.sep), f"refusing to write outside {ROOT}: {path}"
    os.makedirs(path, exist_ok=True)
    return path
