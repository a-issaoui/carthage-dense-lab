"""Single source of truth for the self-contained W3 research paths."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = ROOT
BF16_MODEL = os.path.join(ROOT, "models", "hf", "Qwen3-0.6B")
SHIPPED_CBIN = os.path.join(ROOT, "models", "cbin", "qwen3-0.6b-gptq-had-v8.cbin")
WT2_TRAIN = os.path.join(ROOT, "data", "wikitext2-train.raw")
WT2_TEST = os.path.join(ROOT, "data", "wikitext2-test.raw")

RESEARCH = os.path.join(ROOT, "research", "w3")
ARTIFACTS = os.path.join(RESEARCH, "artifacts")
CORPUS = os.path.join(ARTIFACTS, "corpus")
ACTS = os.path.join(ARTIFACTS, "acts")
RESULTS = os.path.join(RESEARCH, "results")


def out_dir(path: str) -> str:
    """Creates and returns an output directory, refusing anything outside this project."""
    path = os.path.abspath(path)
    assert path.startswith(ROOT + os.sep), f"refusing to write outside {ROOT}: {path}"
    os.makedirs(path, exist_ok=True)
    return path
