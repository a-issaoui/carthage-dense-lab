"""N5 H29 (Phase D): model families are resolved once, in the loader, into config attributes; the engine runs on the
attributes. The lint: `model_type` and family names appear only in the loader zones below, and every config key the
native loader reads is one the converter writes. CPU only.

Found by reading (2026-11-08): the native forward reads ~30 attributes (qk_norm, neox, windows, ...) and no
model_type; the family switch lives in engine_load.cu and runtime/engine.py's ModelConfig / _load (weight naming)."""
import ast
import dataclasses
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.engine import SUPPORTED_ARCHS, ModelConfig  # noqa: E402

FAMILIES = set(SUPPORTED_ARCHS) | {"gpt_neox", "stablelm"}
# native: the loader parses the header (engine_load.cu: the family switch and its option checks; engine_bpts.cu: its
# known-key list); engine.h declares the field; cbin_header.h is the loader's header check (describe(): the family
# name read once into the Description, the qwen3_5_moe per-layer tensor set validated before a device is selected)
NATIVE_MODEL_TYPE = {"native/engine_load.cu", "native/engine_bpts.cu", "native/engine.h", "native/cbin_header.h"}
NATIVE_FAMILY_LITERALS = {"native/engine_load.cu", "native/cbin_header.h"}
# Python: where a family becomes attributes (ModelConfig), its weights' names (_load), its RoPE tables (computed at
# load) and its remote-code rule; module constants keyed by family. Frozen families (dense-only scope) keep their
# mixer branch, named with the reason.
PY_ZONES = {"ModelConfig", "needs_remote_code", "CarthageEngine._load", "rope_frequencies"}
PY_CONSTANTS = {"SUPPORTED_ARCHS", "DEFAULT_RMS_EPS"}
PY_FROZEN = {"CarthageEngine._mamba": "Mamba / Mamba-2: frozen (dense-only scope)"}
PY_DIRS = ("runtime", "serving")


def native_violations(files: dict[str, str]) -> list[str]:
    """{path: source} -> 'path:line: ...' for a model_type or a family literal outside its zone (comments ignored)."""
    lit = re.compile(r'"(' + "|".join(sorted(map(re.escape, FAMILIES))) + r')"')
    bad = []
    for path, src in files.items():
        for i, line in enumerate(src.split("\n"), 1):
            code = line.split("//")[0]
            if re.search(r"\bmodel_type\b", code) and path not in NATIVE_MODEL_TYPE:
                bad.append(f"{path}:{i}: model_type outside the loader")
            m = lit.search(code)
            if m and path not in NATIVE_FAMILY_LITERALS:
                bad.append(f"{path}:{i}: family literal {m.group(0)} outside the loader")
    return bad


def _family_refs(node: ast.AST):
    for n in ast.walk(node):
        if (isinstance(n, ast.Attribute) and n.attr == "model_type") or (isinstance(n, ast.Name) and n.id == "model_type") \
                or (isinstance(n, ast.arg) and n.arg == "model_type") or (isinstance(n, ast.keyword) and n.arg == "model_type"):
            yield getattr(n, "lineno", 0), "model_type"  # names and arguments too (Codex H29 r1 #2)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and (n.value == "model_type" or n.value in FAMILIES):
            yield n.lineno, repr(n.value)


def python_violations(path: str, src: str) -> list[str]:
    """Family references outside PY_ZONES / PY_CONSTANTS / PY_FROZEN, by enclosing qualified name."""
    tree = ast.parse(src)
    bad = []

    def visit(body, prefix):
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                q = f"{prefix}{n.name}"
                if q in PY_ZONES or q in PY_FROZEN or any(q.startswith(z + ".") for z in PY_ZONES):
                    continue
                if isinstance(n, ast.ClassDef):
                    for d in n.decorator_list + n.bases:
                        bad.extend(f"{path}:{ln}: {r} in {q}" for ln, r in _family_refs(d))
                    visit(n.body, q + ".")
                else:
                    bad.extend(f"{path}:{ln}: {r} in {q}" for ln, r in _family_refs(n))
            elif isinstance(n, (ast.Assign, ast.AnnAssign)) and prefix == "":
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                if any(isinstance(t, ast.Name) and t.id in PY_CONSTANTS for t in targets):
                    continue
                bad.extend(f"{path}:{ln}: {r} at module level" for ln, r in _family_refs(n))
            else:
                bad.extend(f"{path}:{ln}: {r} in {prefix.rstrip('.') or 'module'}" for ln, r in _family_refs(n))

    visit(tree.body, "")
    return bad


def test_native_engine_runs_on_attributes():
    files = {str(p.relative_to(ROOT)): p.read_text() for d in ("native", "kernels") for p in sorted((ROOT / d).rglob("*"))
             if p.suffix in (".cu", ".cuh", ".h", ".cpp")}  # nested sources too (Codex H29 r1 #1)
    assert native_violations(files) == []


def test_python_runtime_resolves_families_only_in_the_loader():
    bad = []
    for d in PY_DIRS:
        for p in sorted((ROOT / d).rglob("*.py")):
            bad += python_violations(str(p.relative_to(ROOT)), p.read_text())
    assert bad == []


def unwritten_keys(loader: str, convert: str, fields: set[str]) -> tuple[set[str], set[str]]:
    """(the config keys the loader reads, those the converter does not write): the loader's accessors c[..], c.has,
    flag, num, inum (whitespace allowed: Codex H29 r1 #3); the converter's ModelConfig fields plus config["k"] = ..."""
    read = set(re.findall(r'\b(?:c\s*\[|c\s*\.\s*has\s*\(|flag\s*\(|num\s*\(|inum\s*\()\s*"(\w+)"', loader))
    added = set(re.findall(r'config\s*\[\s*"(\w+)"\s*\]\s*=', convert))
    return read, read - fields - added


def test_every_config_key_the_native_loader_reads_is_written_by_the_converter():
    """engine_load.cu's config reads against tools/convert.py's header config."""
    read, missing = unwritten_keys((ROOT / "native/engine_load.cu").read_text(), (ROOT / "tools/convert.py").read_text(),
                                   {f.name for f in dataclasses.fields(ModelConfig)})
    assert len(read) > 30  # the regex still sees the loader's accessors
    assert missing == set()


def test_the_lint_catches_what_it_forbids():
    assert unwritten_keys('num( "new_key", 1.f); c ["hidden"]', 'config["eos"] = 1', {"hidden"}) == (
        {"new_key", "hidden"}, {"new_key"})
    assert native_violations({"native/ops/x.cu": "int model_type;"}) == ["native/ops/x.cu:1: model_type outside the loader"]
    assert python_violations("runtime/y.py", "def forward(model_type):\n    return model_type\n") == [
        "runtime/y.py:1: model_type in forward", "runtime/y.py:2: model_type in forward"]
    assert native_violations({"native/engine_forward.cu": 'if (cfg_.model_type == "qwen3") x();'}) == [
        "native/engine_forward.cu:1: model_type outside the loader",
        'native/engine_forward.cu:1: family literal "qwen3" outside the loader']
    assert native_violations({"native/engine_forward.cu": '// once "qwen3" only\nint x;'}) == []
    src = ('SUPPORTED_ARCHS = {"qwen2"}\nclass ModelConfig:\n    def f(self):\n        return self.model_type == "llama"\n'
           'class CarthageEngine:\n    def _load(self):\n        return "qwen3"\n    def forward(self, c):\n'
           '        return c.model_type == "gemma2"\n')
    assert python_violations("runtime/x.py", src) == ["runtime/x.py:9: model_type in CarthageEngine.forward",
                                                      "runtime/x.py:9: 'gemma2' in CarthageEngine.forward"]


def test_the_q35_kernel_reference_tests_never_skip_on_a_missing_extension():
    """N5 G593 (d): a kernel-reference test that skips when carthage_qlinear is not built reports nothing (ROADMAP
    rule 8: fail, never skip). The three files import the extension outright."""
    for name in ("test_q35_attention.py", "test_q35_deltanet.py", "test_q35_deltanet_in.py"):
        src = (ROOT / "tests" / name).read_text()
        assert not re.search(r"importorskip\(\s*[\"']carthage_qlinear", src), name
