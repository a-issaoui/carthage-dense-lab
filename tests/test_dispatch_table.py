"""N5.1: research/n5/dispatch.json, the machine-readable table of every kernel-selection decision (dense engine, 7B
BPTS engine, MoE), stays true to the code. Each entry names verbatim code anchors (the predicate clauses, the launcher
call, the kernel) that must still exist in the cited files (whitespace-insensitive): editing a dispatch condition fails
this test until the table, and the judgement recorded in it, is updated. Also the schema: ids unique, fallbacks and
findings name existing entries, numerics classes known. CPU only. The GPU half (which kernels actually launch for the
shipped models) is tests/test_dispatch_kernels.py."""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TABLE = json.loads((ROOT / "research/n5/dispatch.json").read_text())
ENTRIES = TABLE["entries"]
IDS = {e["id"] for e in ENTRIES}
NUMERICS = {"reference", "byte_identical", "reassociation", "precision"}
PHASES = {"prefill", "decode", "verify", "draft", "batch"}


def _norm(text):
    return re.sub(r"\s+", "", text)


_SOURCES = {}


def source(path):
    if path not in _SOURCES:
        _SOURCES[path] = _norm((ROOT / path).read_text())
    return _SOURCES[path]


def test_schema():
    assert TABLE["format"] == "carthage-dispatch/1"
    assert len(IDS) == len(ENTRIES), "duplicate ids"
    for e in ENTRIES:
        assert e["numerics"] in NUMERICS, e["id"]
        assert e["numerics"] == "reference" or e["numerics_vs"], e["id"]
        unused = all(str(v).startswith(("not", "n/a")) for v in e["shipped"].values())
        assert set(e["phases"]) <= PHASES and (e["phases"] or unused), e["id"]  # empty only for code no path runs
        assert e["fallback"] is None or e["fallback"] in IDS, (e["id"], e["fallback"])
        assert e["anchors"], f"{e['id']}: no code anchor"
        # N5 G127: no line numbers in `site` (they drifted); the anchors above are the location, and they are tested
        assert not re.search(r"\.(cu|cuh|cpp|h|py):\d", e["site"]), (e["id"], e["site"])
    for f in TABLE["findings"]:
        assert set(f["entry_ids"]) <= IDS, (f["id"], f["entry_ids"])
        # N5 G57: a finding says whether it is still open; a closed one cites its evidence
        assert f["status"] in ("open", "fixed", "answered", "decided"), (f["id"], f.get("status"))
        assert f["status"] == "open" or f.get("status_evidence"), f"{f['id']}: closed without evidence"


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda e: e["id"])
def test_anchors_exist(entry):
    missing = [a for a in entry["anchors"] if _norm(a["text"]) not in source(a["file"])]
    assert not missing, f"{entry['id']}: the code no longer contains {missing}; update research/n5/dispatch.json"


def test_pa2_accepts_every_gqa_ratio_up_to_64():
    """The N1 defect class: a divisibility condition silently sending a shipped model to PA1."""
    src = (ROOT / "kernels/carthage_prefill_flash.cu").read_text()
    assert "PA2_VEC % (H / KVH)" not in src
    pa2 = next(e for e in ENTRIES if e["id"] == "attn.fp16.pa2")
    assert pa2["shipped"]["qwen2.5-1.5b"].startswith("taken")


_GLOBAL = re.compile(r"__global__\s+void\s+(?:__launch_bounds__\s*\((?:[^()]|\([^()]*\))*\)\s*)?([A-Za-z_]\w*)\s*\(")
_ENCLOSING = re.compile(r"^[\w:<>*&\s,]+?\b([A-Za-z_][\w:]*)\s*\(")


def _sources(*globs):
    return sorted(p for g in globs for p in ROOT.glob(g) if not p.name.startswith(("test_", "bench_")))


def _named():
    return " ".join(f"{e['kernel']} {e.get('notes') or ''} {e['launcher']} {e['site']}" for e in ENTRIES)


def test_every_cuda_kernel_is_in_the_table():
    """Static coverage, 100%: every __global__ kernel of the engine sources is named by an entry (its dispatch, a
    helper's unconditional launch, or the unlinked / frozen code it belongs to). A new kernel needs its entry."""
    named = _named()
    files = _sources("kernels/*.cu", "kernels/*.cuh", "native/*.cu", "native/*.cuh")
    defined = {m.group(1): p.relative_to(ROOT) for p in files for m in _GLOBAL.finditer(p.read_text())}
    unparsed = sum(len(re.findall(r"\b__global__\b", p.read_text())) - len(_GLOBAL.findall(p.read_text())) for p in files)
    assert unparsed == 0, f"{unparsed} __global__ definitions the parser does not read (e.g. a qualified name)"
    missing = sorted(f"{f}: {k}" for k, f in defined.items() if not re.search(rf"\b{k}\b", named))
    assert len(defined) > 100 and not missing, f"kernels without a dispatch entry: {missing}"


def test_every_transfer_site_is_in_the_table():
    """Static coverage, 100%: every cudaMemcpy* / cudaMemset* of the engines lies in a function that a transfer
    entry names."""
    named = " ".join(e["site"] for e in ENTRIES if e["op"] == "transfer")
    missing = []
    for p in _sources("native/*.cu", "native/*.cuh", "native/*.cpp", "native/*.h", "kernels/*.cu", "kernels/*.cuh"):
        lines = p.read_text().splitlines()
        for i, line in enumerate(lines):
            if re.search(r"cudaMem(cpy|set)\w*\(", line):
                fn = next((m.group(1) for j in range(i, -1, -1)
                           if not lines[j].startswith((" ", "\t", "}", "#", "/")) and (m := _ENCLOSING.match(lines[j]))), "?")
                short = fn.split("::")[-1]
                if not re.search(rf"\b{re.escape(short)}\b", named):
                    missing.append(f"{p.relative_to(ROOT)}:{i + 1} in {fn}")
    assert not missing, f"transfers without an entry: {missing}"


# N5 E84: a FILE:LINE reference must name what is there (an identifier: an underscore, '::' or camelCase), and the
# name must be on that line or the next two; a bare FILE:LINE (or a range) cannot be checked and drifted (72 stale
# references to carthage_qlinear.cu alone, 2026-11-07), so it is refused: name it, or cite the file and an anchor.
REF = re.compile(r"((?:kernels|native|runtime|tools|serving)/[\w./-]+\.(?:cu|cuh|h|cpp|py)):(\d+)(?:-\d+)?(?:\s+([A-Za-z_][\w:]*))?")
IDENT = re.compile(r"_|::|[a-z][A-Z]")


def test_line_references_name_what_is_there():
    bad = []
    for e in ENTRIES:
        for field, v in e.items():
            if not isinstance(v, str):
                continue
            for m in REF.finditer(v):
                path, line, name = m.group(1), int(m.group(2)), m.group(3)
                if not name or not IDENT.search(name):
                    bad.append(f"{e['id']}.{field}: {m.group(0)!r} names nothing")
                    continue
                lines = (ROOT / path).read_text().split("\n")
                if name.split("::")[-1] not in "\n".join(lines[line - 1:line + 2]):
                    bad.append(f"{e['id']}.{field}: {m.group(0)!r}: {name} is not at line {line}")
    assert not bad, bad
