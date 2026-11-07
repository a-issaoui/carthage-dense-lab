"""N5 G164: the prefetching one-row GEMV (qgemv2_pf_kernel) only helps if the compiled loop issues step i + 1's loads
before step i's dot products. The source orders them, but ptxas may sink a load to its use. This checks the built
binaries' SASS. In the loop, every global load comes before the first IDP.4A. No IDP.4A reads a value loaded earlier in
the same iteration (a dataflow check over registers: a loop that loads step i and then computes step i fails it, Codex
G164 #4). There is also no local memory (no spills). CPU only (cuobjdump on build/)."""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BINS = [ROOT / "build/carthage-native", ROOT / "build/libcarthage_dense.so"]
INS = re.compile(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;")


def kernels(path):
    """{mangled qgemv2_pf_kernel name: [(address, instruction text)]}."""
    out = subprocess.run(["cuobjdump", "-sass", str(path)], capture_output=True, text=True, check=True).stdout
    found, name = {}, None
    for raw in out.split("\n"):
        m = re.match(r"\s*Function : (\S+)", raw)
        if m:
            name = m.group(1) if "qgemv2_pf_kernel" in m.group(1) else None
            if name:
                found[name] = []
            continue
        ins = INS.match(raw)
        if name and ins:
            found[name].append((int(ins.group(1), 16), " ".join(ins.group(2).split())))
    return found


def loop_body(code):
    """The instructions of the loop that holds the dot products: from a backward branch's target to that branch."""
    for i, (addr, text) in enumerate(code):
        m = re.search(r"\bBRA (0x[0-9a-f]+)", text)
        if m and int(m.group(1), 16) < addr:
            body = [t for a, t in code[:i + 1] if a >= int(m.group(1), 16)]
            if any("IDP.4A" in t for t in body):
                return body
    raise AssertionError("no loop holding IDP.4A")


def regs(operand, width=1):
    return {f"R{int(r) + i}" for r in re.findall(r"\bR(\d+)", operand) for i in range(width)}


def loaded_this_iteration(body):
    """Registers whose value derives from a global load issued earlier in the same pass over the loop body, at each
    IDP.4A: [(instruction, its tainted source registers)]. Linear over the body (both sides of an in-loop branch
    count); a predicated write keeps the register's old taint as well (conservative)."""
    taint, hits = set(), []
    for text in body:
        pred = text.startswith("@")
        ins = text.split(None, 1)[1] if pred else text
        op, _, rest = ins.partition(" ")
        ops = [o.strip() for o in rest.split(",")] if rest else []
        if not ops or op.startswith(("ST", "BRA", "BAR", "BSSY", "BSYNC", "BMOV", "ISETP", "FSETP", "EXIT")):
            continue
        wide = 4 if ".128" in op else 2 if (".64" in op or ".WIDE" in op) else 1
        dst, src = regs(ops[0], wide if op.startswith(("LDG", "IMAD.WIDE")) else 1), set().union(*map(regs, ops[1:]))
        if op.startswith("IDP.4A"):
            hits.append((text, src & taint))
        hot = op.startswith("LDG") or bool(src & taint)
        taint = (taint | dst) if hot else (taint - dst if not pred else taint)
    return hits


@pytest.mark.parametrize("path", BINS, ids=lambda p: p.name)
def test_pf_loads_precede_the_dot_products(path):
    assert path.exists(), f"missing: {path}"  # ROADMAP rule 8: fail, not skip
    ks = kernels(path)
    assert len(ks) == 2, f"expected the W4 and W8 PF instantiations, found {sorted(ks)}"
    for name, code in ks.items():
        body = loop_body(code)
        first_dp = next(i for i, t in enumerate(body) if "IDP.4A" in t)
        loads = [i for i, t in enumerate(body) if "LDG" in t]
        wide = [i for i in loads if "LDG.E.128" in body[i]]
        # next step: its weight words, scale, offset, xs, asum and the chunk's four 16-byte activation loads
        assert len(wide) == 4 and len(loads) >= 4 + 4, (name, [body[i] for i in loads])
        assert max(loads) < first_dp, (name, "a load follows the first IDP.4A: ptxas sank the prefetch")
        same = [(t, r) for t, r in loaded_this_iteration(body) if r]
        assert len(loaded_this_iteration(body)) == 16 and not same, (name, "a dot product uses this pass's loads", same)


def test_the_dataflow_check_catches_an_unpipelined_loop():
    body = ["LDG.E.CONSTANT.SYS R4, [R2]", "LDG.E.128.CONSTANT.SYS R8, [R6]", "SHF.R.U32.HI R5, RZ, 0x4, R4",
            "IDP.4A.S8.S8 R12, R8, R5, RZ"]
    assert loaded_this_iteration(body)[0][1] == {"R5", "R8"}
    piped = ["SHF.R.U32.HI R5, RZ, 0x4, R4", "LDG.E.CONSTANT.SYS R4, [R2]", "IDP.4A.S8.S8 R12, R9, R5, RZ"]
    assert loaded_this_iteration(piped) == [(piped[2], set())]


@pytest.mark.parametrize("path", BINS, ids=lambda p: p.name)
def test_pf_has_no_local_memory(path):
    out = subprocess.run(["cuobjdump", "-res-usage", str(path)], capture_output=True, text=True, check=True).stdout
    use = re.findall(r"Function (\S*qgemv2_pf_kernel\S*):\s*\n\s*REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)", out)
    assert len(use) == 2, use
    assert all(stack == "0" and local == "0" for _, _, stack, local in use), use
