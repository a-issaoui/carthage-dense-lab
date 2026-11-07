"""N5 G164: the prefetching one-row GEMV (qgemv2_pf_kernel<B, PFD>) only helps if the compiled loop keeps loads in
flight while a warp waits for data. The source orders them, but ptxas schedules: PF v1 issued step i + 1's loads after
step i's unpack, and v2b's break inside the ring let ptxas sink a buffer's loads next to their use; in both, some wait
had no other load in flight (queue 41 measured v1 7-12% slower). This checks the built binaries' SASS with a dataflow
walk over registers in the loop's steady state (two passes): at every instruction that first reads a pending global
load's register (a wait), at least one other load is in flight, and the minimum grows with the depth (a deeper ring
that buys no memory-level parallelism is pointless). There is also no local memory (no spills). CPU only (cuobjdump on
build/)."""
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


def in_flight_at_waits(body):
    """The steady state over two passes of the loop body (both sides of an in-loop branch count): at each instruction of
    the second pass that first reads a register a pending global load writes (a wait), the number of OTHER loads issued
    and not yet read. A loop that loads step i, then waits on it, reaches 0 at its last wait. Predicated loads are left
    out (they may not issue), so the count is a lower bound."""
    pending, n, out = {}, 0, []  # register -> the id of the load writing it
    for p in range(2):
        for text in body:
            ins = text.split(None, 1)[1] if text.startswith("@") else text
            op, _, rest = ins.partition(" ")
            ops = [o.strip() for o in rest.split(",")] if rest else []
            if not ops or op.startswith(("BRA", "BAR", "BSSY", "BSYNC", "BMOV", "EXIT")):
                continue
            load = op.startswith("LDG")
            wide = 4 if ".128" in op else 2 if (".64" in op or ".WIDE" in op) else 1
            dst = set() if op.startswith("ST") else regs(ops[0], wide if load or op.startswith("IMAD.WIDE") else 1)
            src = set().union(*map(regs, ops if op.startswith("ST") else ops[1:]))
            hit = {pending[r] for r in src if r in pending}
            pred = text.startswith("@")
            if hit:
                if p:
                    out.append(len(set(pending.values()) - hit))
                pending = {r: i for r, i in pending.items() if i not in hit}
            for r in dst:
                pending.pop(r, None)
            if load and not pred:  # a predicated load may not issue: never count it in flight (Codex r1 #1)
                pending.update({r: n for r in dst})
                n += 1
    return out


def depth(name):
    m = re.search(r"qgemv2_pf_kernelILi(\d+)ELi(\d+)E", name)
    assert m, name
    return int(m.group(1)), int(m.group(2))


@pytest.mark.parametrize("path", BINS, ids=lambda p: p.name)
def test_pf_keeps_loads_in_flight_at_every_wait(path):
    assert path.exists(), f"missing: {path}"  # ROADMAP rule 8: fail, not skip
    ks = kernels(path)
    assert sorted(map(depth, ks)) == [(b, d) for b in (4, 8) for d in (1, 2, 3)], sorted(ks)
    least = {}
    for name, code in ks.items():
        bits, d = depth(name)
        body = loop_body(code)
        wide = [t for t in body if "LDG.E.128" in t]
        # each of the pass's d + 1 steps: its weight words, scale, offset, xs, asum and four 16-byte activation loads
        assert len(wide) == 4 * (d + 1), (name, wide)
        assert sum("IDP.4A" in t for t in body) == 16 * (d + 1), name
        least[bits, d] = min(in_flight_at_waits(body))
    assert all(v > 0 for v in least.values()), ("a wait with no other load in flight", least)
    for b in (4, 8):
        assert least[b, 1] < least[b, 2] < least[b, 3], ("a deeper ring keeps no more loads in flight", least)


def test_the_dataflow_walk_catches_an_unpipelined_loop():
    v1 = ["LDG.E.CONSTANT.SYS R4, [R2]", "LDG.E.128.CONSTANT.SYS R8, [R6]", "SHF.R.U32.HI R5, RZ, 0x4, R4",
          "IDP.4A.S8.S8 R12, R8, R5, RZ"]  # load step i, then wait on it
    assert min(in_flight_at_waits(v1)) == 0
    piped = ["LDG.E.CONSTANT.SYS R20, [R2]", "IDP.4A.S8.S8 R12, R21, R5, RZ", "LDG.E.CONSTANT.SYS R21, [R3]",
             "IDP.4A.S8.S8 R13, R20, R5, R12"]  # two buffers: each wait has the other buffer's load in flight
    assert min(in_flight_at_waits(piped)) == 1
    maybe = ["@P0 LDG.E.CONSTANT.SYS R4, [R2]", "LDG.E.CONSTANT.SYS R8, [R6]", "IADD3 R9, R8, 0x1, RZ"]
    assert min(in_flight_at_waits(maybe)) == 0  # a predicated load is not counted in flight (Codex r1 #1)


@pytest.mark.parametrize("path", BINS, ids=lambda p: p.name)
def test_pf_has_no_local_memory(path):
    out = subprocess.run(["cuobjdump", "-res-usage", str(path)], capture_output=True, text=True, check=True).stdout
    use = re.findall(r"Function (\S*qgemv2_pf_kernel\S*):\s*\n\s*REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)", out)
    assert len(use) == 6, use  # W4 / W8 x depths 1-3
    assert all(stack == "0" and local == "0" for _, _, stack, local in use), use
