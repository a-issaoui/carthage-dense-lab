#!/usr/bin/env python3
"""N5 H28: a launch plan (build/carthage-native plan MODEL ROWS) against an nsys capture's per-token launch table
(tools/launch_table.py's .launches.json), slot by slot: kernel (base name), grid size, block size, registers.

  python3 tools/plan_vs_capture.py PLAN.json CAPTURE   -> exit 1 on any difference, printed
CAPTURE: a launch table (.launches.json) or an nsys sqlite, whose first pass is read through tools/launch_table.py's
tokens() (every pass launching the same sequence: checked there); the sqlite needs no steady tail (N5 E76: eager
multi-row passes jitter past launch_table's timing rule, and the sequence does not depend on timing).
  python3 tools/plan_vs_capture.py --exact-regs PLAN.json LAUNCHES.json   -> E75: the exact register differences, as
        JSON {"differ": [[kernel, plan, capture]], "all_round_up": bool}

The capture's names are truncated at the template list (nsys's short names), so kernels compare by base name. Registers
compare in allocation units: CUPTI reports the argmax kernels at 16 where ptxas / cudaFuncGetAttributes give 14 and 12
(N5 E75: every other kernel, graph node or eager, matches exactly; the two are the only ones below 16), and occupancy
depends only on the allocated count."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from launch_table import instantiation  # noqa: E402


def base(name: str) -> str:
    return instantiation(name).split("<")[0].strip()


def kernel(name: str, full: bool) -> str:
    """The instantiation when both sides carry template arguments (N5 E81's tables do), else the base name (older
    launch tables record nsys's truncated 'k<')."""
    return instantiation(name) if full else base(name)


def full_slot(name: str) -> bool:
    """A name carries a whole instantiation: not truncated ('k<', older launch tables) and not a plain name (a kernel
    captured before it became a template: the shared norm writer, 578385b3, N35 G596). A slot compares instantiations
    when both its names carry one, per slot (Codex s5p1 r2 #1 and r3 #1), else base names."""
    n = instantiation(name)
    return "<" in n and not n.endswith("<")


REG_UNIT = 8  # registers per thread per allocation unit: 256 per warp on cc 5.x-9.x (the CUDA occupancy calculator's
#               register allocation unit size)


def regs(n: int) -> int:
    return -(-n // REG_UNIT)


def dims(v, vector: bool):
    """A grid / block as its three dimensions when both sides have them (Codex: [2, 4, 1] is not [4, 2, 1]), else
    its size (a launch table records sizes only)."""
    if vector:
        return tuple(v)
    return v[0] * v[1] * v[2] if isinstance(v, list) else int(v)


def diff(plan: dict, launches: dict) -> list[str]:
    vec = all(isinstance(x["grid"], list) for x in launches["slots"])
    full = [full_slot(x["kernel"]) and full_slot(y["kernel"])  # both carry one (Codex s5p1 r3 #1)
            for x, y in zip(plan["launches"], launches["slots"], strict=False)]
    full += [True] * (max(len(plan["launches"]), len(launches["slots"])) - len(full))
    a = [(kernel(x["kernel"], f), dims(x["grid"], vec), dims(x["block"], vec), regs(x["regs"]))
         for x, f in zip(plan["launches"], full, strict=False)]
    b = [(kernel(x["kernel"], f), dims(x["grid"], vec), dims(x["block"], vec), regs(x["regs"]))
         for x, f in zip(launches["slots"], full, strict=False)]
    out = [f"slot {i}: plan {x} != capture {y}" for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y]  # lengths compared below
    if len(a) != len(b):
        out.append(f"plan {len(a)} launches, capture {len(b)}")
    return out


def exact_regs(plan: dict, launches: dict) -> dict:
    """N5 E75: the launches whose CUPTI register count is not the plan's (ptxas) count; all_round_up = every one of them
    is the plan's count rounded up to the allocation unit; at_or_above_16 = those whose plan count is >= 16 (E75's
    hypothesis: CUPTI reports at least 16, so none)."""
    d = sorted({(base(x["kernel"]), x["regs"], y["regs"]) for x, y in zip(plan["launches"], launches["slots"], strict=False)
                if x["regs"] != y["regs"]})
    return {"differ": [list(t) for t in d], "all_round_up": all(c == regs(p) * REG_UNIT for _, p, c in d),
            "at_or_above_16": sum(p >= 16 for _, p, _ in d)}


def load(path: str) -> dict:
    if path.endswith(".sqlite"):
        import sqlite3

        from launch_table import tokens
        n = len(tokens(path)[0])  # whole passes, every one the same sequence (checked there)
        db = sqlite3.connect(path)
        try:
            q = ("select s.value, k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ, k.registersPerThread from "
                 "CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.demangledName order by k.start limit ?")
            rows = list(db.execute(q, (n,)))
        finally:
            db.close()
        return {"slots": [{"kernel": r[0], "grid": list(r[1:4]), "block": list(r[4:7]), "regs": r[7]} for r in rows]}
    return json.loads(Path(path).read_text())


def main(argv: list[str]) -> int:
    if argv[:1] == ["--exact-regs"]:
        print(json.dumps(exact_regs(json.loads(Path(argv[1]).read_text()), load(argv[2]))))
        return 0
    d = diff(json.loads(Path(argv[0]).read_text()), load(argv[1]))
    print("\n".join(d) if d else "plan == capture")
    return 1 if d else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
