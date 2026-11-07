#!/usr/bin/env python3
"""N5 H28: a launch plan (build/carthage-native plan MODEL ROWS) against an nsys capture's per-token launch table
(tools/launch_table.py's .launches.json), slot by slot: kernel (base name), grid size, block size, registers.

  python3 tools/plan_vs_capture.py PLAN.json LAUNCHES.json   -> exit 1 on any difference, printed

The capture's names are truncated at the template list (nsys's short names), so kernels compare by base name. Registers
compare in allocation units: CUPTI reports the eagerly launched argmax kernels at 16 where ptxas / cudaFuncGetAttributes
give 14 and 12 (graph nodes match exactly; N5 E75), and occupancy depends only on the allocated count."""
import json
import re
import sys
from pathlib import Path


def base(name: str) -> str:
    return re.sub(r"^void ", "", name).split("<")[0].split("(")[0].strip()


REG_UNIT = 8  # registers per thread per allocation unit: 256 per warp on cc 5.x-9.x (the CUDA occupancy calculator's
#               register allocation unit size)


def regs(n: int) -> int:
    return -(-n // REG_UNIT)


def prod(v) -> int:
    return v[0] * v[1] * v[2] if isinstance(v, list) else int(v)


def diff(plan: dict, launches: dict) -> list[str]:
    a = [(base(x["kernel"]), prod(x["grid"]), prod(x["block"]), regs(x["regs"])) for x in plan["launches"]]
    b = [(base(x["kernel"]), prod(x["grid"]), prod(x["block"]), regs(x["regs"])) for x in launches["slots"]]
    out = [f"slot {i}: plan {x} != capture {y}" for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y]  # lengths compared below
    if len(a) != len(b):
        out.append(f"plan {len(a)} launches, capture {len(b)}")
    return out


def main(argv: list[str]) -> int:
    d = diff(json.loads(Path(argv[0]).read_text()), json.loads(Path(argv[1]).read_text()))
    print("\n".join(d) if d else "plan == capture")
    return 1 if d else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
