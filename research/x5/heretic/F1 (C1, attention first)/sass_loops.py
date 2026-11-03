"""Static SASS loop census: per function, every loop (backward BRA) with instruction counts by pipe class.
usage: sass_loops.py <file.sass> <function-name-substring>
"""
import re
import sys
from collections import Counter

FMA = {"FFMA", "FMUL", "FADD", "IMAD", "HFMA2", "HMUL2", "HADD2"}  # FMA-pipe (fp32 + IMAD on Turing; half2 ops)


def cls(op, full):
    b = op.split(".")[0]
    if b in ("FFMA", "FMUL", "FADD"):
        return "fp32"
    if b == "IMAD":
        return "imad"
    if b in ("HADD2", "HMUL2", "HFMA2") or b in ("F2F", "I2F", "F2I"):
        return "conv"
    if b == "MUFU":
        return "mufu"
    if b == "LDS":
        return "lds" + (op.split(".")[1] if "." in op and op.split(".")[1] in ("64", "128", "U") else "32")
    if b == "STS":
        return "sts"
    if b in ("LDG", "STG", "LDL", "STL", "LD", "ST"):
        return "gmem"
    if b == "SHFL":
        return "shfl"
    if b in ("BRA", "BAR", "EXIT", "BSSY", "BSYNC", "WARPSYNC", "CALL", "RET", "NOP"):
        return "ctrl"
    return "alu"


def parse(path, fn):
    out, on = [], False
    for line in open(path):
        if "Function :" in line:
            on = fn in line
            continue
        if not on:
            continue
        m = re.match(r"\s+/\*([0-9a-f]{4,})\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)\s*([^;]*);", line)
        if m:
            out.append((int(m.group(1), 16), m.group(3), m.group(4)))
    return out


def loops(ins):
    res = []
    for a, op, args in ins:
        if op.startswith("BRA"):
            t = re.search(r"0x([0-9a-f]+)", args)
            if t and int(t.group(1), 16) <= a:
                res.append((int(t.group(1), 16), a))
    return res


if __name__ == "__main__":
    ins = parse(sys.argv[1], sys.argv[2])
    print(f"{len(ins)} instructions")
    for lo, hi in sorted(set(loops(ins))):
        body = [(op, args) for a, op, args in ins if lo <= a <= hi]
        c = Counter(cls(op, args) for op, args in body)
        print(f"loop 0x{lo:05x}-0x{hi:05x} n={len(body):4d} " + " ".join(f"{k}={v}" for k, v in sorted(c.items())))
