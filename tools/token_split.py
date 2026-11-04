"""Per-token decode time split into attention and everything else (N5 D8), from a tools/profile_decode.py nsys capture
(decodeprof mode: only the decode tokens are inside the capture range).

  python3 tools/token_split.py PROFILE_PREFIX [LAYERS]  -> PREFIX.split.json + a table

Reads PREFIX.kernels.csv (nsys cuda_gpu_kern_sum) and PREFIX.log (decodeprof's {"tokens", "ms_per_token"} line).
Attention kernels are the ones named by research/n5/dispatch.json's attention entries (the one selection table), so a
new attention kernel is classified once, where it is registered. Per token:
  wall_ms       decodeprof's measured wall time per token (outside nsys timing)
  attn_ms       attention kernels (the quantiser fused into DT1 / AS1 counts as attention)
  rest_ms       every other kernel
  gap_ms        wall - attn - rest (launch gaps, graph replay, host time)
  nonattn_ms    rest + gap: D8's measured non-attention term
  api           CUDA runtime calls per token inside the capture, by name (from PREFIX.sqlite when present): the exact
                class of D9 - graph launches, copies and syncs per token are counted, not timed
  alloc_calls   cudaMalloc* / cudaFree* / cudaHostAlloc* calls inside the decode tokens: "nothing is allocated per
                token" (G47) is this == 0
  cv            per kernel: the largest StdDev / Avg over its instances (D9's kernel-level noise floor; one kernel
                name with several shapes widens it, so it is an upper bound)
A kernel family never seen in the table is reported by name (unclassified counts as rest), so nothing is dropped."""
import csv
import json
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def attention_kernels(table=ROOT / "research/n5/dispatch.json"):
    names = set()
    for e in json.loads(Path(table).read_text())["entries"]:
        if e["op"] == "attention":
            names |= set(re.findall(r"\b([a-z0-9_]+_kernel)\b", e["kernel"]))
            names |= set(re.findall(r"\b(mla2_[a-z0-9_]+)\b", e["kernel"]))
    return names


def base(name):
    """'void ns::f<6, false>(args)' -> 'f'; nsys writes the anonymous namespace as '<unnamed>::' (E19)."""
    n = name.replace("(anonymous namespace)::", "").replace("<unnamed>::", "").strip()  # both nsys spellings (E19)
    n = n[5:] if n.startswith("void ") else n
    return re.split(r"[<(]", n, maxsplit=1)[0].strip().split("::")[-1]


def kernel_rows(path):
    text = Path(path).read_text()
    i = text.index("Time (%),")  # nsys prints progress lines before the CSV header
    return [(base(r["Name"]), float(r["Total Time (ns)"]), int(r["Instances"]), float(r["Avg (ns)"]), float(r["StdDev (ns)"]))
            for r in csv.DictReader(text[i:].splitlines())]


def api_calls(path):
    """{runtime API name without its _vNNNN suffix: calls} inside the capture range (nsys exports only the range)."""
    db = sqlite3.connect(path)
    try:
        q = ("select s.value, count(*) from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId = s.id "
             "group by s.value")
        return {re.sub(r"_v\d+$", "", n): c for n, c in db.execute(q)}
    finally:
        db.close()


def decodeprof_line(path):
    for line in Path(path).read_text().splitlines():
        if line.startswith("{") and '"ms_per_token"' in line:
            return json.loads(line)
    raise ValueError(f"{path}: no decodeprof result line")


def split(prefix, layers=None):
    rows = kernel_rows(prefix + ".kernels.csv")
    dp = decodeprof_line(prefix + ".log")
    tok, attn = dp["tokens"], attention_kernels()
    per, cv = {}, {}
    for name, ns, n, avg, sd in rows:
        a = per.setdefault(name, [0.0, 0])
        a[0] += ns
        a[1] += n
        cv[name] = max(cv.get(name, 0.0), sd / avg if avg else 0.0)  # D9: spread over instances (same shape in every layer)
    attn_ms = sum(ns for name, (ns, _) in per.items() if name in attn) / 1e6 / tok
    rest_ms = sum(ns for name, (ns, _) in per.items() if name not in attn) / 1e6 / tok
    out = {"context": dp.get("context"), "tokens": tok, "wall_ms": dp["ms_per_token"], "attn_ms": attn_ms,
           "rest_ms": rest_ms, "gap_ms": dp["ms_per_token"] - attn_ms - rest_ms,
           "attention_kernels": sorted(n for n in per if n in attn),
           "kernels": {n: {"ms_per_token": ns / 1e6 / tok, "per_token": c / tok, "cv": cv[n]} for n, (ns, c) in sorted(per.items())}}
    out["nonattn_ms"] = out["rest_ms"] + out["gap_ms"]
    if Path(prefix + ".sqlite").exists():
        api = api_calls(prefix + ".sqlite")
        out["api"] = {n: c / tok for n, c in sorted(api.items())}
        out["alloc_calls"] = sum(c for n, c in api.items() if n.startswith(("cudaMalloc", "cudaFree", "cudaHostAlloc")))
        out["graph_launches_per_token"] = api.get("cudaGraphLaunch", 0) / tok
    if layers:
        out["attn_us_per_layer"] = attn_ms * 1e3 / int(layers)
    return out


def main(argv):
    if len(argv) not in (2, 3):
        sys.exit(__doc__)
    s = split(argv[1], argv[2] if len(argv) == 3 else None)
    Path(argv[1] + ".split.json").write_text(json.dumps(s, indent=1) + "\n")
    print(f"context {s['context']}, {s['tokens']} tokens: wall {s['wall_ms']:.3f} ms = attention {s['attn_ms']:.3f}"
          f" + rest {s['rest_ms']:.3f} + gaps {s['gap_ms']:.3f}")
    print("attention kernels: " + ", ".join(s["attention_kernels"]))
    if "api" in s:
        print(f"per token: {s['graph_launches_per_token']:g} graph launches, allocation calls in the window: "
              f"{s['alloc_calls']}; " + ", ".join(f"{n} {c:g}" for n, c in s["api"].items()))
    for n, k in sorted(s["kernels"].items(), key=lambda kv: -kv[1]["ms_per_token"])[:12]:
        print(f"  {k['ms_per_token']:8.4f} ms  x{k['per_token']:5.1f}  cv {k['cv']:6.2%}  {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
