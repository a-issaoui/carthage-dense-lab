#!/usr/bin/env python3
"""ROADMAP V2: the determinism matrix across processes, per KV cache format (provenance: gpu:tools/determinism_matrix.py,
dense paths only).

Classes: A bit-identical | B numerically different but deterministic (a different configuration, which reproduces
ITSELF bit-exactly) | D runtime nondeterminism (an identical configuration differs from itself).

Per KV format (FP16, KV8V, KV8; recommended launch flags), separate processes run `carthage-native detcheck`
(4 prompts x 4 rows of fp32 logits, plus its in-process axes), `detgen` (4 users x 256 greedy tokens on the serving
path, logits digest) and `detjoin` (staggered joins and a leave, against each user alone):
  ref, ref_again            process restart
  maxlen (x2)               KV allocation size (max_len 2304 -> 4096)
  threads1 (x2)             OMP_NUM_THREADS=1
  unbound (x2)              no OMP_PLACES / OMP_PROC_BIND

    python3 tools/measuring_lock.py run -- python3 tools/determinism_matrix.py run [--out DIR]
    python3 tools/determinism_matrix.py report [--out DIR]       # writes DIR/matrix.json + matrix.md, rc 1 on class D
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build/carthage-native"
MODEL = ROOT / "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin"
RECOMMENDED = {"CARTHAGE_PAIR_SILUFUSE": "1", "CARTHAGE_O_RESFUSE": "1", "CARTHAGE_D_RESFUSE": "1",
               "CARTHAGE_HEAD_ARGMAX": "1", "CARTHAGE_TRW1": "1"}
CACHES = {"fp16": {}, "kv8v": {"CARTHAGE_KV8V": "1"}, "kv8": {"CARTHAGE_KV8": "1"}}
VARIANTS = {"ref": {}, "maxlen": {"CARTHAGE_MAX_LEN": "4096"}, "threads1": {"OMP_NUM_THREADS": "1"},
            "unbound": {"_UNBIND": "1"}}
LABELS = {"maxlen": "max_len 2304 -> 4096", "threads1": "OMP threads default -> 1", "unbound": "threads bound -> unbound"}


def env_for(cache, extra):
    e = {k: v for k, v in os.environ.items()
         if not (k.startswith("CARTHAGE_") and k != "CARTHAGE_GPU_LOCK_HELD") and not k.startswith("OMP_")}
    if not extra.get("_UNBIND"):
        e.update(OMP_PLACES="cores", OMP_PROC_BIND="close")
    e.update(RECOMMENDED)
    e.update(CACHES[cache])
    e.update(CARTHAGE_MAX_LEN="2304", CARTHAGE_GATE_DIGEST="1")
    e.update({k: v for k, v in extra.items() if not k.startswith("_")})
    return e


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    for cache in CACHES:
        for v, extra in VARIANTS.items():
            for tag in (v, v + "_again"):
                env = env_for(cache, extra)
                p = lambda ext: str(out / f"{cache}.{tag}.{ext}")  # noqa: E731, B023
                for argv, log in ((["detcheck", str(MODEL), p("bin"), "4"], "detcheck.txt"),
                                  (["detgen", str(MODEL), p("gen.txt"), "256"], "detgen.log"),
                                  (["detjoin", str(MODEL), p("join.txt"), "128"], "detjoin.txt")):
                    r = subprocess.run([str(EXE), *argv], env=env, capture_output=True, text=True, timeout=1800)
                    Path(p(log)).write_text(r.stdout + r.stderr[-2000:])
                    if r.returncode:
                        raise SystemExit(f"{cache} {tag} {argv[0]}: rc {r.returncode}: {r.stderr[-500:]}")
                print(cache, tag, "done", flush=True)


DETCHECK_AXES = {"1_same_process_repeat", "3_batch_size_K_rows_vs_1_row", "4_batched_4_prompts",
                 "4_batched_4_prompts_reversed_order", "5a_prefill_chunk16_vs_chunk512",
                 "6_slot_mirrored_other_slots_busy", "7_other_rows_longer_contexts", "5b_eager_vs_graph"}
JOIN_AXES = {"8_staggered_joins_greedy_tokens", "8_staggered_joins_logits"}
CONFIG_AXES = {"5a_prefill_chunk16_vs_chunk512"}  # a configuration choice: class B when it reproduces bit-exactly


def same_bytes(a, b):
    return Path(a).read_bytes() == Path(b).read_bytes()


def axes(path, want):
    got = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith('{"axis"'):
            a = json.loads(line)
            if a["axis"] in got:
                raise SystemExit(f"{path}: axis {a['axis']} reported twice")
            got[a["axis"]] = a
    if set(got) != want:
        raise SystemExit(f"{path}: axes {sorted(got)}, expected {sorted(want)}")
    return got


def report(out):
    res, bad = {}, []
    L = ["# Determinism matrix (ROADMAP V2), measured", "",
         f"Model `{MODEL.name}`, recommended launch flags, `{EXE.relative_to(ROOT)}`. Classes: A bit-identical; "
         "B different but reproduces itself bit-exactly; D runtime nondeterminism. Across processes: detcheck fp32 "
         "logits (4 prompts x 4 rows, synthetic ids), detgen 4 users x 256 greedy tokens + logits digest, detjoin "
         "tokens; every process's in-process axes.", ""]
    tags = [t for v in VARIANTS for t in (v, v + "_again")]
    for cache in CACHES:
        f = lambda t, ext: out / f"{cache}.{t}.{ext}"  # noqa: E731, B023
        missing = [str(f(t, e)) for t in tags for e in ("bin", "gen.txt", "join.txt", "detcheck.txt", "detjoin.txt")
                   if not f(t, e).exists()]
        if missing:
            raise SystemExit(f"{cache}: missing outputs, rerun `run`: {missing[:3]}")
        same = lambda a, b: all(same_bytes(f(a, e), f(b, e)) for e in ("bin", "gen.txt", "join.txt"))  # noqa: E731, B023
        rows = [("process restart (identical configuration)", "A" if same("ref", "ref_again") else "D")]
        for v, label in LABELS.items():
            # a variant that does not reproduce itself is D even if one of its runs matches the reference
            rows.append((label, "D" if not same(v, v + "_again") else "A" if same("ref", v) else "B"))
        # in-process axes, from every process: A only if identical in all of them; the configuration axis is B when
        # it differs with the same variant digest in every process
        per = {t: {**axes(f(t, "detcheck.txt"), DETCHECK_AXES), **axes(f(t, "detjoin.txt"), JOIN_AXES)} for t in tags}
        for ax in sorted(DETCHECK_AXES | JOIN_AXES):
            runs = [per[t][ax] for t in tags]
            if all(r["identical"] for r in runs) and (ax not in JOIN_AXES or len({r.get("variant_fnv64") for r in runs}) == 1):
                cls = "A"  # detjoin's variant digest must also agree across processes (detcheck's: the .bin files)
            elif ax in CONFIG_AXES and len({r.get("variant_fnv64") for r in runs}) == 1 and runs[0].get("variant_fnv64"):
                cls = "B"
            else:
                cls = "D"
            rows.append((f"in-process: {ax}", cls))
        res[cache] = rows
        bad += [(cache, r) for r, c in rows if c == "D"]
        L += [f"## {cache}", "", "| axis | class |", "| --- | --- |"] + [f"| {r} | {c} |" for r, c in rows] + [""]
    (out / "matrix.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "matrix.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 1 if bad or set(res) != set(CACHES) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--out", type=Path, default=ROOT / "reports/determinism/matrix")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.out)
        return 0
    return report(a.out)


if __name__ == "__main__":
    sys.exit(main())
