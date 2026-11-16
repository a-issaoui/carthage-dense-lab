#!/usr/bin/env python3
"""N35 KAT routing study: several runs' sequences and routings joined into one sample (G490's 10-task sample).

    python3 -P q35_route_merge.py seqs   OUT.json SEQS.json[:TASK,TASK...] [SEQS.json[:...] ...]
    python3 -P q35_route_merge.py routes OUT_DIR SUFFIX SEQS_ALL.json ROUTES.npz RUN.json [ROUTES.npz RUN.json ...]

seqs: the named sequences of each q35_route_build.py output, in the order given (all of a file when no task is
named), each stamped with the E2E-2 run it came from. Every sequence must carry the same prefix tokens (the same
client, tools, system prompt and variant text): q35_route_stats.py counts the prefix once.
routes: the routings of q35_route.py runs concatenated along the token axis, in SEQS_ALL's order, as
OUT_DIR/routes<SUFFIX>.npz + run<SUFFIX>.json. A sequence's routing does not depend on the other sequences of its
run (each is its own pass from position 0), so a routing computed in an earlier run is reused, not recomputed; the
token ids of every sequence are checked against SEQS_ALL. Stored as q35_route.py stores them (uint8 ids, fp32
weights) unless Q35_COMPACT=1 (weights and the four per-row scalars as float16).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROW_KEYS = ("idx", "w", "gap_p", "gap_logit", "p8", "raw_mass")


def cmd_seqs(out_path: str, specs: list[str]) -> int:
    out: dict = {"runs": {}, "sequences": {}}
    prefix = None
    for spec in specs:
        path, _, names = spec.partition(":")
        s = json.loads(Path(path).read_text())
        for k in ("variant", "tokenizers", "rendering", "system_join"):
            assert out.setdefault(k, s[k]) == s[k], f"{path}: another {k}"
        for name in names.split(",") if names else list(s["sequences"]):
            q = s["sequences"][name]
            assert name not in out["sequences"], f"{name} twice: one sequence per E2E-2 task"
            pre = q["ids"][:q["prefix_tokens"]]
            prefix = prefix or pre
            assert pre == prefix, f"{name}: another prefix"
            out["sequences"][name] = {**q, "run": q.get("run", s.get("run"))}
            out["runs"][name] = out["sequences"][name]["run"]
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    print({n: (q["run"], q["tokens"], q["output_tokens"]) for n, q in out["sequences"].items()})
    return 0


def cmd_routes(out_dir: str, suffix: str, seqs_path: str, pairs: list[str]) -> int:
    seqs = json.loads(Path(seqs_path).read_text())
    have: dict = {}
    metas = []
    for npz, run in zip(pairs[::2], pairs[1::2], strict=True):
        z, meta = np.load(npz), json.loads(Path(run).read_text())
        metas.append(meta)
        for s, name in enumerate(str(n) for n in z["names"]):
            m = z["seq"] == s
            have[name] = {**{k: z[k][:, m] for k in ROW_KEYS}, "part": z["part"][m], "token": z["token"][m]}
    names = list(seqs["sequences"])
    for n in names:
        q = seqs["sequences"][n]
        assert np.array_equal(have[n]["token"], np.array(q["ids"], np.int32)), f"{n}: the routed tokens are not the sequence's"
        assert np.array_equal(have[n]["part"], np.array(q["part"], np.uint8)), f"{n}: parts differ"
    compact = os.environ.get("Q35_COMPACT") == "1"
    store = {k: np.concatenate([have[n][k] for n in names], axis=1) for k in ROW_KEYS}
    if compact:
        store = {k: (v if k == "idx" else v.astype(np.float16)) for k, v in store.items()}
    out = Path(out_dir)
    np.savez_compressed(out / f"routes{suffix}.npz", **store,
                        seq=np.concatenate([np.full(len(have[n]["token"]), i, np.uint8) for i, n in enumerate(names)]),
                        part=np.concatenate([have[n]["part"] for n in names]),
                        token=np.concatenate([have[n]["token"] for n in names]), names=np.array(names),
                        runs=np.array([seqs["runs"][n] for n in names]))
    first = metas[0]
    meta = {**{k: first[k] for k in ("what", "label", "model", "oracle", "layers", "k", "experts", "threads", "torch")},
            "sequences": {n: {**next(m["sequences"][n] for m in metas if n in m["sequences"]), "run": seqs["runs"][n]} for n in names},
            "tokens": int(store["idx"].shape[1]),
            "topk9_first8_differs_rows": sum(m["topk9_first8_differs_rows"] for m in metas),
            "oracle_runs": [{"sequences": list(m["sequences"]), "tokens": m["tokens"], "seconds": m["seconds"],
                             "peak_rss_gib": m["peak_rss_gib"], "load1_first_last": [m["layer_log"][0]["load1"], m["layer_log"][-1]["load1"]]}
                            for m in metas],
            "seconds": round(sum(m["seconds"] for m in metas), 1), "peak_rss_gib": max(m["peak_rss_gib"] for m in metas),
            "stored": "idx uint8; weights and row scalars " + ("float16 (Q35_COMPACT)" if compact else "float32"),
            "npz_bytes": (out / f"routes{suffix}.npz").stat().st_size}
    (out / f"run{suffix}.json").write_text(json.dumps(meta, indent=1) + "\n")
    print({k: v for k, v in meta.items() if k not in ("what", "sequences")})
    return 0


def main() -> int:
    if sys.argv[1] == "seqs":
        return cmd_seqs(sys.argv[2], sys.argv[3:])
    if sys.argv[1] == "routes":
        return cmd_routes(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    raise SystemExit(f"unknown command {sys.argv[1]}")


if __name__ == "__main__":
    sys.exit(main())
