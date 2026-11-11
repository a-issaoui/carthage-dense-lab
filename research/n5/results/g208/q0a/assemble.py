"""N5 G208 Q0a: assemble the frozen baseline record (expected.json), the fp16 long-context record and SHA256SUMS.

expected.json: what every later G208 gate compares against - the two binaries' hashes (raw and nvcc-tag-normalised),
the input hashes, the session digests / tokens / VRAM (K3 and K0 at 10,240, LO 0), specplain, ppl 20 chunks and the
long-context fp16 windows (per-window mean NLL). ppllong_fp16_w10240.json is in tools/longctx_gate.py's record format
(corpora -> nll / argmax / items_sha256), so its delta() pairs a later KV8V run with it.
    python3 research/n5/results/g208/q0a/assemble.py
"""
import hashlib
import json
import re
from pathlib import Path

Q = Path(__file__).resolve().parent
ROOT = Q.parents[4]
W = 10240


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def norm_sha(p):
    return hashlib.sha256(re.sub(rb"tmpxft_[0-9a-f]{8}", b"tmpxft_XXXXXXXX", Path(p).read_bytes())).hexdigest()


def long_record():
    items = json.loads((Q / "items" / f"items_{W}.json").read_text())
    rec = {"tag": "g208_q0a_fp16_w10240", "binary": "build/carthage-bpts-g208meas",
           "binary_sha256": sha(ROOT / "build/carthage-bpts-g208meas"), "window": W, "score": 512,
           "environment": {"CARTHAGE_LO_CACHE_MB": "0", "CARTHAGE_DRAFT_TAU": "0.4", "OMP_WAIT_POLICY": "ACTIVE",
                           "OMP_NUM_THREADS": "10", "CARTHAGE_GATE_DIGEST": "1",
                           "CARTHAGE_ROPE_TABLE": "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.rope10240.bin"},
           "corpora": {}}
    for name, meta in items["corpora"].items():
        rows = []
        for a, z in ((1, 6), (7, 11), (12, 16)):
            f = Q / f"ppllong_fp16_{name}_{a}_{z}.jsonl"
            rows += [json.loads(line) for line in f.read_text().splitlines() if line.startswith("{")]
        if len(rows) != meta["windows"] or any(len(r["nll"]) != 512 or len(r["argmax"]) != 512 for r in rows):
            raise SystemExit(f"{name}: {len(rows)} windows, expected {meta['windows']} x 512")
        rec["corpora"][name] = {"nll": [r["nll"] for r in rows], "argmax": [r["argmax"] for r in rows],
                                "items_sha256": meta["sha256"]}
    return rec


def main():
    lr = long_record()
    (Q / "ppllong_fp16_w10240.json").write_text(json.dumps(lr) + "\n")
    sess = {}
    for k in (3, 0):
        for b in ("base", "meas"):
            s = json.loads((Q / f"session_k{k}_{b}.json").read_text())
            sess[f"K{k}_{b}"] = {x: s[x] for x in ("binary_sha256", "device_used_before_mib", "device_used_after_load_mib",
                                                    "process_after_load_mib", "device_peak_mib", "process_end_mib")}
            sess[f"K{k}_{b}"]["cases"] = [{x: c[x] for x in ("prompt_tokens", "n_tokens", "tokens_sha256",
                                                             "logits_fnv64")} for c in s["cases"]]
    ppl = {b: json.loads((Q / f"ppl20_{b}.log").read_text().strip().splitlines()[-1]) for b in ("base", "meas")}
    spec = {b: [ln for ln in (Q / f"specplain_{b}.log").read_text().splitlines() if ln.startswith(("case", "PASS",
                                                                                                    "FAIL"))]
            for b in ("base", "meas")}
    dry = [json.loads(ln) for ln in (Q / "ppllong_dry.jsonl").read_text().splitlines() if ln.startswith("{")][0]
    means = {n: [sum(x) / len(x) for x in c["nll"]] for n, c in lr["corpora"].items()}
    exp = {
        "binaries": {p: {"sha256": sha(ROOT / p), "sha256_tmpxft_masked": norm_sha(ROOT / p)}
                     for p in ("build/carthage-bpts-g208base", "build/libcarthage_bpts-g208base.so",
                               "build/carthage-bpts-g208meas")},
        "inputs": {p: sha(ROOT / p) for p in (
            "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin",
            "models/cbin/qwen2.5-7b-bpts-gptq-had.rope10240.bin", "models/cbin/qwen2.5-7b-bpts-gptq-had.rope8192.bin",
            "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.draftvocab.bin", "models/wikitext2-test.qwen25.i32",
            "data/wikitext2-test.raw", "data/carthage-source-eval.raw", "research/x5/results/l1_specplain_prompts.json",
            "reports/baselines/gsm8k_D_ids.json", "reports/baselines/gsm8k_C_ids.json")},
        "session_w10240_lo0": sess,
        "session_equal_base_meas": all(sess[f"K{k}_base"] | {"binary_sha256": 0} == sess[f"K{k}_meas"] |
                                       {"binary_sha256": 0} for k in (3, 0)),
        "k3_tokens_equal_k0": [a["tokens_sha256"] == b["tokens_sha256"] for a, b in
                               zip(sess["K3_base"]["cases"], sess["K0_base"]["cases"], strict=True)],
        "specplain_lo240_128_k3": spec["base"], "specplain_equal_base_meas": spec["base"] == spec["meas"],
        "ppl20_lo0": ppl["base"], "ppl20_equal_base_meas": ppl["base"] == ppl["meas"],
        "ppllong_fp16_w10240": {n: {"windows": len(m), "mean_nll": sum(m) / len(m), "per_window_mean_nll": m}
                                for n, m in means.items()},
        "ppllong_repeat_window0_equal_dry": dry["nll"] == lr["corpora"]["wt2"]["nll"][0]
                                             and dry["argmax"] == lr["corpora"]["wt2"]["argmax"][0],
    }
    (Q / "expected.json").write_text(json.dumps(exp, indent=1) + "\n")
    files = sorted(p for p in Q.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (Q / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(Q)}\n" for p in files))
    print(json.dumps({k: v for k, v in exp.items() if k not in ("binaries", "inputs", "session_w10240_lo0")}, indent=1)[:3000])


if __name__ == "__main__":
    main()
