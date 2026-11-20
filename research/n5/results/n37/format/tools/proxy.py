"""Per class, the output-error energy of each candidate quantiser relative to the min-max W4 g128 one, on the bf16
weights: eps = sum_k b_k (w - w^)^2 / sum_k b_k w^2 summed over a class's rows, b = the calibration's half-B input
moments (scoring), the search weighted by half A (so the estimate is not scored on the data that weighted it).

    CUDA_VISIBLE_DEVICES= nice -n 19 python3 proxy.py IMP_A.pt IMP_B.pt OUT.json [--threads 8]
"""
import json
import sys
import time
from pathlib import Path

import torch

WT = Path("/var/tmp/kat_format/wt")
sys.path[:0] = [str(WT), str(WT / "tools")]
import convert_q35 as C  # noqa: E402
from runtime.engine import FloatCheckpoint  # noqa: E402
from runtime.qlinear import dequantize_weight, quantize_weight  # noqa: E402

MODEL = "/models/carthage-archive/models/KAT-Coder-V2.5-Dev"
VARIANTS = {"mm128": (4, 128, False), "s128": (4, 128, True), "mm64": (4, 64, False), "s64": (4, 64, True), "w8": (8, 128, False)}
EXPERT_SAMPLE = 6  # experts per layer: e = (43 j + 7 li) mod 256


def main() -> int:
    ia, ib, out = C.Importance(sys.argv[1]), C.Importance(sys.argv[2]), Path(sys.argv[3])
    torch.set_num_threads(int(sys.argv[sys.argv.index("--threads") + 1]) if "--threads" in sys.argv else 8)
    ck = FloatCheckpoint(MODEL)
    cfg = C.ModelConfig.from_dir(MODEL)
    dn = cfg.deltanet_layers
    acc: dict = {}
    t0 = time.time()

    def add(cls: str, W: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> None:
        W = W.float()
        den = float((W * W * b).sum())
        r = acc.setdefault(cls, {"den": 0.0, "n_tensors": 0, **{v: 0.0 for v in VARIANTS}})
        r["den"] += den
        r["n_tensors"] += 1
        for v, (bits, g, s) in VARIANTS.items():
            if W.shape[1] % g:
                continue
            for n0 in range(0, W.shape[0], 4096):
                w = W[n0:n0 + 4096]
                deq = dequantize_weight(*quantize_weight(w, bits, g, imp=a if s else None, search=s), bits, g).t()
                r[v] += float(((deq - w) ** 2 * b).sum())

    with torch.no_grad():
        for li in range(cfg.layers):
            p = f"model.layers.{li}."
            if dn[li]:
                lin = [("dn_qkv", "linear_attn.in_proj_qkv.weight"), ("dn_z", "linear_attn.in_proj_z.weight"),
                       ("dn_out", "linear_attn.out_proj.weight")]
            else:
                lin = [("q_proj", "self_attn.q_proj.weight"), ("k", "self_attn.k_proj.weight"),
                       ("v", "self_attn.v_proj.weight"), ("o", "self_attn.o_proj.weight")]
            lin += [("shared", f"mlp.shared_expert.{m}_proj.weight") for m in C.PARTS]
            for cls, name in lin:
                W = ck.get(p + name)
                add(cls, W, ia.dense(p + name, W.shape[1]), ib.dense(p + name, W.shape[1]))
            for j in range(EXPERT_SAMPLE):
                e = (43 * j + 7 * li) % cfg.num_experts
                for m in C.PARTS:
                    W = ck.get(f"{p}mlp.experts.{e}.{m}_proj.weight")
                    K = W.shape[1]
                    add("experts_" + m, W, ia.expert(li, e, m, K, cfg.num_experts), ib.expert(li, e, m, K, cfg.num_experts))
            print(f"layer {li} {time.time() - t0:.0f} s", flush=True)
        W = ck.get("lm_head.weight")
        add("head", W, ia.dense("lm_head.weight", W.shape[1]), ib.dense("lm_head.weight", W.shape[1]))
    res = {c: {"eps": {v: r[v] / r["den"] for v in VARIANTS}, "ratio_to_mm128": {v: r[v] / r["mm128"] for v in VARIANTS},
               "n_tensors": r["n_tensors"]} for c, r in acc.items()}
    out.write_text(json.dumps({"what": "relative output-error energy per class (half-B moments), search weighted by half A",
                               "label": "calc on the bf16 weights", "seconds": round(time.time() - t0), "classes": res}, indent=1) + "\n")
    for c, r in res.items():
        print(c, " ".join(f"{v}={x:.3f}" for v, x in r["ratio_to_mm128"].items()), f"eps128={r['eps']['mm128']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
