import sys, torch
sys.path.insert(0, ".")
from format_counterfactual import sym_int4, asym_group, had64
from safetensors import safe_open
torch.set_num_threads(8)
HF = "/home/anarchy/Dev/nvidia/models/hf/Qwen2.5-1.5B-Instruct/model.safetensors"
with safe_open(HF, "pt") as f:
    for nm in ["model.layers.14.mlp.down_proj.weight", "model.layers.14.self_attn.o_proj.weight", "model.layers.7.mlp.gate_proj.weight"]:
        w = f.get_tensor(nm).float(); N, K = w.shape
        out = {}
        # per-tensor symmetric
        a = w.abs().amax(); s = a / 7; q = sym_int4(w, a); d = (q - 8) * s
        out["pt_sym"] = (float(((d - w).norm() / w.norm())), float((q == 8).float().mean()))
        a = w.abs().amax(1, keepdim=True); s = a / 7; q = sym_int4(w, a); d = (q - 8) * s
        out["pc_sym"] = (float(((d - w).norm() / w.norm())), float((q == 8).float().mean()))
        for g in (64,):
            wg = w.reshape(N, K // g, g); lo, hi = wg.amin(-1, keepdim=True), wg.amax(-1, keepdim=True); s = (hi - lo) / 15
            q = asym_group(w, g); d = (q * s + lo).reshape(N, K)
            out[f"g{g}_asym"] = (float(((d - w).norm() / w.norm())), float((q == q.median()).float().mean()))
        print(nm, {k: (round(v[0], 4), round(v[1], 3)) for k, v in out.items()}, "(rel. Frobenius error, share of most common code)")
