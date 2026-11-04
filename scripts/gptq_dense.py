#!/usr/bin/env python3
"""GPTQ for dense models (any family the engine supports), in Carthage's W4 format (w = scale * q + offset, q in
0..15, per-group asymmetric). The output file is loaded by CarthageEngine(model, expert_weights=<file>) — which takes
any linear found in it — and by `benchmarks/carthage_bench.py perplexity --prequant <file>`.

Projections listed in --w8 (default v, down: the served recipe) are left out of the file; the engine keeps them at W8.
Calibration: WikiText-2 *train* (the perplexity benchmark scores the test split). Non-sequential GPTQ: every layer's
Hessian H = X^T X comes from the full-precision model's activations, collected a few layers per pass so the Hessians
fit next to the fp16 model on a 4 GB GPU. The column algorithm is scripts/gptq_olmoe.py's gptq_batched.

    python3 scripts/gptq_dense.py Qwen/Qwen3-0.6B --group 64      # -> models/gptq/Qwen3-0.6B-w4g64.safetensors
"""
import argparse
import json
import importlib.util
import os
import sys
import time
from typing import Callable, Optional

import torch
from safetensors.torch import save_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime.engine import needs_remote_code, resolve_model_path  # noqa: E402
from runtime.qlinear import pack_w4  # noqa: E402

_spec = importlib.util.spec_from_file_location("gptq_olmoe", os.path.join(ROOT, "scripts", "gptq_olmoe.py"))
if _spec is None or _spec.loader is None:
    raise ImportError("scripts/gptq_olmoe.py not found")
_g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_g)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import gptq_v2 as _v2  # noqa: E402
T0 = time.time()


def log(msg: str):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


class _Stop(Exception):
    pass


def _stop(*_):  # forward pre-hook: the layers after the current range are not needed for this pass
    raise _Stop


def _hadamard64() -> torch.Tensor:
    h = torch.ones(1, 1)
    while h.shape[0] < 64:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / 8.0


# one Hessian per distinct input: q/k/v share the attention input, gate/up the MLP input
GROUPS = {"attn": ("q", "k", "v"), "o": ("o",), "mlp": ("gate", "up"), "down": ("down",)}
MOD = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
       "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj",
       "q_a": "self_attn.q_a_proj", "q_b": "self_attn.q_b_proj", "kv_a": "self_attn.kv_a_proj_with_mqa"}
# MLA (MiniCPM3, DeepSeek-V2): q_a / kv_a share the attention input, q_b reads the normed q latent; kv_b stays fp16
# in the engine (absorbed into attention), so it is not quantized here
MLA_GROUPS = {"attn": ("q_a", "kv_a"), "q_b": ("q_b",), "o": ("o",), "mlp": ("gate", "up"), "down": ("down",)}


def hessian_hooks(layers, lis, skip, H: dict) -> list:
    """Forward hooks accumulating X^T X of each distinct linear input of the given layers into H."""
    hooks = []
    for li in lis:
        for gname, members in GROUPS.items():
            if all(m in skip for m in members):
                continue
            lin = layers[li].get_submodule(MOD[members[0]])

            def hook(_m, inp, _o, key=(li, gname)):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                if key not in H:  # accumulate in place: the 7B's down_proj Hessian alone is 1.34 GB
                    H[key] = torch.zeros(x.shape[1], x.shape[1], device=x.device)
                H[key].addmm_(x.t(), x)
            hooks.append(lin.register_forward_hook(hook))
    return hooks


def quantize_layers(layers, H: dict, a, out: dict) -> int:
    """GPTQ every non-skipped linear whose input Hessian is in H {(layer, group): X^T X}; writes into out."""
    n = 0
    skip = set(x for x in a.w8.split(",") if x)
    for (li, gname), h in sorted(H.items()):
        for m in GROUPS[gname]:
            if m in skip:
                continue
            lin = layers[li].get_submodule(MOD[m])
            if lin.bias is not None and not a.allow_bias:
                raise SystemExit(f"{MOD[m]} has a bias: pass --allow-bias (the engine's pre-quantized loader and "
                                 "tools/convert_bpts.py take the bias from the source model)")
            # wide inputs (the 7B's down_proj: K = 18944, a 1.4 GB Hessian whose inverse needs ~3x that) are solved on
            # the CPU; the GPU collected the Hessian
            dev = "cpu" if h.shape[0] > a.gpu_max_k else "cuda"
            W = lin.weight.detach().to(dev).float()  # [N, K]
            Hm = h.to(dev) / a.nseq
            if a.hadamard:  # y = x W^T = (x R)(W R)^T: quantize W R against the rotated inputs' Hessian R^T H R
                R = _hadamard64().to(W.device)
                nb = W.shape[1] // 64
                W = (W.view(W.shape[0], nb, 64) @ R).view_as(W)
                Hm = torch.einsum("ba,ibjc,cd->iajd", R, Hm.view(nb, 64, nb, 64), R).reshape(Hm.shape)
            name = f"model.layers.{li}.{MOD[m]}"
            bits = a.bits_map.get(m, a.bits)
            if bits != 4 or a.act_order or a.mse:  # step 5.2d variant (scripts/gptq_v2.py)
                # W8: the engine's symmetric format (int8 codes, no offsets: tools/patch_w8_cbin.py writes them)
                q, s, o = _v2.gptq(W, Hm.clone(), a.group, bits, a.act_order, a.mse, name=f"layer {li} {MOD[m]}",
                                   sym=bits == 8)
                q, s, o = q[None], s[None], (None if o is None else o[None])
                out[name + ".qcodes"] = q[0].t().contiguous().cpu()  # [K, N] codes, w = s * q (+ off)
            else:
                q, s, o = _g.gptq_batched(W[None], Hm[None].clone(), a.group, name=f"layer {li} {MOD[m]}")
            del Hm
            if bits == 4:
                out[name + ".qweight"] = pack_w4(q[0].t().contiguous()).cpu()
            out[name + ".scales"] = s[0].cpu()
            if o is not None:
                out[name + ".offsets"] = o[0].cpu()
            if a.sequential:  # later layers calibrate on this layer's QUANTISED output: write W_deq (unrotated) back
                g = a.group
                wq = q[0].float() * s[0].float().repeat_interleave(g, 0).t().to(q.device)  # [N, K], rotated basis
                if o is not None:
                    wq = wq + o[0].float().repeat_interleave(g, 0).t().to(q.device)
                if a.hadamard:
                    R = _hadamard64().to(wq.device)
                    wq = (wq.view(wq.shape[0], -1, 64) @ R).view_as(wq)  # R symmetric orthonormal: W R R = W
                lin.weight.data.copy_(wq.to(lin.weight.dtype).to(lin.weight.device))
            n += 1
    return n


def smallest_window(cfg) -> Optional[int]:
    """The smallest sliding window any layer uses, or None (N5 G2). transformers configs name it sliding_window, gated
    by use_sliding_window (Qwen2) or by per-layer layer_types (Gemma 2 / 3, transformers 4.56)."""
    w = getattr(cfg, "sliding_window", None)
    if not w or getattr(cfg, "use_sliding_window", True) is False:
        return None
    types = getattr(cfg, "layer_types", None)
    if types is not None and "sliding_attention" not in types:
        return None
    return int(w)


def check_window(cfg, seqlen: int) -> None:
    """stream_layers reuses layer 0's mask and rotary arguments for every layer: exact only while the calibration
    length does not exceed any layer's sliding window (else a windowed and a full layer need different masks)."""
    w = smallest_window(cfg)
    if w is not None and seqlen > w:
        sys.exit(f"refused: --seqlen {seqlen} exceeds the model's sliding_window {w}; streaming GPTQ reuses layer 0's "
                 f"mask for every layer, which is exact only up to the window (use --seqlen {w} or less)")


def stream_layers(model, layers, embed, seqs, skip, a, out: dict, materialize) -> int:
    """Layer by layer with only that layer on the GPU: capture the first layer's inputs (and the keyword arguments
    the model passes it: rotary tables, mask) once, then run each layer on the stored inputs, collecting its Hessians,
    and keep its full-precision outputs as the next layer's inputs (non-sequential GPTQ, as in the batched mode).
    Reusing layer 0's keyword arguments for every layer is exact while the calibration length does not exceed any
    sliding window (512 here; Gemma 2/3 windows are 4096 / 512)."""
    check_window(model.config, len(seqs[0]))  # N5 G2: before any layer runs
    captured = []

    def catch(_m, args, kwargs):
        captured.append([args[0].detach().cpu(), kwargs])
        raise _Stop
    h0 = layers[0].register_forward_pre_hook(catch, with_kwargs=True)
    with torch.no_grad():
        for i in range(0, len(seqs), 8):
            try:
                model(inputs_embeds=embed(torch.tensor(seqs[i:i + 8])).cuda(), use_cache=False)
            except _Stop:
                pass
    h0.remove()
    n = 0
    for li, layer in enumerate(layers):
        if a.layers and li >= a.layers:
            break
        materialize(f"model.layers.{li}.", "cuda")  # only this layer's weights exist, on the GPU
        H = {}
        hooks = hessian_hooks(layers, [li], skip, H)
        with torch.no_grad():
            for c in captured:
                y = layer(c[0].cuda(), **c[1])
                c[0] = (y[0] if isinstance(y, tuple) else y).detach().cpu()
        for h in hooks:
            h.remove()
        for k in H:  # CPU-solved Hessians leave the GPU now (the 7B's down_proj: 1.4 GB) so the GPU solves fit
            if H[k].shape[0] > a.gpu_max_k:
                H[k] = H[k].cpu()
        torch.cuda.empty_cache()
        n += quantize_layers(layers, H, a, out)
        layer.to("meta")  # free it again
        del H
        torch.cuda.empty_cache()
        log(f"layer {li}: quantized ({n} matrices so far)")
    if a.head:  # GPTQ for the output head: Hessian of the final-normed hidden states (never rotated)
        name = "model.embed_tokens" if getattr(model.config, "tie_word_embeddings", False) else "lm_head"
        if name == "lm_head":
            materialize("lm_head.", "cpu")
        # tied: the input embedding holds the data (the output-embedding parameter is still a meta placeholder here)
        Wh = (model.get_input_embeddings() if name == "model.embed_tokens" else model.get_output_embeddings()).weight
        Wh = Wh.detach().cpu()  # [V, K]
        K = Wh.shape[1]
        Hh = torch.zeros(K, K, dtype=torch.float32, device="cuda")
        with torch.no_grad():
            for c in captured:
                x = model.model.norm(c[0].cuda()).float().reshape(-1, K)
                Hh += x.t() @ x
        qs, ss, os_ = [], [], []
        for r0 in range(0, Wh.shape[0], a.head_chunk):  # output rows are independent in GPTQ: chunks fit the GPU
            Wc = Wh[r0:r0 + a.head_chunk].float().cuda()
            if a.bits == 8:  # the engine's symmetric W8 head (tools/patch_w8_cbin.py)
                Q, sc, _ = _v2.gptq(Wc, Hh.clone(), a.group, 8, name=f"{name} rows {r0}", sym=True)
                qs.append(Q.cpu()); ss.append(sc.cpu())
            else:
                Q, sc, of = _g.gptq_batched(Wc[None], Hh[None].clone(), a.group, name=f"{name} rows {r0}")
                qs.append(Q[0].cpu()); ss.append(sc[0].cpu()); os_.append(of[0].cpu())
            del Q, sc, Wc
            torch.cuda.empty_cache()
        if a.bits == 8:
            out[name + ".qcodes"] = torch.cat(qs).t().contiguous()  # [K, V] int8
        else:
            out[name + ".qweight"] = pack_w4(torch.cat(qs).t().contiguous())  # [K/8, V]
            out[name + ".offsets"] = torch.cat(os_, 1)
        out[name + ".scales"] = torch.cat(ss, 1)
        n += 1
        log(f"{name}: quantized (GPTQ W{8 if a.bits == 8 else 4} head, {Wh.shape[0]} rows)")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--nseq", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--w8", default="v,down", help="projections left to the engine at W8")
    ap.add_argument("--layers-per-pass", type=int, default=7)
    ap.add_argument("--out", default=None)
    ap.add_argument("--hadamard", action="store_true",
                    help="quantize W R (64-wide block Hadamard along the inputs); the runtime rotates activations")
    ap.add_argument("--allow-bias", action="store_true", help="keep going past biased linears (BPTS converter)")
    ap.add_argument("--head", action="store_true", help="also GPTQ the output head at W4, or W8 with --bits 8 (--stream only)")
    ap.add_argument("--head-chunk", type=int, default=16384, help="head rows per GPU chunk")
    ap.add_argument("--gpu-max-k", type=int, default=8192, help="GPTQ solves for wider inputs run on the CPU")
    ap.add_argument("--stream", action="store_true",
                    help="one decoder layer on the GPU at a time (models whose fp16 layers do not fit, ~1.5B+)")
    ap.add_argument("--layers", type=int, default=0, help="stop after this many layers (diagnostics; --stream)")
    ap.add_argument("--bits", type=int, default=4, help="code width (5.2d: 5 / 6 write .qcodes only; 8: symmetric int8 .qcodes + .scales)")
    ap.add_argument("--bits-map", default="", help="per-projection code width, e.g. down=6,gate=5 (5.2d)")
    ap.add_argument("--act-order", action="store_true", help="act-order with static groups (scripts/gptq_v2.py)")
    ap.add_argument("--sequential", action="store_true",
                    help="Hessians of later layers from the already-quantised earlier layers (use --layers-per-pass 1)")
    ap.add_argument("--mse", action="store_true", help="MSE-searched group range (scripts/gptq_v2.py)")
    ap.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16",
                    help="calibration dtype (bf16 for Gemma, whose activations exceed the fp16 range)")
    a = ap.parse_args()
    a.bits_map = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.bits_map.split(",") if kv}
    if a.head and not a.stream:
        ap.error("--head needs --stream")
    if a.head and a.layers:
        ap.error("--head with --layers would fit the head to states propagated through only part of the model")
    if a.sequential and a.stream:  # stream_layers propagates each layer's full-precision output (non-sequential)
        ap.error("--sequential is not implemented for --stream")
    if a.sequential and a.layers_per_pass != 1:  # a pass collects all its Hessians before quantising any of its layers
        ap.error("--sequential needs --layers-per-pass 1")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = resolve_model_path(a.model)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=needs_remote_code(path))
    from transformers import AutoConfig
    mcfg = AutoConfig.from_pretrained(path, trust_remote_code=needs_remote_code(path))
    if getattr(mcfg, "kv_lora_rank", None):
        GROUPS.clear()
        GROUPS.update(MLA_GROUPS)
        if not getattr(mcfg, "q_lora_rank", None):  # DeepSeek-V2-Lite: a direct q_proj
            GROUPS["attn"] = ("q", "kv_a")
            del GROUPS["q_b"]
    seqs = _g.calibration_ids(tok, a.nseq, a.seqlen)
    # only the decoder layers, final norm and rotary tables go to the GPU: the embedding table (e.g. 128k x 2048 =
    # 0.5 GB for Llama 3.2) stays in RAM and the passes feed embeddings; the head is never reached
    dt = torch.bfloat16 if a.dtype == "bf16" else torch.float16
    materialize: Optional[Callable[[str, str], None]] = None  # set in streaming mode
    if a.stream:  # lazily: the model skeleton on "meta", weights loaded from the checkpoint as each part is needed
        import json as _json
        from accelerate import init_empty_weights
        from accelerate.utils import set_module_tensor_to_device
        from safetensors import safe_open
        with init_empty_weights():  # buffers (rotary tables) stay real
            model = AutoModelForCausalLM.from_config(mcfg, torch_dtype=dt, trust_remote_code=needs_remote_code(path)).eval()
        idx = os.path.join(path, "model.safetensors.index.json")
        where = (_json.load(open(idx))["weight_map"] if os.path.exists(idx)
                 else {k: "model.safetensors" for k in safe_open(os.path.join(path, "model.safetensors"), "pt").keys()})
        handles = {}

        def _materialize(prefix: str, device: str) -> None:
            for name, _ in list(model.named_parameters()):
                if name.startswith(prefix) and name in where:
                    f = os.path.join(path, where[name])
                    if f not in handles:
                        handles[f] = safe_open(f, "pt", device="cpu")
                    set_module_tensor_to_device(model, name, device, value=handles[f].get_tensor(name).to(dt))
            for name, b in list(model.named_buffers()):  # per-layer rotary tables (MiniCPM3) go along
                if name.startswith(prefix) and b.device.type != "meta":
                    set_module_tensor_to_device(model, name, device, value=b)
        materialize = _materialize
        materialize("model.embed_tokens.", "cpu")
        materialize("model.norm.", "cuda")
    else:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dt, trust_remote_code=needs_remote_code(path)).eval()
    embed = model.get_input_embeddings()
    if getattr(mcfg, "scale_emb", 1) != 1:  # MiniCPM3 scales embeddings only when it looks them up itself
        base, sc = embed, mcfg.scale_emb
        embed = lambda ids: base(ids) * sc  # noqa: E731
    for m in ((() if a.stream else (model.model.layers,)) + (model.model.norm, getattr(model.model, "rotary_emb", None),
                                                              getattr(model.model, "rotary_emb_local", None))):
        if m is not None:
            m.cuda()
    layers = model.model.layers
    skip = set(x for x in a.w8.split(",") if x)
    if a.sequential and skip:  # the engine runs these at W8 (symmetric RTN of the rotated weight): calibrate against it
        from runtime.qlinear import quantize_weight, dequantize_weight
        for layer in layers:
            for m in skip:
                lin = layer.get_submodule(MOD[m])
                W = lin.weight.detach().cuda().float()
                R = _hadamard64().to(W.device)
                Wr = (W.view(W.shape[0], -1, 64) @ R).view_as(W) if a.hadamard else W
                qw, sc, _ = quantize_weight(Wr, 8, a.group)
                wq = dequantize_weight(qw, sc, None, 8, a.group).t()
                if a.hadamard:
                    wq = (wq.reshape(wq.shape[0], -1, 64) @ R).reshape(wq.shape)
                lin.weight.data.copy_(wq.to(lin.weight.dtype))
    out, n_done = {}, 0
    if a.stream:
        n_done = stream_layers(model, layers, embed, seqs, skip, a, out, materialize)
    for l0 in (range(0, len(layers), a.layers_per_pass) if not a.stream else ()):
        l1 = min(len(layers), l0 + a.layers_per_pass)
        H = {}
        hooks = hessian_hooks(layers, range(l0, l1), skip, H)
        # stop right after the last layer of this range (never reach the vocab-sized head: 8 x 512 x 152k logits)
        stop = (layers[l1] if l1 < len(layers) else model.model.norm).register_forward_pre_hook(_stop)
        with torch.no_grad():
            for i in range(0, len(seqs), 8):
                try:
                    model(inputs_embeds=embed(torch.tensor(seqs[i:i + 8])).cuda())
                except _Stop:
                    pass
        for h in hooks:
            h.remove()
        stop.remove()
        log(f"layers {l0}-{l1 - 1}: Hessians from {len(seqs)} x {a.seqlen} tokens")
        n_done += quantize_layers(layers, H, a, out)
        del H
        torch.cuda.empty_cache()
        log(f"layers {l0}-{l1 - 1}: quantized ({n_done} matrices so far)")
    width = f"w{a.bits}g{a.group}" + "".join(f"-{k}{v}" for k, v in sorted(a.bits_map.items()))  # e.g. w4g64-down6
    dst = a.out or os.path.join(ROOT, "models", "gptq", f"{a.model.split('/')[-1]}-{width}.safetensors")
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    save_file(out, dst, metadata={"bits": str(a.bits), "act_order": str(int(a.act_order)), "mse": str(int(a.mse)), "sequential": str(int(a.sequential)), "bits_map": json.dumps(a.bits_map), "nseq": str(a.nseq), "group": str(a.group), "source": a.model, "w8": a.w8,
                                  "hadamard": "64" if a.hadamard else "0"})
    log(f"wrote {dst}: {n_done} matrices")


if __name__ == "__main__":
    main()
