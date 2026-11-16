#!/usr/bin/env python3
"""N35 KAT stage 1, gate (b): runtime.engine.FloatOracle(model, n_layers=4) against transformers' own modules on the
first four layers (three Gated DeltaNet + one gated attention) + final norm + head of KAT-Coder-V2.5-Dev, fp32,
teacher-forced logits at every position of three prompts. CPU only. Writes q35_gate_b.json beside this file.

THRESHOLDS, fixed before the run:
  T1  top-1 agreement at 100% of positions, except positions where the reference's top-2 logit gap is below
      10 x the prompt's measured max |logit difference| (those are counted and listed, not failed).
  T2  max |logit difference| <= 1e-3 x the logit range (max - min of the reference's logits); applied per position
      (the difference at a position against that position's range) and over the whole prompt.
  T3  the oracle's prefill-then-step logits against its own one-pass logits on one prompt: the same two bounds
      (top-1 identical at every stepped position, max |difference| <= 1e-3 x range); bit equality is reported only.
KL(reference || oracle) per position (mean, max) is reported, not gated.

Two interpreters, because the engine imports its CUDA extension (the CPU-only torch of the transformers >= 5.2 venv
cannot load it) and the repository's transformers pin has no qwen3_5_moe. One process at a time; the sides exchange
.npy files in a work directory outside the repository:
  W=<work dir>  M=<checkpoint dir>  (CUDA_VISIBLE_DEVICES="" and OMP_NUM_THREADS set for every step)
  <venv python> -P q35_gate_b.py tokens  $W $M     the three prompts -> token ids (tokenizers, tokenizer.json)
  <repo python> -P q35_gate_b.py oracle  $W $M     side 1: FloatOracle fp32, logits + prefill-then-step
  <venv python> -P q35_gate_b.py ref     $W $M     side 2: transformers fp32 (3 prompts), fp64 (the shortest)
  <venv python> -P q35_gate_b.py compare $W $M     the verdict -> q35_gate_b.json

Side 2 does not instantiate the model class: embeddings (nn.Embedding), each Qwen3_5MoeDecoderLayer 0-3 built on its
own as tests/test_q35_block_parity.build_ref_layer does, Qwen3_5MoeRMSNorm and the head (nn.Linear), wired as
Qwen3_5MoeTextModel.forward / Qwen3_5MoeForCausalLM wire them (causal mask on the attention layer, text-only
positions). Of a layer's 256 experts only those the reference's own router selects are read: the layer is first run
up to its router with empty experts, then filled, then run whole; a hook checks the whole run routes identically.
tests/q35_blocks_ref.py is not used on either side. The fp64 reference is fp64 end to end (ref_true_fp64).
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
N_LAYERS = 4
TOP1_GAP_MULT, MAX_ABS_REL = 10.0, 1e-3
STEP_PROMPT, FP64_PROMPT = "python", "shortest"

PY_BODY = '''    """Return the n-th Fibonacci number modulo m using fast doubling."""
    def pair(k):
        if k == 0:
            return 0, 1
        a, b = pair(k >> 1)
        c = a * ((2 * b - a) % m) % m
        d = (a * a + b * b) % m
        return (d, (c + d) % m) if k & 1 else (c, d)

    return pair(n)[0]
'''
ENGLISH = ("The lighthouse keeper had not spoken to another person in eleven days when the supply boat finally rounded "
           "the point. He watched it from the gallery, counting the crates lashed to its deck, and wondered whether the "
           "letter he had been waiting for since the spring would be among them, or whether the mainland had simply "
           "forgotten that the light still needed a man to tend it.")
USER_TURN = ("Write a Python function that merges two sorted lists into one sorted list without using the built-in "
             "sort, and explain its time complexity in one sentence. Keep the answer short and do not use any imports.")


def rss_gib(field="VmHWM"):
    for line in open("/proc/self/status"):
        if line.startswith(field + ":"):
            return int(line.split()[1]) / 2**20
    return float("nan")


def render_chat(model_dir):
    """The checkpoint's chat template on one user turn, as transformers renders it (sandboxed jinja2)."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise ValueError(msg)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)
    tpl = env.from_string((Path(model_dir) / "chat_template.jinja").read_text())
    return tpl.render(messages=[{"role": "user", "content": USER_TURN}], add_generation_prompt=True)


def cmd_tokens(work, model_dir):
    import tokenizers
    tok = tokenizers.Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    texts = {"python": PY_BODY, "english": ENGLISH, "chat": render_chat(model_dir)}
    out = {"tokenizers": tokenizers.__version__, "prompts": {}}
    for name, text in texts.items():
        ids = tok.encode(text, add_special_tokens=False).ids
        assert 40 <= len(ids) <= 120, (name, len(ids))
        out["prompts"][name] = {"text": text, "tokens": len(ids), "ids": ids}
    (work / "ids.json").write_text(json.dumps(out, indent=1) + "\n")
    print({k: v["tokens"] for k, v in out["prompts"].items()})


def load_ids(work):
    return {k: v["ids"] for k, v in json.loads((work / "ids.json").read_text())["prompts"].items()}


# ---- side 1: the oracle -------------------------------------------------------------------------------------------
def cmd_oracle(work, model_dir):
    sys.path.insert(0, str(REPO))
    import runtime.engine as E
    assert not torch.cuda.is_available(), "CPU only: run with CUDA_VISIBLE_DEVICES=''"
    ids, t0 = load_ids(work), time.time()
    eng = E.FloatOracle(model_dir, dtype=torch.float32, max_len=256, device="cpu", n_layers=N_LAYERS)
    meta = {"torch": torch.__version__, "threads": torch.get_num_threads(), "n_layers": eng.n_layers}
    with torch.no_grad():
        for name, seq in ids.items():
            lg = eng.forward(seq)
            assert lg.shape == (len(seq), eng.cfg.vocab) and bool(torch.isfinite(lg).all())
            np.save(work / f"oracle32_{name}.npy", lg.numpy())
            if name == STEP_PROMPT:
                one = lg.clone()
            del lg
        seq = ids[STEP_PROMPT]
        k = len(seq) // 2
        rows = [eng.prefill(seq[:k])] + [eng.decode(t) for t in seq[k:]]
        step = torch.stack(rows)                                   # positions k - 1 .. n - 1
        ref = one[k - 1:]
        rng = float(ref.max() - ref.min())
        d = float((step - ref).abs().max())
        meta["prefill_then_step"] = {
            "prompt": STEP_PROMPT, "prefill_tokens": k, "steps": len(seq) - k, "positions_compared": step.shape[0],
            "max_abs_diff": d, "logit_range": rng, "max_abs_over_range": d / rng, "bit_equal": bool(torch.equal(step, ref)),
            "top1_agree": int((step.argmax(-1) == ref.argmax(-1)).sum()), "top1_identical": bool(torch.equal(step.argmax(-1), ref.argmax(-1)))}
    meta["seconds"], meta["peak_rss_gib"] = round(time.time() - t0, 1), round(rss_gib(), 2)
    (work / "oracle_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(meta)


# ---- side 2: transformers' modules --------------------------------------------------------------------------------
def ref_logits(tp, lp, qb, cfg, seq, dtype, model_dir):
    mq, f64 = tp._mq(), dtype == torch.float64
    L = lp.LIBC
    info = {"experts_hit": [], "route_recheck_equal": []}
    with tp.ref_true_fp64(f64):
        rc = tp.ref_config(cfg)
        W = lp.PreadWeights(model_dir, dtype)
        emb = torch.nn.utils.skip_init(torch.nn.Embedding, rc.vocab_size, rc.hidden_size, rc.pad_token_id, dtype=dtype)
        emb.weight.data = W[qb.EMBED]
        x = emb(torch.tensor(seq)[None]).clone()                   # [1, n, hidden]
        W.close()
        del emb
        gc.collect()
        L.malloc_trim(0)
        n = len(seq)
        rot = mq.Qwen3_5MoeTextRotaryEmbedding(rc)
        pe = tp.ref_positions(rot, 0, n, x)
        for i in range(N_LAYERS):
            W, p = lp.PreadWeights(model_dir, dtype), qb.LAYER.format(i)
            layer = tp.build_ref_layer(rc, W, i, set())           # every tensor but the experts, which stay zero
            kind = cfg["layer_types"][i]
            amask = None if kind == "linear_attention" else tp.causal_mask(n, n, dtype)
            u = layer.input_layernorm(x)
            if kind == "linear_attention":
                mix = layer.linear_attn(hidden_states=u, cache_params=None, attention_mask=None)
            else:
                mix = layer.self_attn(hidden_states=u, position_embeddings=pe, attention_mask=amask, past_key_values=None)[0]
            idx = layer.mlp.gate(layer.post_attention_layernorm(x + mix))[2]
            hit, I = sorted(set(idx.flatten().tolist())), rc.moe_intermediate_size
            gu, dn = layer.mlp.experts.gate_up_proj.data, layer.mlp.experts.down_proj.data
            for e in hit:
                gu[e, :I], gu[e, I:] = W.read(f"{p}mlp.experts.{e}.gate_proj.weight"), W.read(f"{p}mlp.experts.{e}.up_proj.weight")
                dn[e] = W.read(f"{p}mlp.experts.{e}.down_proj.weight")
            seen = []
            h = layer.mlp.gate.register_forward_hook(lambda _m, _i, out, seen=seen: seen.append(out[2].clone()))
            x = layer(x, position_embeddings=pe, attention_mask=amask, past_key_values=None)
            x = (x[0] if isinstance(x, tuple) else x).clone()
            h.remove()
            info["experts_hit"].append(len(hit))
            info["route_recheck_equal"].append(bool(len(seen) == 1 and torch.equal(seen[0], idx)))
            assert info["route_recheck_equal"][-1], f"layer {i}: the whole pass routed differently from the probe"
            W.close()
            del layer, W, gu, dn
            gc.collect()
            L.malloc_trim(0)
        W = lp.PreadWeights(model_dir, dtype)
        norm = mq.Qwen3_5MoeRMSNorm(rc.hidden_size, eps=rc.rms_norm_eps)
        norm.weight.data = W[qb.FINAL_NORM]
        head = torch.nn.utils.skip_init(torch.nn.Linear, rc.hidden_size, rc.vocab_size, bias=False, dtype=dtype)
        head.weight.data = W[qb.HEAD]
        lg = head(norm(x))[0].clone()
        W.close()
        del head, norm, W
        gc.collect()
        L.malloc_trim(0)
    assert lg.dtype == dtype and bool(torch.isfinite(lg).all())
    return lg, info


def cmd_ref(work, model_dir):
    sys.path.insert(0, str(REPO / "tests"))
    sys.path.insert(0, str(HERE))
    import q35_blocks_ref as qb     # tensor-name constants only
    import q35_layer_parity as lp   # PreadWeights
    import test_q35_block_parity as tp
    tp.MODEL_DIR = model_dir
    ids, cfg, t0 = load_ids(work), json.loads((Path(model_dir) / "config.json").read_text())["text_config"], time.time()
    assert cfg["layer_types"][:N_LAYERS] == ["linear_attention"] * 3 + ["full_attention"]
    meta = {"torch": torch.__version__, "transformers": __import__("transformers").__version__,
            "threads": torch.get_num_threads(), "fp32": {}}
    with torch.no_grad():
        for name, seq in ids.items():
            lg, info = ref_logits(tp, lp, qb, cfg, seq, torch.float32, model_dir)
            np.save(work / f"ref32_{name}.npy", lg.numpy())
            meta["fp32"][name] = info
            del lg
            gc.collect()
        meta["peak_rss_gib_fp32"] = round(rss_gib(), 2)
        short = min(ids, key=lambda k: len(ids[k]))
        avail = int(next(ln for ln in open("/proc/meminfo") if ln.startswith("MemAvailable")).split()[1]) / 2**20
        meta["fp64"] = {"prompt": short, "mem_available_gib_before": round(avail, 1)}
        if avail >= 14:  # the fp64 head is 3.8 GiB, its stored bf16 0.95 GiB, a layer's routed experts up to ~3 GiB
            lg, info = ref_logits(tp, lp, qb, cfg, ids[short], torch.float64, model_dir)
            np.save(work / f"ref64_{short}.npy", lg.numpy())
            meta["fp64"].update(info, done=True)
        else:
            meta["fp64"]["done"] = False
    meta["seconds"], meta["peak_rss_gib"] = round(time.time() - t0, 1), round(rss_gib(), 2)
    (work / "ref_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(meta)


# ---- the verdict --------------------------------------------------------------------------------------------------
def kl(ref, other):
    """KL(ref || other) per position, fp64."""
    a = torch.log_softmax(torch.from_numpy(ref).double(), -1)
    b = torch.log_softmax(torch.from_numpy(other).double(), -1)
    return (a.exp() * (a - b)).sum(-1)


def pair(ref, got):
    """got against ref, both [n, vocab]."""
    d = np.abs(got.astype(np.float64) - ref.astype(np.float64))
    D, rng = float(d.max()), float(ref.max() - ref.min())
    pos_rng = (ref.max(-1) - ref.min(-1)).astype(np.float64)
    top2 = np.partition(ref, -2, axis=-1)[:, -2:].astype(np.float64)
    gap = top2[:, 1] - top2[:, 0]
    agree = ref.argmax(-1) == got.argmax(-1)
    bad = np.flatnonzero(~agree)
    excused = [int(p) for p in bad if gap[p] < TOP1_GAP_MULT * D]
    k = kl(ref, got)
    r = {"positions": int(ref.shape[0]), "max_abs_diff": D, "logit_range": rng, "max_abs_over_range": D / rng,
         "max_abs_over_position_range": float((d.max(-1) / pos_rng).max()), "min_position_range": float(pos_rng.min()),
         "top1_agree": int(agree.sum()), "top1_disagree_positions": [int(p) for p in bad], "top1_excused_positions": excused,
         "min_ref_top2_gap": float(gap.min()), "near_tie_bound": TOP1_GAP_MULT * D,
         "positions_with_gap_below_bound": int((gap < TOP1_GAP_MULT * D).sum()),
         "kl_ref_oracle_mean": float(k.mean()), "kl_ref_oracle_max": float(k.max())}
    r["pass_top1"] = len(excused) == len(bad)
    r["pass_max_abs"] = bool(r["max_abs_over_range"] <= MAX_ABS_REL and r["max_abs_over_position_range"] <= MAX_ABS_REL)
    r["pass"] = bool(r["pass_top1"] and r["pass_max_abs"])
    return r


def cmd_compare(work, model_dir):
    toks = json.loads((work / "ids.json").read_text())
    om, rm = json.loads((work / "oracle_meta.json").read_text()), json.loads((work / "ref_meta.json").read_text())
    out = {"what": f"gate (b): FloatOracle(n_layers={N_LAYERS}) against transformers' modules, layers 0-{N_LAYERS - 1} + "
                   "final norm + head, fp32, teacher-forced logits at every position", "model": Path(model_dir).name,
           "label": "measured",
           "thresholds": {"top1": f"100% agreement except positions whose reference top-2 logit gap < {TOP1_GAP_MULT:g} x "
                                  "the prompt's measured max |logit difference|",
                          "max_abs": f"max |logit difference| <= {MAX_ABS_REL:g} x logit range, per position and per prompt",
                          "prefill_then_step": "same two bounds against the oracle's own one-pass logits; bit equality reported only"},
           "side1": {"what": "runtime.engine.FloatOracle fp32, CPU", **{k: om[k] for k in ("torch", "threads", "seconds", "peak_rss_gib")}},
           "side2": {"what": "transformers modules built one by one (embedding, 4 decoder layers, final norm, head), not the "
                             "model class; only the routed experts read", **{k: rm[k] for k in ("torch", "transformers", "threads", "seconds", "peak_rss_gib", "peak_rss_gib_fp32")}},
           "tokenizers": toks["tokenizers"], "prompts": {}}
    for name, p in toks["prompts"].items():
        ref, got = np.load(work / f"ref32_{name}.npy"), np.load(work / f"oracle32_{name}.npy")
        row = {"text": p["text"], "tokens": p["tokens"], "ids": p["ids"], **pair(ref, got), **rm["fp32"][name]}
        out["prompts"][name] = row
        del ref, got
    ps = om["prefill_then_step"]
    ps["pass"] = bool(ps["top1_identical"] and ps["max_abs_over_range"] <= MAX_ABS_REL)
    out["prefill_then_step"] = ps
    f = rm["fp64"]
    if f.get("done"):
        name = f["prompt"]
        r64, r32, o32 = (np.load(work / f"{k}_{name}.npy") for k in ("ref64", "ref32", "oracle32"))
        a, b = pair(r64, r32), pair(r64, o32)
        out["fp64"] = {"prompt": name, "what": "the reference in fp64 end to end (embedding, 4 layers, norm, head) on the shortest "
                                               "prompt; both fp32 results against it (KL is KL(ref64 || fp32 result))",
                       "ref32_vs_ref64": a, "oracle32_vs_ref64": b,
                       "ratio_oracle32_over_ref32_error": b["max_abs_diff"] / a["max_abs_diff"],
                       "experts_hit": f["experts_hit"], "mem_available_gib_before": f["mem_available_gib_before"]}
    else:
        out["fp64"] = {"skipped": True, "mem_available_gib_before": f["mem_available_gib_before"]}
    out["pass"] = bool(all(r["pass"] for r in out["prompts"].values()) and ps["pass"])
    (HERE / "q35_gate_b.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: {m: v[m] for m in ("tokens", "max_abs_diff", "logit_range", "max_abs_over_range", "max_abs_over_position_range",
                                               "top1_agree", "top1_disagree_positions", "kl_ref_oracle_mean", "kl_ref_oracle_max", "pass")}
                      for k, v in out["prompts"].items()}, indent=1))
    print(json.dumps({"prefill_then_step": ps, "fp64": {k: v for k, v in out["fp64"].items() if k != "what"}, "pass": out["pass"]}, indent=1))


def main():
    cmd, work, model_dir = sys.argv[1], Path(sys.argv[2]), os.path.abspath(sys.argv[3])
    assert work.is_dir() and REPO not in work.resolve().parents and work.resolve() != REPO, "the work directory lies outside the repository"
    {"tokens": cmd_tokens, "oracle": cmd_oracle, "ref": cmd_ref, "compare": cmd_compare}[cmd](work, model_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
