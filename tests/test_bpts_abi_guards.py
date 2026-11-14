"""X5 pre-merge Codex review of the 7B engine (BPTS) and its C ABI: the loader refuses a .cbin whose required tensors are
missing or not the size their shape implies (instead of dereferencing them on the first prefill), the stream entry
points refuse a non-finite temperature, top_p outside (0, 1] when sampling and a negative max_new, and destroying a
batching handle while a request is in flight returns "engine closed" to that request (the handle is freed only after
the request has left). A tiny all-zero BPTS file drives the loader and argument checks; the 7B the in-flight destroy.
Needs the GPU and build/libcarthage_bpts.so; run under tools/measuring_lock.py run --."""
import json
import math
import os
import sys
import threading

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime import native_bpts  # noqa: E402
from gpu_child import in_child  # noqa: E402

CBIN = os.path.join(ROOT, "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin")
H, I, V, D = 128, 256, 256, 128  # one layer, one head: the smallest BPTS layout (k % 128, n % 32)


def tiny(path, mutate=None, hidden=H, heads=1, kv_heads=1, head_dim=D, rope_rows=64, intermediate=I):
    """A BPTS .cbin with every tensor the engine reads, all zeros, sized by the loader's rules; mutate(header) edits it.
    hidden / heads / kv_heads / head_dim: other attention shapes (N5 G208: the KV8V refusals need G 7, G 3, D 64);
    rope_rows: the RoPE table's rows = the largest max_len it loads (G274: prompts past one 256-row chunk);
    intermediate >= heads x head_dim when prompts run (the engine's staging buffers assume I x H is the largest linear:
    FIXES G309)."""
    cfg = {"hidden": hidden, "heads": heads, "kv_heads": kv_heads, "head_dim": head_dim, "intermediate": intermediate, "layers": 1,
           "vocab": V, "eps": 1e-6, "eos_token_ids": [], "hadamard": False}
    qo, ko = heads * head_dim, kv_heads * head_dim
    sizes = {"embed": V * hidden * 2, "final_norm": hidden * 2, "lm_head.qweight": hidden // 8 * V * 4,
             "lm_head.scales": hidden // 128 * V * 2, "lm_head.offsets": hidden // 128 * V * 2,
             "rope_cos": rope_rows * head_dim * 2, "rope_sin": rope_rows * head_dim * 2, "layers.0.in_norm": hidden * 2,
             "layers.0.post_norm": hidden * 2}
    linears = {}
    for name, n, k, bias in (("q", qo, hidden, True), ("k", ko, hidden, True), ("v", ko, hidden, True),
                             ("o", hidden, qo, False), ("gate", intermediate, hidden, False),
                             ("up", intermediate, hidden, False), ("down", hidden, intermediate, False)):
        p = f"layers.0.{name}"
        linears[p] = {"layout": "bpts", "group": 128, "n": n, "k": k, "has_bias": bias}
        sizes.update({p + ".hi": k * 3 // 32 * n * 4, p + ".lo": k * n // 8, p + ".scales": k // 128 * n * 2,
                      p + ".offsets": k // 128 * n * 2})
        if bias:
            sizes[p + ".bias"] = n * 2
    tensors, off = {}, 0
    for name, nb in sizes.items():
        tensors[name] = {"offset": off, "nbytes": nb, "dtype": "u8", "shape": [nb]}
        off += (nb + 255) // 256 * 256
    tensors["rope_cos"]["shape"] = tensors["rope_sin"]["shape"] = [rope_rows, head_dim]
    h = {"format": 1, "bpts": True, "config": cfg, "linears": linears, "tensors": tensors}
    if mutate:
        mutate(h)
    head = json.dumps(h).encode()
    start = 16 + len(head)
    pad = (256 - start % 256) % 256
    with open(path, "wb") as f:
        f.write(b"CBIN0001" + len(head).to_bytes(8, "little") + head + b"\0" * pad + b"\0" * off)
    return str(path)


def refused(path, match):
    with pytest.raises(RuntimeError, match=match):
        native_bpts.NativeBpts(path, max_len=64, lo_cache_mb=0)


@in_child
def test_the_tiny_layout_loads(tmp_path):
    e = native_bpts.NativeBpts(tiny(tmp_path / "ok.cbin"), max_len=64, lo_cache_mb=0)
    e.close()


@pytest.mark.parametrize("mutate,match", [
    (lambda h: h["tensors"].pop("embed"), "tensor embed is missing"),
    (lambda h: h["tensors"]["lm_head.qweight"].update(nbytes=h["tensors"]["lm_head.qweight"]["nbytes"] - 4),
     "tensor lm_head.qweight has"),
    (lambda h: h["tensors"]["layers.0.down.lo"].update(nbytes=1024), "tensor layers.0.down.lo has 1024 bytes"),
    (lambda h: h["tensors"].pop("layers.0.post_norm"), "tensor layers.0.post_norm is missing"),
    (lambda h: h["linears"]["layers.0.gate"].update(n=384), "linear layers.0.gate is 384 x 128, the config needs 256 x 128"),
    (lambda h: h["linears"].pop("layers.0.v"), "linear layers.0.v is missing"),
    (lambda h: h["tensors"]["rope_sin"].update(nbytes=1024), "tensor rope_sin has"),
    (lambda h: h["config"].update(heads=3, kv_heads=2), "config dimensions"),
])
@in_child
def test_malformed_files_are_refused_at_load(tmp_path, mutate, match):
    refused(tiny(tmp_path / "bad.cbin", mutate), match)


@pytest.mark.parametrize("change,match", [  # N5 G1: a feature the engine does not implement is refused, named
    ({"qk_norm": True}, "config qk_norm = true"),
    ({"windows": [4096]}, "config windows = a sliding window"),
    ({"attn_softcap": 50.0}, "config attn_softcap = 50"),
    ({"act": "gelu"}, "config act = gelu"),
    ({"norm_layout": "sandwich"}, "config norm_layout = sandwich"),
    ({"num_experts": 8}, "config num_experts = 8"),
    ({"tie_embeddings": True}, "config tie_embeddings = true"),
    ({"local_rope_theta": 10000.0}, "config local_rope_theta"),
    ({"head_dim": 96}, "config head_dim = 96"),
    ({"raw": {"rope_scaling": {"type": "yarn", "factor": 4.0}}}, "config raw.rope_scaling"),
    ({"a_new_feature": 1}, "config a_new_feature = \\(unknown key\\)"),
    # N5 G218: the keys the dense converter writes at their neutral value are refused when set
    ({"mlp_bias": True}, "config mlp_bias = true"),
    ({"o_bias": True}, "config o_bias = true"),
    ({"no_rope": True}, "config no_rope = true"),
    ({"moe_layers": [True]}, "config moe_layers = an MoE layer"),
    ({"mamba_layers": [0]}, "config mamba_layers = \\(set\\)"),
    ({"kv_lora_rank": 512}, "config kv_lora_rank = 512"),
    ({"ssm_heads": 8}, "config ssm_heads = 8"),
    ({"routed_scale": 2.5}, "config routed_scale = 2.5"),
    ({"qk_permute": "rotate_half"}, "config qk_permute = rotate_half"),
    ({"v_head_dim": 64}, "config v_head_dim = 64"),
    ({"ssm_dt_limit": [1.0, 2.0]}, "config ssm_dt_limit"),  # Codex G218 r1: every key is validated, kinds too
    ({"ssm_dt_limit": [0.0, 1e300]}, "config ssm_dt_limit"),  # Codex G218 r2: exactly [0, inf]
    ({"moe_layers": [1]}, "config moe_layers = an MoE layer"),
    ({"mamba_layers": True}, "config mamba_layers = \\(set\\)"),
    ({"mlp_bias": 1}, "config mlp_bias = \\(not false\\)"),
    ({"kv_lora_rank": "512"}, "config kv_lora_rank = \\(not 0\\)"),
])
@in_child
def test_unimplemented_features_are_refused_at_load(tmp_path, change, match):
    refused(tiny(tmp_path / "feat.cbin", lambda h: h["config"].update(change)), match)


# N5 G218: tools/convert.py's config at its neutral values (the 2026-11-10 7B requant's header): accepted
NEUTRAL = {"kv_lora_rank": 0, "mamba_layers": [], "mlp_bias": False, "moe_layers": [False], "no_rope": False,
           "o_bias": False, "q_lora_rank": 0, "qk_nope": 0, "qk_permute": "", "qk_rope": 0, "rope_interleave": False,
           "routed_scale": 1.0, "shared_expert": False, "ssm_conv": 0, "ssm_dt_limit": [0.0, math.inf], "ssm_dt_rank": 0,
           "ssm_groups": 0, "ssm_heads": 0, "ssm_inner": 0, "ssm_state": 0, "v_head_dim": 0}


@in_child
def test_the_converters_neutral_keys_load(tmp_path):
    for extra in (NEUTRAL, {"v_head_dim": D}):
        e = native_bpts.NativeBpts(tiny(tmp_path / "neutral.cbin", lambda h, x=extra: h["config"].update(x)),
                                   max_len=64, lo_cache_mb=0)
        e.close()


@in_child
def test_the_shipped_7b_config_passes_the_feature_check(tmp_path):
    """The real artifact's header (no tensor bytes): the feature check passes, the load then stops at the tensors."""
    assert os.path.exists(CBIN), f"missing {CBIN}"  # fail, not skip (ROADMAP V7)
    with open(CBIN, "rb") as f:
        magic, n = f.read(8), f.read(8)
        head = f.read(int.from_bytes(n, "little"))
    p = tmp_path / "header_only.cbin"
    p.write_bytes(magic + n + head + b"\0" * ((256 - (16 + len(head)) % 256) % 256))
    refused(str(p), "lies outside the file")


@in_child
def test_stream_arguments_are_checked(tmp_path):
    e = native_bpts.NativeBpts(tiny(tmp_path / "ok.cbin"), max_len=64, lo_cache_mb=0)
    try:
        for temperature, top_p in ((math.inf, 1.0), (math.nan, 1.0), (0.7, 1.5), (0.7, 0.0)):
            with pytest.raises(RuntimeError, match="temperature must be finite"):
                e.stream([1, 2, 3], 4, K=0, temperature=temperature, top_p=top_p)
        with pytest.raises(RuntimeError, match="bad arguments"):
            e.stream([1, 2, 3], -1, K=0)
        n, _ = e.stream([1, 2, 3], 4, K=0)  # greedy ignores top_p: the checks refuse nothing valid
        assert n == 4
    finally:
        e.close()


@in_child
def test_destroy_while_a_batched_request_is_in_flight():
    assert os.path.exists(CBIN), f"missing {CBIN}"  # fail, not skip (ROADMAP V7)
    os.environ.setdefault("CARTHAGE_DRAFT_TAU", "0.4")
    e = native_bpts.NativeBpts(CBIN, max_len=1024, lo_cache_mb=120, slots=2)
    started, res = threading.Event(), {}

    def run():
        try:
            res["n"] = e.stream(list(range(1000, 1040)), 900, K=3, on_token=lambda _t: started.set() or True)
        except RuntimeError as ex:
            res["err"] = str(ex)
    t = threading.Thread(target=run)
    t.start()
    assert started.wait(120), "no token"
    e.close()  # returns only after the request has left the handle
    t.join(60)
    assert not t.is_alive() and "engine closed" in res.get("err", ""), res
