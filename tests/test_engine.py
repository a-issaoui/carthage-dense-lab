"""Engine correctness: quality vs HF FP16, and incremental decode (KV cache + graph) vs full-sequence forward.
Runs against every supported model present in the local HF cache; skips models that are not downloaded."""
import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

MODELS = ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]  # T1: the Coder-0.5B weights are gone (2026-10-13)
TEXT = ("def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    a, b = 0, 1\n"
        "    for _ in range(n):\n        a, b = b, a + b\n    return a\n\n"
        "The capital of Australia is Canberra. Apollo 11 landed on the Moon in 1969. 17 * 23 = 391.\n") * 3


def local(model_id: str) -> str:
    """The directory the runtime itself loads (models/<name> first): since the 2026-10-13 storage cleanup the HF cache
    snapshots hold only config files, so a bare repo id would load no tokenizer / weights."""
    from runtime.engine import resolve_model_path
    return resolve_model_path(model_id)


def _complete_safetensors(path: str) -> bool:
    """A safetensors file is complete when it is at least as long as its header says (8-byte length + JSON header +
    the end offset of its last tensor). The server module that provided this check is not part of the standalone
    tree; importing it made every case here skip silently."""
    import json
    import os
    import struct
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
    except (OSError, ValueError, struct.error):
        return False
    end = max((v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"), default=0)
    return size >= 8 + n + end


def cached(model_id: str) -> bool:
    """Every weight shard present and complete (a partial / in-progress download must not count)."""
    try:
        import json
        import os
        from runtime.engine import resolve_model_path
        p = resolve_model_path(model_id)
        idx = os.path.join(p, "model.safetensors.index.json")
        if os.path.exists(idx):
            with open(idx) as f:
                shards = sorted(set(json.load(f)["weight_map"].values()))
        else:
            shards = ["model.safetensors"]
        return all(_complete_safetensors(os.path.join(p, s)) for s in shards)
    except Exception:
        return False


def check_close(lg: torch.Tensor, ref: torch.Tensor, pos: int) -> float:
    """Coarse sanity bound between two *quantized* evaluations of the same position. They legitimately differ by
    INT8 activation-rounding noise (typically cos 0.97-0.999), so this only catches gross breakage; exact
    correctness of the cache / RoPE / attention path is asserted by test_exact_decode_with_reference_math."""
    c = F.cosine_similarity(lg, ref, dim=0).item()
    assert c > 0.9, f"cosine {c:.4f} at position {pos}"
    return c


@pytest.fixture(scope="module", params=[m for m in MODELS if cached(m)] or [pytest.param(None, marks=pytest.mark.skip)])
def model_id(request):
    return request.param


@pytest.fixture(scope="module")
def fp16_ref(model_id):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(local(model_id), local_files_only=True)
    ids = tok(TEXT).input_ids
    # reference on CPU in fp32: exact, and keeps VRAM free (a 1.5B fp16 model alone is ~3.1 GB)
    m = AutoModelForCausalLM.from_pretrained(local(model_id), dtype=torch.float32, local_files_only=True).eval()
    with torch.no_grad():
        logits = m(torch.tensor([ids])).logits[0].float()
    del m
    torch.cuda.empty_cache()
    return ids, logits


@pytest.mark.parametrize("bits,max_ppl_ratio,min_agree", [(8, 1.05, 0.90), (4, 1.25, 0.75)])
def test_quality_vs_fp16(model_id, fp16_ref, bits, max_ppl_ratio, min_agree, make_engine):
    ids, ref = fp16_ref
    eng = make_engine(model_id, bits=bits, max_len=1024)
    with torch.inference_mode():
        lg = eng._forward(torch.tensor(ids, device="cuda"), 0).cpu()
    tgt = torch.tensor(ids[1:])
    ppl = torch.exp(F.cross_entropy(lg[:-1], tgt)).item()
    ppl_ref = torch.exp(F.cross_entropy(ref[:-1], tgt)).item()
    agree = (lg.argmax(-1) == ref.argmax(-1)).float().mean().item()
    assert ppl / ppl_ref < max_ppl_ratio, f"ppl {ppl:.2f} vs fp16 {ppl_ref:.2f}"
    assert agree > min_agree, f"top-1 agreement {agree:.3f}"


@pytest.mark.parametrize("graph", [False, True])
def test_quantized_decode_sanity(model_id, graph, make_engine):
    from transformers import AutoTokenizer
    ids = AutoTokenizer.from_pretrained(local(model_id), local_files_only=True)(TEXT).input_ids[:80]
    eng = make_engine(model_id, bits=8, max_len=256, use_cuda_graph=graph)
    with torch.inference_mode():
        full = eng._forward(torch.tensor(ids, device="cuda"), 0).float()
    eng.reset()
    eng.prefill(ids[:50], chunk=16)  # exercises chunked prefill too
    cos = []
    for i in range(50, len(ids)):
        lg = eng.decode(ids[i]).float()
        cos.append(check_close(lg, full[i], i))
    # a positional/cache bug shows up as low or steadily decaying similarity; int8 rounding noise does not
    # measured noise floor: mean cos ~0.998 on 0.5B, ~0.984 on 1.5B (activation outliers up to ~4e3 in a few
    # down_proj inputs make per-token INT8 noisier; the fp32 ablation shows A8 still costs only ~2% perplexity)
    assert sum(cos) / len(cos) > 0.97, f"mean cosine {sum(cos)/len(cos):.4f}"


@pytest.mark.parametrize("graph", [False, True])
def test_exact_decode_with_reference_math(model_id, graph, monkeypatch, make_engine):
    """With activation quantization removed, incremental decode must reproduce the full forward almost exactly.
    This catches off-by-one RoPE / KV-cache indexing bugs that hide inside INT8 noise."""
    import runtime.engine as E
    from transformers import AutoTokenizer
    monkeypatch.setattr(E, "REFERENCE_MATH", True)
    if graph and "0.5B" not in model_id:
        # graph capture keeps every fp32-dequantized weight alive at once (GBs for >1B models); the graph wiring
        # is model-independent and is covered by the 0.5B run, the head_dim kernels by test_qlinear.py
        pytest.skip("reference-math graph capture only fits for small models")
    ids = AutoTokenizer.from_pretrained(local(model_id), local_files_only=True)(TEXT).input_ids[:70]
    eng = make_engine(model_id, bits=8, max_len=128, use_cuda_graph=graph)
    with torch.inference_mode():
        full = eng._forward(torch.tensor(ids, device="cuda"), 0).float()
    eng.reset()
    eng.prefill(ids[:40], chunk=16)
    for i in range(40, len(ids)):
        lg = eng.decode(ids[i]).float()
        kl = F.kl_div(F.log_softmax(lg, -1), F.log_softmax(full[i], -1), log_target=True, reduction="sum").item()
        assert kl < 1e-3, f"KL {kl:.5f} at position {i}"


def test_verify_and_rollback(model_id, make_engine):
    """Speculative verification of k tokens must equal k sequential decode steps, and rollback must be exact."""
    from transformers import AutoTokenizer
    ids = AutoTokenizer.from_pretrained(local(model_id), local_files_only=True)(TEXT).input_ids[:60]
    eng = make_engine(model_id, bits=8, max_len=256, use_cuda_graph=True)
    eng.prefill(ids[:40])
    bad = [ids[40], 1234, 5678, 91011]
    eng.verify(bad)
    eng.rollback(41)  # keep only the first (correct) token
    ver = eng.verify(ids[41:50])
    eng.reset()
    eng.prefill(ids[:41])
    for j, t in enumerate(ids[41:50]):
        check_close(eng.decode(t).float(), ver[j].float(), 41 + j)


def test_streamed_layers_match_resident(model_id, make_engine):
    """Layers streamed from pinned host RAM run the same kernels on the same weights: logits must be identical."""
    from transformers import AutoTokenizer
    ids = AutoTokenizer.from_pretrained(local(model_id), local_files_only=True)(TEXT).input_ids[:64]
    t = torch.tensor(ids, device="cuda")
    res = make_engine(model_id, bits=4, max_len=128, use_cuda_graph=False)
    with torch.inference_mode():
        ref = res._forward(t, 0).float().cpu()
    res.reset()
    res.prefill(ids[:40])
    ref_dec = [res.decode(ids[i]).float().cpu() for i in range(40, 48)]
    res.__dict__.clear()
    torch.cuda.empty_cache()
    st = make_engine(model_id, bits=4, max_len=128, vram_budget_mb=torch.cuda.memory_allocated() / 2**20 + 450)
    assert len(st.streamed) >= st.cfg.layers // 2, f"only {len(st.streamed)} layers streamed"
    with torch.inference_mode():
        out = st._forward(t, 0).float().cpu()
    assert torch.equal(out, ref)
    # incremental decode through the streamed path matches resident decode exactly too
    st.reset()
    st.prefill(ids[:40])
    for j, i in enumerate(range(40, 48)):
        assert torch.equal(st.decode(ids[i]).float().cpu(), ref_dec[j])


def test_tree_verify_matches_sequential_paths(model_id, make_engine, monkeypatch):
    """Each tree node must see exactly its ancestors: its logits equal a plain pass over its own path, and after
    committing a branch, decoding continues as if only that branch had been processed."""
    import runtime.engine as E
    from transformers import AutoTokenizer
    monkeypatch.setattr(E, "REFERENCE_MATH", True)
    ids = AutoTokenizer.from_pretrained(local(model_id), local_files_only=True)(TEXT).input_ids[:40]
    eng = make_engine(model_id, bits=8, max_len=128, use_cuda_graph=False)
    cur, a1, a2, b1, b2, nxt = ids[30:36]
    #        0    1   2   3   4       tree: cur -> a1 -> a2 ; cur -> b1 -> b2
    tree = [cur, a1, a2, b1, b2]
    parents = [-1, 0, 1, 0, 3]

    def kl(p, q):
        return F.kl_div(F.log_softmax(p.float(), -1), F.log_softmax(q.float(), -1), log_target=True,
                        reduction="sum").item()

    eng.prefill(ids[:30])
    lt = eng.verify_tree(tree, parents).float()
    eng.rollback(30)
    ref_a = eng.verify([cur, a1, a2]).float()
    eng.rollback(30)
    ref_b = eng.verify([cur, b1, b2]).float()
    assert kl(lt[0], ref_a[0]) < 1e-3 and kl(lt[2], ref_a[2]) < 1e-3
    assert kl(lt[3], ref_b[1]) < 1e-3 and kl(lt[4], ref_b[2]) < 1e-3
    # commit branch b (non-contiguous slots 0,3,4) and keep decoding
    eng.rollback(30)
    eng.verify_tree(tree, parents)
    eng.commit_path([0, 3, 4])
    assert eng.seq_len == 33
    after = eng.decode(nxt).float()
    eng.rollback(30)
    ref = eng.verify([cur, b1, b2, nxt]).float()[3]
    assert kl(after, ref) < 1e-3


def test_draft_chain_graph_equals_stepwise_decode(model_id, make_engine):
    """The single-launch k-step graph must produce exactly what k separate (graph) decode calls produce."""
    from transformers import AutoTokenizer
    if "0.5B" not in model_id:
        pytest.skip("draft models are small; one model is enough")
    ids = AutoTokenizer.from_pretrained(local(model_id), local_files_only=True)(TEXT).input_ids[:40]
    eng = make_engine(model_id, bits=4, max_len=256, use_cuda_graph=True)
    for k in (1, 3, 6):
        eng.reset()
        eng.prefill(ids[:30])
        props, alts = eng.draft_chain(ids[30], k)
        assert eng.seq_len == 30 + k
        eng.reset()
        eng.prefill(ids[:30])
        tok, ref_p, ref_a = ids[30], [], []
        for _ in range(k):
            top = eng.decode(tok).topk(2).indices.tolist()
            ref_p.append(top[0]); ref_a.append(top[1]); tok = top[0]
        assert (props, alts) == (ref_p, ref_a), k


@pytest.mark.parametrize("cpu_share", [1.0, 0.5])
def test_cpu_layers_match_resident(model_id, make_engine, cpu_share):
    """Layers computed on the CPU (AVX2 kernel, same W4 weights) must reproduce the resident engine's logits up to
    float accumulation order, alone (cpu_share=1) or mixed with PCIe-streamed layers (0.5)."""
    from transformers import AutoTokenizer
    ids = AutoTokenizer.from_pretrained(local(model_id), local_files_only=True)(TEXT).input_ids[:64]
    t = torch.tensor(ids, device="cuda")
    res = make_engine(model_id, bits=4, max_len=128, use_cuda_graph=False)
    with torch.inference_mode():
        ref = res._forward(t, 0).float().cpu()
    res.__dict__.clear()
    torch.cuda.empty_cache()
    eng = make_engine(model_id, bits=4, max_len=128, cpu_share=cpu_share,
                      vram_budget_mb=torch.cuda.memory_allocated() / 2**20 + 450)
    assert len(eng.cpu_layers) >= 3, (eng.cpu_layers, eng.streamed)
    if cpu_share < 1:
        assert eng.streamed, "expected a mix of CPU and PCIe-streamed layers"
    with torch.inference_mode():
        out = eng._forward(t, 0).float().cpu()
    # Each CPU projection matches the GPU kernel to ~1e-6 (tests/test_qlinear.py, and cos 1.000000 on real
    # activations), but not bit-for-bit; over many layers such differences flip INT8 roundings downstream, giving
    # the same ~0.998 mean cosine seen between any two numerically different quantized paths (e.g. GEMV vs GEMM).
    # So the meaningful check is model quality: perplexity must match the resident engine's within 1%, while a
    # layout/ordering bug would wreck it. A loose per-token cosine floor catches gross errors.
    tgt = torch.tensor(ids[1:])
    ppl_ref = torch.exp(F.cross_entropy(ref[:-1], tgt)).item()
    ppl = torch.exp(F.cross_entropy(out[:-1], tgt)).item()
    assert abs(ppl / ppl_ref - 1) < 0.01, (ppl, ppl_ref)
    assert F.cosine_similarity(out, ref, dim=-1).min().item() > 0.9
    eng.reset()
    eng.prefill(ids[:40])
    lg = eng.decode(ids[40]).float().cpu()
    assert F.cosine_similarity(lg, ref[40], dim=0).item() > 0.9


def test_streamed_layers_keep_the_fallback_group(model_id, make_engine):
    """Red-team 14.3: a linear whose input width the requested group does not divide is quantized with group 64
    (lin()), but the streaming slots were built with the requested group, so every streamed pass failed the kernel's
    group check. Group 512 does not divide Qwen2.5-1.5B's intermediate width 8960 (down_proj falls back to 64)."""
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(local(model_id), local_files_only=True)
    if c.intermediate_size % 512 == 0 and c.hidden_size % 512 == 0:
        pytest.skip("every projection width is a multiple of 512: no fallback group")
    ids = list(range(100, 132))
    t = torch.tensor(ids, device="cuda")
    res = make_engine(model_id, bits=4, group=512, max_len=128, use_cuda_graph=False)
    with torch.inference_mode():
        ref = res._forward(t, 0).float().cpu()
    res.__dict__.clear()
    torch.cuda.empty_cache()
    st = make_engine(model_id, bits=4, group=512, max_len=128,
                     vram_budget_mb=torch.cuda.memory_allocated() / 2**20 + 450)
    assert st.streamed
    with torch.inference_mode():
        out = st._forward(t, 0).float().cpu()
    assert torch.equal(out, ref)


def _bare_engine(**state):
    """An engine object with only the bookkeeping the argument checks below touch (no model is loaded)."""
    from runtime.engine import CarthageEngine
    eng = CarthageEngine.__new__(CarthageEngine)
    eng.__dict__.update(state)
    return eng


def test_commit_path_rejects_paths_that_skip_or_leave_the_tree():
    """Red-team 14.6: commit_path checked only index bounds; committing [0, 2] of the chain 0 -> 1 -> 2 kept node 2's
    KV (computed with node 1 as its parent) at the position after node 0."""
    for path in ([0, 2], [0, 1, 1], [0, 4], [0, 1, 4], [0, 3, 2]):  # chain 0 -> 1 -> 2, branch 0 -> 3 -> 4
        eng = _bare_engine(_tree=(10, 5, [7, 8, 9, 10, 11], [-1, 0, 1, 0, 3]))
        with pytest.raises(AssertionError, match="root-to-node"):
            eng.commit_path(path)


def test_prefill_cached_rejects_an_empty_prompt():
    """Red-team 14.8: [] computed a reusable prefix of -1 and failed inside rollback() instead of 'empty prompt'."""
    eng = _bare_engine(slot=0, tokens=[[1, 2]], lens=[2])
    with pytest.raises(ValueError, match="empty prompt"):
        eng.prefill_cached([])


@pytest.mark.parametrize("k", [0, -1])
def test_draft_chain_rejects_non_positive_k(k):
    """Red-team 14.9: k = 0 reached CUDA-graph capture of an empty chain (torch.stack([])); k < 0 shrank seq_len."""
    eng = _bare_engine(use_cuda_graph=True, streamed=[], max_len=128)
    with pytest.raises(ValueError, match="k must be >= 1"):
        eng.draft_chain(1, k)
