# RU2 (C6 numerics half) CPU screen. Extends scratchpad c6_numerics.py.
# HF Qwen2.5-1.5B fp32 dense parent model (NOT the W4 artifact), CPU only.
# Prefix (positions < T-NQ) runs once with the engine-like baseline attention (q/K/V rounded to fp16, fp32 math);
# the last NQ positions (the multi-row verify rows) are then re-run from the KV cache in each mode, in all 28 layers,
# so attention-numerics errors propagate forward through layers and into the K/V of later verify rows.
# Modes:
#   base  : fp16-rounded q/K/V, fp32 attention math (reference = engine-like unmodified attention)
#   null4 : same inputs, fp32 math but blocked summation order (chains of 4 in fp32, then fp32 sum) - reorder-only null
#   c6_4 / c6_8 : q pre-scaled and rounded to fp16, fp16 fused-MAC chains of C terms per half2 lane for q.k and for
#                 p.V (p = exp(s-max) rounded to fp16), each chain result widened to fp32 and summed in fp32,
#                 softmax in fp32, divide by l in fp32.
# Fused-MAC emulation: acc16 = fp16(fp32(acc16 + exact product)); the product of two fp16 values is exact in fp32;
# the fp32 intermediate add can double-round only in rare exponent-spread ties (stated limitation).
import json, sys, math, os, time, torch
from transformers import AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

torch.set_num_threads(3)
MP = '/models/carthage-archive/models/Qwen2.5-1.5B-Instruct'
TR = '/home/anarchy/Dev/nvidia/research/x5/results/b1_traces_q15_B.json'
NQ = 64
OUT = sys.argv[1]
SMOKE = len(sys.argv) > 2 and sys.argv[2] == 'smoke'
STATE = {'mode': 'base', 'layer': 0, 'mx': {}}


def chain16(prods, C):
    # prods (..., C, X) exact fp32 products; fp16 fused chain over axis -2; returns fp32 chain results, max |partial|
    acc = prods[..., 0, :].half()
    mx = acc.abs().max().item()
    for j in range(1, C):
        acc = (acc.float() + prods[..., j, :]).half()
        mx = max(mx, acc.abs().max().item())
    return acc.float(), mx


def chain32(prods, C):
    acc = prods[..., 0, :].clone()
    for j in range(1, C):
        acc = acc + prods[..., j, :]
    return acc, 0.0


def rows_attn(qs, k, v, qpos, C, f16, KC=1 << 30):
    # qs (NQ, D) scaled query, k/v (T, D); returns (NQ, D), max partial q.k, max partial p.V, max |prod q.k|, nonfinite
    # Keys processed in chunks of KC (multiple of C) for cache locality; chain structure is unchanged.
    NQ_, D = qs.shape
    T = k.shape[0]
    ch = chain16 if f16 else chain32
    mqk = mprod = 0.0
    ss = []
    for a in range(0, T, KC):
        kc = k[a:a + KC]
        prods = qs[:, None, :] * kc[None, :, :]                               # (NQ, kc, D) exact
        mprod = max(mprod, prods.abs().max().item())
        acc, m_ = ch(prods.view(NQ_, kc.shape[0], D // (2 * C), C, 2), C)
        mqk = max(mqk, m_)
        ss.append(acc.sum(dim=(-1, -2)))                                       # fp32 sum of chain results
    s = torch.cat(ss, 1)
    s = s.masked_fill(torch.arange(T)[None, :] > qpos[:, None], float('-inf'))
    m = s.max(dim=1, keepdim=True).values
    p = torch.exp(s - m)
    l = p.sum(dim=1, keepdim=True)
    if f16:
        p = p.half().float()
    Tp = ((T + C - 1) // C) * C
    if Tp != T:
        p = torch.nn.functional.pad(p, (0, Tp - T))
        v = torch.nn.functional.pad(v, (0, 0, 0, Tp - T))
    o = torch.zeros(NQ_, D)
    mpv = 0.0
    for a in range(0, Tp, KC):
        pc, vc = p[:, a:a + KC], v[a:a + KC]
        prods2 = pc[:, :, None] * vc[None, :, :]                               # (NQ, kc, D)
        acc2, m_ = ch(prods2.view(NQ_, pc.shape[1] // C, C, D), C)
        mpv = max(mpv, m_)
        o += acc2.sum(dim=1)
    o = o / l
    nonfinite = int((~torch.isfinite(s.masked_fill(torch.isinf(s) & (s < 0), 0))).sum().item() + (~torch.isfinite(o)).sum().item())
    return o, mqk, mpv, mprod, nonfinite


def attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    B, H, Tq, D = query.shape
    KVH, Tk = key.shape[1], key.shape[2]
    g = H // KVH
    q16 = query.half().float()
    k16 = key.half().float().repeat_interleave(g, dim=1)
    v16 = value.half().float().repeat_interleave(g, dim=1)
    qpos = torch.arange(Tk - Tq, Tk)
    mode = STATE['mode']
    li = STATE['layer']
    if mode == 'base':
        s = torch.matmul(q16 * scaling, k16.transpose(-1, -2))
        s = s.masked_fill(torch.arange(Tk)[None, :] > qpos[:, None], float('-inf'))
        out = torch.matmul(torch.softmax(s, dim=-1), v16)
    else:
        C = 4 if mode in ('null4', 'c6_4') else 8
        f16 = mode.startswith('c6')
        out = torch.empty(B, H, Tq, D)
        mx = STATE['mx'].setdefault(li, [0.0, 0.0, 0.0, 0])
        for h in range(H):
            if f16:
                qs = (query[0, h] * scaling).half().float()
            else:
                qs = q16[0, h] * scaling
            o, a, b, c, nf = rows_attn(qs, k16[0, h], v16[0, h], qpos, C, f16)
            out[0, h] = o
            mx[0], mx[1], mx[2] = max(mx[0], a), max(mx[1], b), max(mx[2], c)
            mx[3] += nf
    STATE['layer'] += 1
    return out.transpose(1, 2).contiguous(), None


ALL_ATTENTION_FUNCTIONS['ru2emu'] = attn
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(MP, torch_dtype=torch.float32, attn_implementation='ru2emu')
model.eval()
print('load_s', round(time.time() - t0, 1), flush=True)
allrows = json.load(open(TR))['rows']
ce = [r for r in allrows if r['cls'] == 'code_edit'][:4]
ag = [r for r in allrows if r['cls'] == 'agent'][:4]
sel = [x for pair in zip(ce, ag) for x in pair]
if SMOKE:
    sel = sel[:1]
modes = ['base', 'c6_4', 'c6_8', 'null4']
NULL_ALWAYS = SMOKE
fo = open(OUT, 'w')
for r in sel:
    ids = torch.tensor([r['prompt'] + r['out']])
    if SMOKE:
        ids = ids[:, :600]
    T = ids.shape[1]
    P = T - NQ
    tgt = ids[0, P + 1:]
    t1 = time.time()
    STATE.update(mode='base', layer=0, mx={})
    with torch.no_grad():
        pre = model(ids[:, :P], use_cache=True, logits_to_keep=1)
    cache = pre.past_key_values
    tpre = time.time() - t1
    res = {}
    for mode in modes:
        if mode == 'null4' and not NULL_ALWAYS and all((res[m]['lg'].argmax(-1) == res['base']['lg'].argmax(-1)).all() for m in ('c6_4', 'c6_8')):
            continue
        t2 = time.time()
        STATE.update(mode=mode, layer=0, mx={})
        with torch.no_grad():
            lg = model(ids[:, P:], past_key_values=cache, use_cache=True).logits[0].double()   # (NQ, V)
        cache.crop(P)
        lp = torch.log_softmax(lg, -1)
        nll = -lp[:-1].gather(1, tgt[:, None]).squeeze(1)                    # NQ-1 teacher-forced NLL terms
        res[mode] = dict(lg=lg, nll=nll, mx=dict(STATE['mx']), sec=time.time() - t2)
    lb = res['base']['lg']
    top2 = lb.topk(2, -1).values
    margin = (top2[:, 0] - top2[:, 1])
    rec = {'cls': r['cls'], 'name': r['name'], 'turn': r['turn'], 'T': T, 'NQ': NQ, 'prefix_s': round(tpre, 1),
           'base_min_margin': margin.min().item(), 'nll_base_sum': res['base']['nll'].sum().item(), 'n_nll': NQ - 1}
    for mode in [m for m in modes[1:] if m in res]:
        lg = res[mode]['lg']
        flips = (lg.argmax(-1) != lb.argmax(-1)).nonzero().flatten().tolist()
        mx = res[mode]['mx']
        kl = (torch.softmax(lb, -1) * (torch.log_softmax(lb, -1) - torch.log_softmax(lg, -1))).sum(-1)
        rec[mode] = {'flips': len(flips), 'flip_pos': flips, 'flip_base_margin': [margin[i].item() for i in flips],
                     'nll_sum': res[mode]['nll'].sum().item(),
                     'ppl_ratio': math.exp((res[mode]['nll'].sum().item() - rec['nll_base_sum']) / (NQ - 1)),
                     'kl_mean': kl.mean().item(), 'kl_max': kl.max().item(),
                     'max_abs_logit_diff': (lg - lb).abs().max().item(),
                     'max_partial_qk': max(v[0] for v in mx.values()), 'max_partial_pv': max(v[1] for v in mx.values()),
                     'max_abs_prod_qk': max(v[2] for v in mx.values()), 'nonfinite': sum(v[3] for v in mx.values()),
                     'worst_qk_layers': sorted(((k, v[0]) for k, v in mx.items()), key=lambda x: -x[1])[:3],
                     'sec': round(res[mode]['sec'], 1)}
    print(json.dumps(rec), flush=True)
    fo.write(json.dumps(rec) + '\n')
    fo.flush()
    del cache, pre
fo.close()
print('total_s', round(time.time() - t0, 1), flush=True)
