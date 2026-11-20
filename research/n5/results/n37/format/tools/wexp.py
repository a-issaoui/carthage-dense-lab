import sys, time, json
sys.path.insert(0, '<repo-root>'); sys.path.insert(0, '<scratch>/format')
import torch; torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
from runtime.engine import FloatCheckpoint
import qsearch as Q
c = FloatCheckpoint('/models/carthage-archive/models/KAT-Coder-V2.5-Dev')
names = ['model.layers.8.linear_attn.in_proj_qkv.weight', 'model.layers.8.linear_attn.out_proj.weight',
         'model.layers.8.linear_attn.in_proj_z.weight', 'model.layers.11.self_attn.o_proj.weight',
         'model.layers.11.self_attn.q_proj.weight', 'model.layers.20.mlp.shared_expert.down_proj.weight',
         'model.layers.20.mlp.experts.7.gate_proj.weight', 'model.layers.20.mlp.experts.7.down_proj.weight',
         'model.layers.0.mlp.experts.25.down_proj.weight']
def rel(Wh, W): return float(((Wh - W) ** 2).sum() / (W ** 2).sum()) ** 0.5
out = {}
for n in names:
    W = c.get(n).float()
    r = {}
    for g in (128, 64, 32):
        r[f'mm4g{g}'] = rel(Q.deq(*Q.minmax(W, 4, g)), W)
        t = time.time(); r[f'se4g{g}'] = rel(Q.deq(*Q.search(W, 4, g)), W); r[f't_se4g{g}_Mw_s'] = W.numel() / (time.time() - t) / 1e6
    r['se6g128'] = rel(Q.deq(*Q.search(W, 6, 128)), W)
    r['mm6g128'] = rel(Q.deq(*Q.minmax(W, 6, 128)), W)
    r['w8g128'] = rel(Q.w8sym(W, 128), W)
    out[n] = r
    print(n.replace('model.layers.', 'L'), ' '.join(f'{k}={v:.4f}' if not k.startswith('t_') else f'{k}={v:.1f}' for k, v in r.items()), flush=True)
