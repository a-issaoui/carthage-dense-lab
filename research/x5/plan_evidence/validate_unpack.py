import sys, numpy as np, torch
sys.path.insert(0, ".")
from entropy_measure import load, raw, codes_of
_W4_SLOT = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7])
def unpack_w4(packed):
    p = packed.to(torch.int64) & 0xFFFFFFFF
    Kp, N = p.shape
    out = torch.empty(Kp, 8, N, dtype=torch.int64)
    for k in range(8):
        out[:, k, :] = (p >> (4 * int(_W4_SLOT[k]))) & 0xF
    return out.view(Kp * 8, N)
def unpack_high(qhigh, bits):
    HB = bits - 4
    HW, PER = (4 if HB == 2 else 2), 32 // HB // 4
    R, N = qhigh.shape
    w = (qhigh.to(torch.int64) & 0xFFFFFFFF).view(R // HW, HW, 1, 1, N)
    shift = 8 * torch.arange(4).view(1, 1, 1, 4, 1) + HB * torch.arange(PER).view(1, 1, PER, 1, 1)
    return ((w >> shift) & (2 ** HB - 1)).reshape(R // HW * 64, N)
for path, name in [("/home/anarchy/Dev/nvidia/models/cbin/qwen3-0.6b-c4a5.cbin", "layers.3.down"),
                   ("/home/anarchy/Dev/nvidia/models/cbin/qwen2.5-1.5b-m0.cbin", "layers.3.down"),
                   ("/home/anarchy/Dev/nvidia/models/cbin/qwen2.5-1.5b-m0.cbin", "layers.3.v")]:
    h, mm, base = load(path)
    L = h["linears"][name]
    q, lev = codes_of(h, mm, base, name)
    qw = torch.from_numpy(raw(h, mm, base, name + ".qweight", np.int32).copy())
    if L["bits"] == 8:
        ref = qw.contiguous().view(torch.int8).view(qw.shape[0], qw.shape[1], 4).permute(0, 2, 1).reshape(-1, qw.shape[1]).numpy().astype(np.int16) + 128
    else:
        ref = unpack_w4(qw)
        if L["bits"] in (5, 6):
            ref = ref | unpack_high(torch.from_numpy(raw(h, mm, base, name + ".qhigh", np.int32).copy()), L["bits"]) << 4
        ref = ref.numpy()
    print(name, L["bits"], q.shape, "match", np.array_equal(q.astype(np.int64), ref.astype(np.int64)), "hist", np.bincount(q.ravel(), minlength=lev)[:40].tolist())
