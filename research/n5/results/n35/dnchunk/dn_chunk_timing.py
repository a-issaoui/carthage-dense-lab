"""G614 b timing driver (run under nsys): the serial dn_step_kernel and the chunked dn_chunk_kernel over the engine's
prefill pieces (512-row passes aligned at multiples of 512) of n rows, on one DeltaNet layer's shapes.
argv: geometry (tiny | kat), n rows, mode (sched | thresh)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # the repository: the extension
import carthage_qlinear as ext  # noqa: E402

GEO = {"tiny": (2, 4, 32, 64), "kat": (16, 32, 128, 128)}
name, n, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
KH, VH, DK, DV = GEO[name]
C = 2 * KH * DK + VH * DV
gen = torch.Generator().manual_seed(1)
R = 512
pre = torch.randn(R, C, generator=gen).half().cuda()
w = (0.5 * torch.randn(C, 4, generator=gen)).cuda()
win = torch.zeros(1, C, 3, device="cuda")
slot = torch.zeros(R, dtype=torch.int64, device="cuda")
c = ext.dn_conv(pre, w, win, slot, KH, DK, VH, DV)
beta = torch.sigmoid(torch.randn(R, VH, generator=gen)).cuda()
decay = torch.exp(-torch.nn.functional.softplus(torch.randn(R, VH, generator=gen))).cuda()
S = torch.zeros(1, VH, DK, DV, device="cuda")
torch.cuda.synchronize()
if mode == "sched":
    at = 0
    while at < n:
        k = min(R, n - at, R - at % R)
        ext.dn_step(c[:k], beta[:k], decay[:k], S, slot[:k], KH)              # serial
        ext.dn_step(c[:k], beta[:k], decay[:k], S, slot[:k], KH, at, 32)      # the chunked kernel at 32
        ext.dn_step(c[:k], beta[:k], decay[:k], S, slot[:k], KH, at, 16)      # the chunked kernel at 16
        at += k
else:  # thresh: passes of n rows at position 0, 50 of each
    for _ in range(50):
        ext.dn_step(c[:n], beta[:n], decay[:n], S, slot[:n], KH)
        ext.dn_step(c[:n], beta[:n], decay[:n], S, slot[:n], KH, 0, n)  # the chunked kernel at chunk length n
torch.cuda.synchronize()
print("done", name, n, mode, "dn_chunk_rows", ext.dn_chunk_rows(KH, DK, VH, DV))
