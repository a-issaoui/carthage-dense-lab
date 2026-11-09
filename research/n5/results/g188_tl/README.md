# G188 GEMV timeline (2026-11-09)

- `tl.*.csv`, `tl_report.py`: per-block timeline from the probe toy:
  `nvcc -O3 -std=c++17 -arch=sm_75 -DCARTHAGE_GEMV_PROBE -o g139_probe research/n5/g139_body.cu`, then
  `CARTHAGE_GEMV_PROBE_OUT=tl g139_probe stages 1536x1536,1536x8960 28 9`.
- `grid_sweep.txt`, `force_1536.txt`: the toy without the probe (`stages ... 28 21`).
- The PF-at-4-blocks variant: the toy with `__launch_bounds__(32 * GEMV_KS, 4)` on its `qgemv2_pf_kernel`.
- The KS = 4 variant: the toy built against a copy of `kernels/carthage_gemv_body.cuh` with `#define GEMV_KS 4`.
