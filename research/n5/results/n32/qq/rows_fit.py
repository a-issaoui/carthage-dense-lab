"""rows_fit.py: queue n32q - CPU expert ms of a verify pass against blocks and expert-rows per layer (least squares)."""
import numpy as np

# row, blocks per layer, expert-rows per layer (route_*.bin), moe_cpu_ms, moe_sync_wait_ms, pass ms (queue.log)
ROWS = (("distinct_k1_c3000", 8.0, 8, 54.99, 5.90, 65.26), ("distinct_k2_c3000", 11.4, 16, 95.08, 10.12, 109.24),
        ("distinct_k4_c3000", 17.0, 32, 162.41, 17.32, 184.48), ("distinct_k8_c3000", 23.4, 64, 278.86, 33.59, 317.76),
        ("distinct_k12_c3000", 29.5, 96, 385.01, 52.17, 442.56), ("distinct_k16_c3000", 34.0, 128, 517.84, 65.80, 590.47),
        ("distinct_k16_c500", 33.6, 128, 516.14, 24.74, 547.63), ("same_k16_c3000", 19.5, 128, 441.64, 66.05, 514.11),
        ("same_k4_c3000", 13.2, 32, 141.46, 17.00, 163.18))
X = np.array([[r[1], r[2]] for r in ROWS])
y = np.array([r[3] for r in ROWS])
c, *_ = np.linalg.lstsq(X, y, rcond=None)
print(f"cpu ms per pass = {c[0]:.2f} x blocks per layer + {c[1]:.2f} x expert-rows per layer")
for r, p in zip(ROWS, X @ c, strict=True):
    print(f"{r[0]:20s} cpu {r[3]:7.2f} fit {p:6.1f} ({100 * (p / r[3] - 1):+.0f}%)  wait {r[4]:6.2f}  rest {r[5] - r[3] - r[4]:.1f}")
HIT = 0.47  # NE1 hit share of served decode [measured, queue n32n]
for name, b, n, wait, rest in (("16 rows distinct", 34.0, 128, 65.8, 6.8), ("16 rows same", 19.5, 128, 66.0, 6.4),
                               ("8 rows", 23.4, 64, 33.6, 5.3), ("4 rows", 17.0, 32, 17.3, 4.7), ("2 rows", 11.4, 16, 10.1, 4.0)):
    cpu = (c[0] * b + c[1] * n) * (1 - HIT)
    print(f"G356 c [calc] {name:17s} cpu {cpu:4.0f}  pass {cpu + wait + rest:4.0f} ms (wait as measured) / "
          f"{cpu + 6 + rest:4.0f} ms (wait overlapped to 6 ms)")
