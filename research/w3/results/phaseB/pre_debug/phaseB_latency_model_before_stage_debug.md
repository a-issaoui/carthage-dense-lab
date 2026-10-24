# Phase B latency model

| quantity | value | provenance |
|---|---:|---|
| Pure linear-weight byte ceiling, 3.50 bpw | 1.1387x | calculated from shipped cbin bytes |
| Eligible W4 GEMVs per layer | 66.783 us | measured, real weights |
| Eligible asymmetric-W3 GEMVs per layer | 55.139 us | measured, real weights |
| Summed eligible-projection speedup | 1.2112x | calculated from measured medians |
| Complete-model speedup | 1.0981x (300.9 tok/s) | estimated using historical 274.02 tok/s baseline |
| Pure byte ceiling, 3.75-bpw mixed format | 1.1005x | calculated |

The complete-model value is not a paired benchmark. It treats historical baseline time minus the measured eligible W4 GEMVs as unchanged work.
