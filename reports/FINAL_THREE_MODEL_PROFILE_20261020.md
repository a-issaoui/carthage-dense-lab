# Final standalone three-model benchmark and bottleneck profile

Date: 2026-10-20  
GPU: NVIDIA GeForce GTX 1650, TU117, 14 SMs, SM 7.5  
Driver: 610.57.04  
Executable SHA-256: `694d2d335085823a3d0af0a4386b4db381d4c17e58718e3c377e30c1e3b64893`

## Protocol

The final standalone executable was rebuilt before measurement. The three local
artifacts were run in five randomized complete rounds under the machine-wide GPU
measurement lock. Each process used context 128 and generated 256 timed tokens.
The machine reported the standard `performance` CPU energy preference. No
foreign GPU process was reported by the contamination watcher.

```bash
python3 tools/measuring_lock.py run -- python3 tools/bench_models.py \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin \
  models/cbin/qwen2.5-1.5b-w4g64-v8-vdown-head8.cbin \
  models/cbin/qwen2.5-3b-w4g64-head8-rtn.cbin \
  --runs 5 --prompt 128 --tokens 256 --seed 20261020 \
  --out reports/performance/final_three_models_ctx128_20261020.json
```

The complete-token breakdown comes from fresh 16-token Nsight Systems CUDA
graph captures. Nsight Compute used one bounded graph-node launch with the
`detailed` section set for each representative pair and head kernel. NCU replay
duration is not used as the end-to-end timing source; the ordinary benchmark
and Nsys timings are authoritative.

## Measured throughput

| Artifact | Median tok/s | Range | Latency | Resident weights | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B quality-gated W4/W8 | **361.9** | 361.8–362.4 | 2.763 ms/token | 471.7 MiB | 616 MiB |
| Qwen2.5-1.5B W4/W8 | **138.0** | 137.9–138.1 | 7.246 ms/token | 1,111.8 MiB | 1,248 MiB |
| Qwen2.5-3B W4/W8 RTN | **85.4** | 85.3–85.4 | 11.710 ms/token | 1,796.9 MiB | 1,948 MiB |

The 1.5B artifact still lacks a new held-out quality certification. The 3B
artifact is deterministic RTN and must not be presented as quality-equivalent
to the historical calibrated GPTQ artifact.

## Full-token Nsys attribution

The Nsys sums are 2.759, 7.229, and 11.695 ms/token, respectively. They are
within 0.004–0.017 ms of ordinary wall latency, so CPU submission and CUDA graph
gaps are not material bottlenecks.

### Qwen3-0.6B

| Kernel class | Time/token | GPU share |
| --- | ---: | ---: |
| W4 standalone projections | 647.1 us | 23.5% |
| W4 fused gate/up pair | 610.3 us | 22.1% |
| W4 vocabulary head | 438.9 us | 15.9% |
| Fused Q/K/W8-V | 283.6 us | 10.3% |
| Attention | 248.8 us | 9.0% |
| Fused W4 Q/K/V | 210.2 us | 7.6% |
| Fused residual/norm/quantization | 150.3 us | 5.4% |

Dense projection kernels consume 79.4% of GPU time. The head is not the sole
bottleneck: deleting it entirely would only raise the Nsys-derived ceiling to
about 431 tok/s. Reaching 500 tok/s at R=1 requires reducing body traffic or
removing/reusing work across tokens.

### Qwen2.5-1.5B

| Kernel class | Time/token | GPU share |
| --- | ---: | ---: |
| W4 fused gate/up pair | 2.469 ms | 34.1% |
| W8 standalone projections, principally down | 2.257 ms | 31.2% |
| W8 vocabulary head | 1.298 ms | 18.0% |
| Fused Q/K/W8-V | 401.4 us | 5.6% |
| W4 standalone projection | 292.5 us | 4.0% |

Dense projections consume 92.9% of GPU time. The actionable representation
bottleneck is the W8 down/head-heavy layout: those two classes alone consume
49.2% of total GPU time. The separately retained calibrated W4-heavy candidate
previously measured 173.665 tok/s with this same executable, but its held-out
quality status remains unresolved and it is not the local default artifact.

### Qwen2.5-3B

| Kernel class | Time/token | GPU share |
| --- | ---: | ---: |
| W4 fused gate/up pair | 5.184 ms | 44.3% |
| W4 standalone projections | 3.332 ms | 28.5% |
| W8 vocabulary head | 1.726 ms | 14.8% |
| Fused W4 Q/K/V | 716.7 us | 6.1% |

Dense projections consume 93.7% of GPU time. The body is the dominant cost;
the W8 head is a meaningful but secondary 14.8%. The historical calibrated W4
head measured 961.47 us, versus 1.73 ms here, which explains the previously
measured approximately 6% complete-model gain rather than a transformative
speedup.

## NCU diagnosis

| Model/kernel | DRAM throughput | Measured bandwidth | SM compute | Achieved occupancy | Waves/SM |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.6B W4 head | 95.75% | 182.78 GB/s | 25.22% | 94.80% | 42.39 |
| 0.6B W4 pair | 83.97% | 146.49 GB/s | 22.41% | 94.03% | 1.71 |
| 1.5B W8 head | 96.64% | 185.18 GB/s | 17.45% | 96.86% | 42.39 |
| 1.5B W4 pair | 92.22% | 173.34 GB/s | 25.89% | 98.59% | 5.00 |
| 3B W8 head | 96.97% | 185.80 GB/s | 17.23% | 98.06% | 42.39 |
| 3B W4 pair | 92.32% | 172.45 GB/s | 25.04% | 99.58% | 6.14 |

All six kernels use 64 registers/thread and report zero local-memory spilling.
The heads have effectively saturated DRAM while using little SM compute, proving
that their limit is serialized weight bytes. The larger pair kernels are also
bandwidth-bound with near-perfect achieved occupancy. The 0.6B pair loses some
bandwidth efficiency because its short grid has only 1.71 waves/SM; raising it
from 83.97% to the head's approximately 96% would save only about 76 us/token,
or roughly 2.8% end to end.

## Bottleneck conclusion

1. **0.6B:** distributed W4 body traffic is the main limit. Kernel scheduling
   work on the short pair is bounded to a small single-digit gain. A major gain
   needs fewer body bytes or multi-token weight reuse.
2. **1.5B:** the local artifact's W8 down projections and W8 head are the clearest
   avoidable cost. Recreating and quality-certifying the calibrated W4-heavy
   recipe is the highest-value next step.
3. **3B:** W4 transformer-body streaming dominates. A W4 head is worthwhile and
   already historically supported, but cannot change the fundamental body-byte
   ceiling.

The data does not support launch overhead, low occupancy, register spilling, or
insufficient DP4A compute as the primary problem. The primary problem is bytes
streamed from DRAM per generated token.

## Raw outputs

- `reports/performance/final_three_models_ctx128_20261020.json`
- `profiles/final_three/06b_ctx128.nsys-rep`
- `profiles/final_three/15b_ctx128.nsys-rep`
- `profiles/final_three/3b_ctx128.nsys-rep`
- `profiles/final_three/06b_{head,pair}.ncu-rep`
- `profiles/final_three/15b_{head,pair}.ncu-rep`
- `profiles/final_three/3b_{head,pair}.ncu-rep`
- matching `.kernels.csv`, `.details.csv`, `.log`, and `.metadata.json` files
