# Full-Hessian W3 GPTQ follow-up — L14 down_proj

| configuration | bpw | cosine | rel-L2 p50 | rel-L2 p99 | energy | x shipped W4 |
|---|---:|---:|---:|---:|---:|---:|
| full GPTQ W3 | 3.5002 | 0.98669 | 0.1663 | 0.2083 | 2.738e-02 | 4.55 |
| full GPTQ W3 + act-order + MSE range | 3.5002 | 0.98929 | 0.1468 | 0.1846 | 2.138e-02 | 3.55 |
| full GPTQ W3 + Hadamard + act-order + MSE range | 3.5002 | 0.99153 | 0.1296 | 0.1692 | 1.691e-02 | 2.81 |
| mixed full-GPTQ W3 / shipped-W4 Hadamard blocks | 3.7500 | 0.99109 | 0.1334 | 0.1631 | 1.791e-02 | 2.98 |
| shipped GPTQ+Hadamard W4 | 4.5000 | 0.99711 | 0.0705 | 0.1258 | 6.017e-03 | 1.00 |
