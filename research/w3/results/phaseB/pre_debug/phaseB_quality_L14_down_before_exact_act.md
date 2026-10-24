# Phase B quality screen — L14 down_proj

All fitting used calibration statistics only; 40,960 document-disjoint rows were held out. bpw includes the 64-byte W3 artifact header where serialized.

| configuration | bpw | max abs | cosine | rel-L2 p50 | rel-L2 p99 | energy | x shipped W4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| w3 symmetric RTN | 3.2500 | 3.0509 | 0.95958 | 0.2937 | 0.3282 | 8.548e-02 | 14.21 |
| w3 asymmetric RTN | 3.5002 | 1.4780 | 0.97702 | 0.2192 | 0.2449 | 4.760e-02 | 7.91 |
| w3 asymmetric + Hadamard RTN | 3.5002 | 1.4007 | 0.98044 | 0.2020 | 0.2260 | 4.045e-02 | 6.72 |
| w3 asymmetric calibrated diag | 3.5002 | 2.3288 | 0.98386 | 0.1797 | 0.2002 | 3.196e-02 | 5.31 |
| w3 asymmetric calibrated + Hadamard | 3.5002 | 1.7378 | 0.98462 | 0.1753 | 0.1960 | 3.047e-02 | 5.06 |
| w3 asymmetric local GPTQ | 3.5002 | 1.3164 | 0.98461 | 0.1754 | 0.1983 | 3.050e-02 | 5.07 |
| mixed local-GPTQ W3 / RTN W4 blocks | 3.7500 | 0.7799 | 0.98977 | 0.1432 | 0.1649 | 2.044e-02 | 3.40 |
| w4 asymmetric RTN | 4.5000 | 0.7799 | 0.99483 | 0.1025 | 0.1146 | 1.040e-02 | 1.73 |
| w4 shipped GPTQ + Hadamard | 4.5000 | 0.7827 | 0.99711 | 0.0705 | 0.1258 | 6.017e-03 | 1.00 |
