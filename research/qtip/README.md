# QTIP 3-bit distortion screen

`upstream_distortion_screen.py` evaluates a pinned official QTIP quantizer on
the real Qwen3-0.6B layer-14 `down_proj`, its 262,144-token activation Hessian,
and held-out Carthage activations.

The unmodified GPL-3.0 upstream checkout lives separately at
`../vendor/qtip_upstream`, commit
`e90c6688c8dfae326a3a81b5eb032db7c6680ec0`. The script dynamically loads only
the upstream Hadamard, bitshift-codebook, LDLQ, and math routines; it does not
compile or claim compatibility with the upstream FP16-MMA inference kernels.

Main result: `results/l14_down_qtip3_scale090.json`. Serialized artifact:
`artifacts/l14_down_qtip3_scale090.pt`. See
`../../reports/PHASE_C_SPECULATIVE_QTIP_REPORT_20261021.md` for the measured
quality screen and the reason CUDA integration was stopped.

