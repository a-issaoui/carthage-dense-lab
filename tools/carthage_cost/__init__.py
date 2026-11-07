"""N5 H28: carthage_cost, the per-launch decode cost model (D19's executable form).

  data       a capture's launch plan (build/carthage-native plan) joined with its measured launches slot by slot: every
             launch's kernel instantiation, grid, block, registers, blocks per SM and exact weight bytes come from the
             plan, its time from the capture (no role maps: the plan names each launch's tensors)
  terms      one cost term per algorithm (GEMV, attention, small kernels, the gap between launches)
  fit        constants fitted on some captures, predicted on the others (validate: models held out by shape)
  plans      writes the plans for research/n5/cost/captures.json (GPU: run under tools/measuring_lock.py)

  python3 -m carthage_cost validate [--hold cbin|shape]   (from tools/)"""
