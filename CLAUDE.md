# Carthage: project rules for agents

## Fundamental rule: the model is built side by side with the engine (user, 2026-11-03)
Every change to the engine (kernels, dispatch, memory, scheduling) ships with its model and its trace:
1. **Predict:** before changing code, write the expected effect, labelled [calc]:
   - bytes moved (DRAM / L2 / PCIe), FLOPs, launches and syncs, and the roofline ceiling;
   - VRAM;
   - the numerics tier: byte_identical / reassociation / precision.
2. **Dispatch:** a new or changed kernel-selection condition updates `research/n5/dispatch.json` (entry, numerics class,
   anchors) in the same commit.
   - `tests/test_dispatch_table.py` fails on any unrecorded change.
   - `tests/test_dispatch_kernels.py` checks which kernels actually launch.
3. **Memory:** a new device allocation updates the VRAM model:
   - the 7B: `tools/vram_model_bpts.py`;
   - dense: the post-load admission measures it.
4. **Trace:** measure with nsys / ncu or a paired A/B, and record predicted vs measured, labelled [measured].
5. **Close the loop:** a prediction off by more than 15% is a model bug. Explain it and recalibrate before claiming the
   result.

An optimization is not done without both its prediction and its measurement.

## Every issue is registered (user, 2026-11-03)
Every issue found, however small, goes into `research/n5/FIXES.md` with its planned fix, prediction, tier, gates and
size, in the same commit that records it. That includes findings, silent slow paths, missing tests, harness bugs and doc drift.
A row leaves only with its evidence. Reports say plainly what is fixed, planned or open. The cost model and its stages are in
`research/n5/README.md`.

## Standing rules (unchanged)
- Exact greedy decoding.
- No training.
- Numerics changes only through their tier's gates.
- GPU work is serialized through `tools/measuring_lock.py` and the research queues.
  A queue script creates its results directory and writes its own logs; a chain never redirects into a directory
  the queue creates (N5 E2: queue 03 did not start).
- Codex review on non-trivial changes.
- The full suite on the exact tree before a merge.
- Label every number measured / calculated / estimate.
