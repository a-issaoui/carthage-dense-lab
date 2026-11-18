# N35 KAT stage 6, P1: the recurrent state block (2026-11-18)

`Engine::state_save` / `state_load` (and `rollback(slot, n, src)`) copy a slot's block, every DeltaNet layer's S then
conv window, through `Engine::dn_copy`, which `dn_get` / `dn_set` also use. Plan:
research/n5/plans/2026-11-18_kat_stage6_snapshots_reuse_cancel.md P1 and its review rounds; tests:
tests/test_q35_snapshots.py.

`state_block_nsys.py <out dir>` (from the repository root, under `tools/measuring_lock.py run --`, with
`PYTHONPATH=.:tests`) traces `carthage-native snapshots` on the tiny model of tests/q35_dn.py with
research/n5/results/n35/p12/nsys_counts.py, after one untraced load that warms the GEMV autotune cache (all 8 shapes
cached in every traced run). Per save = (10 saves - none) / 10, per load = (10 loads - none - 1 save) / 10; bytes from
the trace's CUPTI memcpy rows. The measurement is tests/test_q35_snapshots.py `traced_block`, which the test asserts
equal to the calc (and unequal with the mutant state_extra_sync); this script only writes it: state_block_nsys.json.
The block's host bytes are page-locked (cudaMallocHost; pageable bytes are refused by name, a copy to them being
host-synchronous).

| per call | predicted [calc] | measured [nsys], tiny model |
|---|---|---|
| save: copies / stream syncs / launches | 2 per DeltaNet layer (tiny 4, KAT 60) / 1 / 0 | 4 / 1 / 0 |
| save: bytes device to host | 74,752 tiny; 65,863,680 KAT | 74,752 |
| load: copies / stream syncs / launches | 4 / 1 / 0 (KAT 60 / 1 / 0) | 4 / 1 / 0 |
| load: bytes host to device | 74,752 tiny; 65,863,680 KAT | 74,752 |
| the same buffers through dn_get (4 calls; the first round, not re-traced) | 4 copies, 4 syncs (KAT 60, 60) | 4 copies, 4 syncs |

VRAM: 0 (the caller's host bytes). Numerics: byte_identical (a copy; held by the tests' byte comparisons). The KAT
figures are the tiny model's structure scaled to 30 DeltaNet layers [calc]; the real file was not loaded.
