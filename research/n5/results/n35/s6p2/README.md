# N35 KAT stage 6, P2: grid snapshots inside a group (2026-11-18)

With `Engine::set_grid_snapshots(true)`, a prefill piece that completes a whole grid cell [kR, (k + 1)R) (R =
max_rows_ = 512) of a slot whose rows below were all written as such cells has its state block copied to pinned host
staging inside the pass: each DeltaNet layer's S and window right after that piece's mixer, before the next piece's
mixer on the layer (`forward`'s `grid_snap`, `Engine::snap_copy`). An event recorded after the last layer's copies
owns the staging block. The host never waits for it (`Engine::snap_settle`): it takes the bytes once the event has
completed, which each MoE layer's routing sync of the group already ensures, and a copy not yet covered stays owned
in staging until a later group's check or `take_grid_snapshots` after the request's own end-of-prefill sync. A call
that throws or is stopped keeps no record, and its copies have ended before their staging is reused (a stream sync
when a pass threw before its last DeltaNet layer recorded the event: `snap_discard`). Records carry position, slot
generation, K / V epoch, the prefix-id hash and ids. Publication is P3's. Plan:
research/n5/plans/2026-11-18_kat_stage6_snapshots_reuse_cancel.md P2, D3 and review rounds 1 to 4; tests:
tests/test_q35_grid_snapshots.py.

| per snapshot | predicted | measured [nsys], tiny model |
|---|---|---|
| copies | 2 per DeltaNet layer: 4 tiny, 60 KAT [calc] | 4 |
| launches / stream syncs / event syncs | 0 / 0 / 0 [calc] | 0 / 0 / 0 (mutant snap_extra_sync: +1 stream sync) |
| the same with each group's events behind a 200 ms host sleep (snap_hold) | 0 / 0 / 0, 0 host waits [calc] | see grid_snapshot_nsys.json `hold` |
| host waits for an uncovered copy | 0 [calc] | 0 |
| bytes device to host | 74,752 tiny; 65,863,680 KAT [calc] | 74,752 |
| copy time | 11.8 us tiny, 10.4 ms KAT at 6.32 GB/s [estimate] | 15.2 and 13.1 us (two runs; fastest copies: 12.7 us) |

The tiny-model miss (+29% and +11% on the two runs) is per-copy cost, not bandwidth: the 4,608 B window copies
take 1.1 us each (4.1 GB/s) and one of the six 32 KiB S copies took 12.2 us against a 5.2 us minimum (6.2 GB/s). On
KAT each S copy is 2 MiB and each window 96 KiB, where the bandwidth term dominates; 10.4 ms per snapshot
[estimate] stands until a real-model trace.

Staging: 2g whole cudaMallocHost blocks (g = pieces per group), allocated at load before the expert fit and stated
in the load log. The bound: a group takes at most g, and the blocks still owned when it is planned are at most the
previous group's g, since every MoE layer's routing sync of a group completes the copies queued before it; a group
that finds none free is refused by name, never waited for. Tiny 6 x 74,752 B; KAT 6 x 65,863,680 B = 376.9 MiB at
the default share of 3 (251.3 MiB at g = 2) [calc]; 0 device bytes. Numerics: byte_identical (the copies only read
the state; tokens and the state digest with snapshots on equal off). Not measured: the host's staging-to-record copy
(65.9 MB of pageable memcpy per snapshot on KAT).

grid_snapshot_nsys.json: the measured rows.
