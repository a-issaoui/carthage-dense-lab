# G334 + G327: the 7B's host tensors on the shared host buffer (2026-11-13)

Plan: `research/n5/plans/2026-11-13_g334_host_buffer.md` (Codex plan review `codex_plan.txt`). Helper
`native/host_buffer.h` (HostBuffer: 2 MB-aligned, size rounded to 2 MB, optional MADV_HUGEPAGE, move-only RAII;
`huge_share()` from /proc/self/smaps), tests `tests/test_host_buffer.py` (probe in build/probes/).

## Measured [same session, the baseline binary kept as build/probes/carthage-bpts.before-g334]
| variant | output vs baseline | huge pages at load | load (median of 4, interleaved) |
|---|---|---|---|
| baseline (std::vector, resize zero-fill) | - | 32% (G327, smaps of a live session) | 2.11 s / 1.97 s (two A/B sessions) |
| HostBuffer + MADV_HUGEPAGE | identical (8 task + 8 ppl512 windows, NLL + argmax bytes) | 26-62% | **4.57 s (+2.4 s)** |
| **HostBuffer, no advice (kept)** | identical | 55-61% | **1.91 s (-3%, within noise)** |

`load_ab.txt`, `load_ab_noadvise.txt`, `check.sh`, `before_* / after_*`.

## Predicted vs measured
- Predicted [plan]: load -0.1-0.2 s, huge pages >= 90%. **The advised variant missed both: +2.4 s, 26-62%.** The model
  bug: this host's THP defrag is `madvise`, so an advised fault compacts synchronously, and the host's memory is
  fragmented (7.8 GB free but 125 free blocks of >= 2 MB; compaction failing 91% of the time, /proc/vmstat): the
  stalls cost seconds and still find few huge pages. The prediction assumed free huge pages.
- No advice: load unchanged within noise (the saved zero-fill pass is ~0.1 s against a 2 s load), and the 2 MB
  alignment alone lifts the share to ~60% (THP `always` backs every aligned 2 MB extent it can at fault, without
  compaction).
- Decode: page walks were 0.54% of the process's cycles at 32% [measured, G327]; at ~60% the gain is <= ~0.3%,
  below any A/B's noise: not measured, no claim.

## Decision
The 7B uses HostBuffer without the advice: byte-identical, load unchanged, more huge pages for free. The advice stays
the helper's default for the MoE experts (the expert loader's own note measured 4 KB pages costing ~25% of CPU-expert
time); that site and the benchmark copy move to the helper with the MoE step, where their path is tested on the model,
and the advice's load cost is measured there too (FIXES G334).
