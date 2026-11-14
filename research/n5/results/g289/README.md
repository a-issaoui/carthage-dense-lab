# G289: rebuild_w4 unpacks four bytes at a time (2026-11-13)

Plan: `research/n5/plans/2026-11-13_g289_rebuild_swar.md` (Codex plan review `codex_plan.txt`). Change: native/bpts.cu
`rebuild_w4_kernel` builds each output word from per-j 32-bit SWAR terms (2 bits of U, 1 of V, the low bit spread by
one multiply from the LUT nibble, or a shift of the VRAM word) instead of 32 codes one at a time; the launcher refuses
N % 32 or K % 64 (the layouts' contract).

## Measured (`run.sh`, served config: LO cache 0, the LUT path)
| | before | after |
|---|---|---|
| gate rebuild launch (ncu, 256-row chunk, capped clocks) | 1,042.5 us | **396.3 us (-62%)** |
| layer 0's 7 rebuild launches | 3.586 ms | 1.363 ms (-62%) |
| instructions (gate) / ALU instructions | 62.4 M / 47.6 M | 10.5 M / 5.9 M |
| DRAM throughput | 34% | **89%** (memory-bound) |
| registers / local memory | 64 / 0 | 35 / 0 |
| 4,096-token prefill (5 interleaved rounds, paired) | 17.1-17.3 s | 16.0-16.1 s: **-1.1..-1.2 s every round (-6.4%)** |

Exactness: build/test_rebuild_w4 (tests/test_rebuild_w4.py): 64 cases (every 7B matrix shape + edges, random and
fixed bit patterns, both layouts, the VRAM words packed by the oracle itself) bit for bit against the pre-G289 per-code
loop: 0 mismatches; a one-mask mutant gives 54. End to end: 8 task + 8 ppl512 windows and all 5 A/B rounds
byte-identical to the before binary (NLL + argmax).

## Predicted vs measured
| prediction [plan] | measured | |
|---|---|---|
| ~5x fewer ALU instructions | 5.9x fewer instructions, 8x fewer ALU | holds |
| memory-bound at ~85% of DRAM | 89% | holds |
| rebuild -55-65% | -62% | holds |
| TTFT -5.5-6.5% at 4,096 | -6.4% (prefill time) | holds |
