# S6 RESULT (2026-10-27): exact prompt-lookup speculation, shipped opt-in

Pre-registration: `S6_PREREG.md` (with its amendment: the first run used the Qwen2.5 prompt file, kept as a deviation).
Gated binary, P06, recommended launch flags, adaptive K up to 8, ngram 3, max_new 256, greedy.

## Speed (carthage-native lookup, 3 repeats in separate processes, `s6/run{1,2,3}.txt`; repeats within 0.02x)

| prompt | plain tok/s | lookup tok/s | speedup | proposed (% of passes) | tokens per pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| quote | 358 | 784 | **2.19x** | 39% | 3.51 |
| code_edit | 360 | 731-739 | **2.03-2.05x** (C ABI 2.09x) | 51% | 3.37 |
| json | 356 | 443 | 1.25x | 39% | 1.60 |
| summarise | 365 | 398-400 | 1.09-1.10x | 21% | 1.21 |
| chat | 378 | 375 | 0.99x (no effect) | 4% | 1.01 |
| aggregate | 362 | 509 | 1.41x | 25.6% | 1.74 |

Through the C ABI (`cdense_set_lookup`; `s6/capi_bench.py` -> `s6/capi.jsonl`, every repeat stored: 3 timed runs
after a warm-up, each within 0.1% of its median; every lookup run's 256 tokens checked equal to plain greedy):
2.09 / 2.19 / 1.25 / 1.10 / 0.99x, and **time to first token unchanged** (code_edit 46.69 vs 46.71 ms; every prompt
within 0.04 ms): the prefill is untouched, drafting starts at
the first decoded token.

## Against the pre-registration

1. Exactness: 15 / 15 CLI runs identical to plain greedy; the C ABI path equals plain greedy on all five prompts at
   K -8 and 3, at a stop on every first-occurrence position of the greedy text, at budgets 1 / 2 / 5 / 17, for
   requests that fill the context to its last slot, and for prompt reuse after a lookup stream
   (`tests/test_dense_lookup.py`) - INSIDE.
2. Ordering: quote and code_edit highest, chat lowest - INSIDE.
3. chat 0.99x (0.95-1.05) with 4% proposals - INSIDE; reported as no effect.
4. code_edit 1.7-2.3x - INSIDE (2.03-2.09x, against SP1's 2.19x on the older, slower F2 engine).

## Shipped

Opt-in, per request, greedy only: `NativeDense.stream(..., lookup=-8)` or `set_lookup(k, ngram)` (C ABI 6:
`cdense_set_lookup`, `cdense_lookup_counts`). Off by default: a default needs the ROADMAP's representative workload
mix (chat included), the exactness contract per KV format, a p95 latency gate and a confirmation session. With no
n-gram match the step is the plain graph decode; chat still pays a consistent 0.9% (377.9 vs 374.5-374.6 tok/s in
every repeat): its 4% of passes that do propose are mostly rejected, and a rejected multi-row verify costs more than
the plain step it replaces. That cost is one reason lookup stays opt-in.
