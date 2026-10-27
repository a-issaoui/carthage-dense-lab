# S6 - exact prompt-lookup speculation on today's engine (pre-registration, 2026-10-27, before any run)

ROADMAP S6. Binary: the gated `build/carthage-native` (release gate PASS `check-r1-726d30b03a88`), artifact P06
(`qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin`), the recommended launch flags
(`runtime/production_config.QWEN3_06B_RECOMMENDED_ENV`). Workload: the imported SP1 prompts
(`reports/imported/gpu-deea3db/sp1/prompts_qwen25.json`; Qwen3 shares the Qwen2.5 tokenizer): code_edit, quote,
json, summarise, chat. Settings as SP1: adaptive K up to 8 (`K = -8`), ngram 3, max_new 256, greedy; 3 repeats in
separate processes, median speedup per prompt; `carthage-native lookup` reports plain and speculative tok/s from the
same process.

Expectations stated now (SP1 on the older F2 engine, 0.6B: 2.19 / 2.08 / 1.31 / 1.11 / 1.00x):
1. Exactness: speculative tokens identical to plain greedy in every run (15 / 15). Any mismatch stops S6.
2. Ordering by how much the answer copies the prompt: code_edit and quote highest, chat lowest.
3. chat: speedup 0.95-1.05x (no proposals); a flat chat number is reported as "no effect", not as a gain.
4. Today's plain step is faster than F2's (~333 vs ~309 tok/s), so each accepted token saves less: copy-heavy
   speedups at or a little below SP1's (code_edit 1.7-2.3x).
A result outside these is recorded as a miss with its size. Shipping (opt-in only, per request) needs 1 and no
slowdown below 0.95x on any prompt; a default needs the ROADMAP's representative mix, p95 gate and confirmation.

## Amendment 2026-10-27 (after the first run, before the corrected one)

The workload named above was the wrong file: SP1 ran Qwen3 on `prompts_qwen3.json` (the same texts with the empty
`<think></think>` block of non-thinking mode), which was not imported; only the Qwen2.5 file was. Without the block
Qwen3 starts in thinking mode and its answers copy far less of the prompt. That run is kept as a deviation
(`s6/deviation_qwen25prompts_run*.txt`: 1.09x aggregate, 15 / 15 identical) and is not the S6 result. The corrected
workload is `s6/prompts_qwen3.json`, rebuilt by `s6/make_prompts_qwen3.py` from SP1's imported texts with this repo's
tokenizer. Settings, expectations and shipping rule unchanged.
