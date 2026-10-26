# SP1 - exact prompt-lookup speculation on today's engine (pre-registration, 2026-10-11, before any run)

Plan item: BACKLOG SP1. Engine: certified F2 source + a host-only counter in `carthage-native lookup` (proposal rate,
accepted tokens per proposal); binary build/carthage-native.sp1 (kernels identical to F2 cert; the certified binary is
not touched). Prompts: results/step5/sp1/make_prompts.py (new set - the 2026-09-30 set was not kept, so comparisons
with it are descriptive only): code_edit, quote, json, summarise, chat. Settings: adaptive K up to 8 (K = -8), ngram 3,
max_new 256, greedy; 3 repeats, median speedup per prompt. Models: Qwen3-0.6B, Qwen2.5-1.5B, Qwen2.5-3B (head4 recipes).

Expectations stated now:
1. Exactness: speculative tokens identical to plain greedy in every run (the claim speculation rests on).
2. Ordering per model: code_edit > (json, quote) > summarise > chat.
3. chat: proposal rate < 20% of passes and speedup 0.95-1.05x. If the proposal rate is ~0, chat stops here and a flat
   number is NOT reported as a result (BACKLOG rule).
4. code_edit on 3B >= 2x (2026-09-30: 3.35x on a different prompt); 0.6B lower than 3B (a faster plain step leaves
   less for a verify pass to win; the K-row verify costs relatively more on small matrices).
A result outside these is recorded as a miss with its size.
