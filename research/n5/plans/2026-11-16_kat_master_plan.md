# KAT + Carthage + Claude Code: ordered plan (2026-11-16, 10:45). Draft; moves to research/n5/plans/ when queue n34b ends.

**Status 2026-11-16 16:40 (queues n34b-d read; register G457, G460-G477).** Part A's rows are run: none of thinking,
verify, the card's sampling, the lean bundle or the header switch alone beats plain KAT, and no llama.cpp drafting
mode pays. The start gate is restated (G477): KAT passes 23.6 of 32 on average over eight rows (sd 1.6; the 26 was
the top draw) against the control's 20-21 (two rows). A single row ranks nothing (G473): variant reads need at least
3 rows a side. Kept: the header switch for interactive use (first reply 0.6-3.4 s instead of 6.4-9.1 s); open: 6
experts per token (+25% decode, quality unread). Batch verification costs 11.4 ms per row at 500 rows against 54.8 ms
per decoded token: stage 8.1's copy-run batching is sized from that curve. Next: the merge of this branch, then part B
from stage 1.

## A. Today on llama.cpp (no engine work; each step decides the next)
A1. Queue n34b ends ~11:15: read kat_verify against kat_off (26 of 32, 24.62/h); kat_keep is 23 of 32 (not adopted).
    Commit results; register from G460: copy share 46.2%, refused commands 17.3% of output, descriptions 7%,
    first-turn prompt ~540 s, the batch-saving formula, GGUF eos 248046 vs config 248044, the GGUF's source repo,
    the mrope assumption, the card's three mismatches (sampling, kept thinking, 256k), tool-call parser check, MTP option.
A2. Queue n34c (~2 h 30): probe (base, n-gram drafting, 0.8B draft CPU / GPU, batch curve) -> kat_free -> kat_card.
    Gates: kat_free adopted at >= 26 passes and > 5% more tasks/h; kat_card needs +2 passes, then a repeat (G457);
    a drafting mode is kept only if the probe shows a gain with the same answer hash.
A3. Follow-up rows, in this order, each only if its predecessor leaves the question open:
    a. doubt replay: the 5 persistently failed tasks' code regenerated with token probabilities; is the bug at a
       low-margin token? (decides ideas 3-4)
    b. kat_free + 'no description' + HINT (prediction 29.3/h [calc])
    c. the best drafting mode from the probe as a full row
    d. line-range edit tool through a small tool server (prediction -17% output [measured basis])
    e. llama.cpp slot save / restore for the system prompt (prediction -540 s per 32 tasks [estimate])
A4. Handoff: a run guide for Claude Code + KAT on llama.cpp with the winning settings, and one for Qwen3-Coder on
    Carthage; daily line in the supervisor charter.

## B. Carthage engine for KAT (plan v3, stages 1-8), levers folded in
B1. Oracle: config reader (drafted, 11 tests), tensor map, fp32 block parity, KL gate vs transformers. The branch
    merges with this first engine change (full suite on the exact tree, PR, branch deleted).
B1b. Routing statistics on real transcripts from the oracle: expert concentration and adjacent / sibling overlap.
    Decides pocket KAT, the sibling team and self-drafting (go / drop, by the batch-saving inequality).
B2. Converter with the sensitivity table, calibrated on Claude Code transcripts (lever 7).
B3. Tokenizer + template (preserve_thinking, tool-call format, eos).
B4. Native decode; B5. native prefill (next-use eviction).
B6. Snapshots, reuse, cancel; the frozen system prompt saved to disk (lever 5).
B7. E2E-2 on Carthage against the best llama.cpp row.
B8. Levers, one Tier 1 each, in this order unless measurements reorder them:
    1. copy runs + forced tokens verified in batch; edits grounded in the file text
    2. doubt channel (engine note at low-margin code tokens), then the second-self fork + differential test
    3. 64k window; then attention-history eviction with the recurrent state carrying on, against compaction
    4. pocket KAT / GPU-half self-draft (only if B1b says expert use is concentrated)
    5. expert skipping, behind perplexity and task gates
    6. MTP head (needs the base model's weights: user's yes) only if drafting pays and the 0.8B does not fit
Dropped by measurement so far: kept thinking under greedy (23 and 24 of 32); answering before asked (6% at best).
Not to be proposed: a second RAM stick.

## Predictions [calc]: 24.6 -> 28.0 (no refusals) -> 29.3 (no descriptions) -> 34.9 (saved prefix) -> 44.8 (copy batch)
## -> 67.8 tasks/h (Carthage at 37 tok/s). Each step is re-measured; a miss over 15% is a model bug.

## C. Status and order, 2026-11-18

Stage 4 (native decode): packages P1-P9, the integration and the real model's first token are committed
(621cf3f4, 94ee3754). The real file equals the kernel reference byte for byte; device memory is within 2% of the
prediction [measured]. Order from here, unchanged up to the 2026-11-24 milestone:
1. G544: the five-task Level B row through the native engine (the 12-row synthetic prefix missed its bound; the
   real-prompt row decides). A fail reopens the precision choices before any served run.
2. P10 serving safety; P12 the timed trace, after the stale figures of the stage 4 plan are regenerated (G541, G548).
3. Stage 5 prefill, stage 6 snapshots / reuse / cancel with the repeat-turn breaker (G532) and the no-training
   learning route (G533), stage 7 E2E-2 against llama.cpp's 26 of 32.
4. Full suite on the exact tree, PR, merge.

## D. After the milestone: search on top of Carthage (user, 2026-11-18)

Plan: `research/n5/plans/2026-11-18_search_and_discovery_tracks.md`. Two separate tracks: the code evolution loop
(generate by different approaches, verify with compiler / linter / tests, select, refine; judged by E2E-2 under
pre-registered controls) and, only if it shows a gain, a separate discovery system with domain evaluators. The
evaluator is never an LLM unless there is no alternative. Built outside the engine; no engine-scope growth; nothing
starts before the milestone. Lever B8.2 (the second-self fork + differential test) is the in-engine relative of
track 1 and is measured under the same controls if both are run.
