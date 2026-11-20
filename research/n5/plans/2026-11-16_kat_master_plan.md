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

## C. Status and order, 2026-11-18 (morning; superseded by section E)

Stage 4 (native decode): packages P1-P9, the integration and the real model's first token are committed
(621cf3f4, 94ee3754). The real file equals the kernel reference byte for byte; device memory is within 2% of the
prediction [measured]. Order from here, unchanged up to the 2026-11-24 milestone:
1. G544: the five-task Level B row through the native engine (the 12-row synthetic prefix missed its bound; the
   real-prompt row decides). A fail reopens the precision choices before any served run.
2. P10 serving safety; P12 the timed trace, after the stale figures of the stage 4 plan are regenerated (G541, G548).
3. Stage 5 prefill, stage 6 snapshots / reuse / cancel with the repeat-turn breaker (G532) and the no-training
   learning route (G533), stage 7 E2E-2 against llama.cpp's 26 of 32.
4. Full suite on the exact tree, PR, merge.

## D. Search on top of Carthage (user, 2026-11-18; revised the same day: due BY 2026-11-24, see E)

Plan: `research/n5/plans/2026-11-18_search_and_discovery_tracks.md`. Two separate tracks: the code evolution loop
(generate by different approaches, verify with compiler / linter / tests, select, refine; judged by E2E-2 under
pre-registered controls) and, only if it shows a gain, a separate discovery system with domain evaluators. The
evaluator is never an LLM unless there is no alternative. Built outside the engine; no engine-scope growth; nothing
starts before the milestone. Lever B8.2 (the second-self fork + differential test) is the in-engine relative of
track 1 and is measured under the same controls if both are run.

## E. Status, facts and the ordered plan to 2026-11-24 (2026-11-18 20:20; this section governs)

Every step: predict [calc]/[estimate] first, tests first, implement, review until clean, measure [measured], a miss
over 15% is a model bug explained before any claim; one register row per finding (research/n5/FIXES.md).

### E1. Measured on the real KAT file today (research/n5/results/n35/p12/results/, n35/drill/results/)
- Decode 32.04 tok/s at 4,096 context, 21.76 at 24,576; llama.cpp 18.92 [measured]. Counts exact: 966 launches /
  41 event waits / 1 stream wait per token; 20-row pass 1,414 launches; device memory 3,578 MiB (0.9% off).
- Quality: pooled delta-NLL +0.0026 nats on 7,766 tokens against the fp32 oracle over the cbin's own W4 weights (gate 0.05;
  G544). CORRECTED 2026-11-19: against the real bf16 model native is +0.0173 nats (KL 0.0280) and llama.cpp's Q4_K_M
  GGUF -0.0036 (KL 0.0076): the GGUF is the more faithful KAT; native's gap is its format (G631, G637). Quantisation
  as a whole costs about 0.026 nats (S2): numerics are not the quality bottleneck.
- Decode token at 4,096: CPU experts 17.9 ms (58%), GPU 8.0 ms, rest 5.3 ms. At 24,576: attention kernel 11.7 ms
  (43 GB/s, bound by each warp's serial walk), CPU experts +4.8 ms (cache 1,348 -> 1,060 blocks as K/V grows).
- Prefill: TTFT 21.3 s at 4,031 rows, 208.4 s at 24,447. At 24,447: attention 99.4 s (48%), linears 43.8 s, MoE
  27.4 s, DeltaNet step 26.3 s (35.8 us per row per layer, serial), idle 5.8 s.
- The cost model is recalibrated to these (ee888992): decode and TTFT within 15% at both ends, one rate fitted at
  4,031 rows and held out at 24,447 (+2.9%).

### E2. Done today (all pushed to research/n35-kat-oracle)
P10 serving safety (1ba8da30), stage 5 P1 cost model (85c0d5eb), 15 stage 4 review fixes (6fcf4717), P12 prep
(bf2668d1), KAT serves with reuse off by default (a63b5df2), the search loop hardened to the reviewed plan
(0bec27ec), P12 measured (eee51e4f), stage 5 P2 row-invariance (c4511489: classes 1-16 / 17-47 / 48+), the batched
combine's FMA made explicit, byte-identical (94f86f2a, G609), stage 6 P1 save/restore in one sync (10d79380), the
drill-down (31f04135), the recalibration (ee888992), the hook runs the register tests (aa53ed6d). Plans reviewed:
tracks (2 rounds), stage 5 (2), stage 6 (4, the last two from an outside review: G607).

### E3. The ordered plan (each item: what, gate, register row)
1. **Stage 6 P2** snapshots inside a group (in review fixes: a copy race after a mid-group failure, a hidden wait at
   harvest; the split-at-600 case is a strict xfail P3 must pass). Gate: its tests, nsys 0 added waits.
2. **Stage 6 P3, THE CRITICAL PATH:** the snapshot store and the reuse rule in the C ABI. The restore point is a
   function of the prompt's tokens alone (exact token-id comparison), a continuation restores the last multiple of R
   and replays. Gates (G431 a-f, G607 a-f, round 4): the four prefix cases (grows, shrinks, changes, below the first
   snapshot), a repeated 20-turn conversation identical, alternating and interrupted conversations on the one slot,
   eviction never changes an output, compaction invalidates. Each against a cold engine by token ids, logits hash and
   the state digest (needs the C ABI digest, G608 d). Prediction: a warm turn's TTFT = its new rows only, re-predicted
   from the recalibrated model before the run [estimate]. Measured in its queue: snapshot and restore latency, peak
   RSS, evictions, replay rows, cold against warm TTFT.
3. **Stage 6 P4** cancel inside a group; **P5** server lines and metrics, the repeat-turn breaker as detection only
   until G532 records its action; P6 (disk prefix) only with a verified model digest (G600 a).
4. **Stage 5 P3** derived R, g and threshold from the recalibrated model (G615 d: the model now says g = 1 at R = 512
   where the engine shares 3), the closed rule of stage 5 review round 2.
5. **Prefill speed levers, one gate run for both** (G614):
   a. flash prefill attention (PA2) for head_dim 256: attention 99.4 s at 24k; if 3x faster, TTFT 209 -> about 145 s;
   b. the chunked (chunk-parallel) gated delta rule in place of the serial step: with (a), about 120 s at 24k and
      21 -> about 14 s at 4k [estimate].
   Both are reassociations: Level B pooled delta-NLL <= 0.05 nats on the five tasks, plus TTFT A/B.
6. **AS1 at head_dim 256** (G613): built and reviewed, byte-identical, x0.845 per launch; ships after stage 6 P2
   (same files) with a KAT A/B in the next KAT queue. Expected about +3% tok/s at 24,576 [estimate].
7. **Stage 7 E2E-2 on native KAT** against llama.cpp's 26/32 (mean 23.6 over eight rows, G477) under the reference rows' own budget (375 s per task, research/n5/gpu_queue_n34a.sh; measured 2026-11-19: 20/32 twice, G627); reported both as tasks solved and as completion within budget. With it, Track 1's four matched
   rows in the frozen order B1, S1, S2, B2 (after T1.5's dry row on KAT on tasks outside the 32, then T1.3 freeze).
8. **Decode speed levers, after stage 7 or in its gaps:**
   a. prompt-lookup speculation (copy-from-context drafting): one verify pass loads each expert once for several
      tokens; pays only if a 9-row verify yields about 4.9-6.4 tokens [calc, earlier study]; rejected tokens need the
      recurrent state restored (stage 6's one-sync restore, about 10 ms on KAT [estimate]): measure the restore first;
   b. int8 K/V cache: halves K/V VRAM so long context keeps more expert blocks (+4.8 ms at 24k): precision gate;
   c. long-context decode attention beyond AS1: the byte-identical score-precompute split (no gate) or DT1-class
      warps per head (gated): 11.7 -> about 4 ms at 24k [estimate].
8b. **Context 32k, then 64k (user, 2026-11-19 13:21; G626).** KAT keeps a growing K/V cache on 10 of its 40 layers only:
   20,480 B per token [calc = 480 MiB measured at 24,576]. After the weights about 1.7 GiB of VRAM is left for the K/V
   cache and the expert cache together, so:
   a. **32k (max_len 32,768):** K/V 640 MiB, about 100 fewer expert blocks; predicted decode about 18-20 tok/s at 32k
      and cold prefill about 3.5 min [estimate, the recalibrated cost model]; restores and replays as at 24k. Gate:
      the default fit admits it (expert_fit.h), the reuse tests at 32k, and a KAT queue measuring decode and TTFT at
      24k and 32k with a warm-turn conversation to 32k. Ships as the server default if decode at 24k does not drop by
      more than the noise floor and Claude Code sessions in the stage 7 transcripts reach past 24k; otherwise a flag.
   b. **64k (max_len 65,536) with an int8 K/V cache:** K/V 1.25 GiB in fp16 would leave almost no expert cache, so 64k
      needs int8 K/V (640 MiB at 64k): a precision change through the Level B gate, plus an int8 decode and prefill
      attention path at head_dim 256. Predicted decode about 15 tok/s at 64k, cold prefill about 12 min [estimate].
      Snapshot RAM at 64k: 128 grid points x 65.9 MB = 8.4 GB, so the snapshot interval becomes a choice (k x R,
      G619 d) within the RAM cap (G620 a). Built only if the stage 7 transcripts show sessions near 32k.
   c. **128k and 256k (the model's native 262,144) are not practical on this 4 GB GPU:** the K/V cache (2.5 / 5 GiB
      in fp16) does not fit, streaming it from host RAM gives about 1-2 tok/s, and a cold prefill takes from 45 min to
      hours [estimate]. Nothing in the engine is fixed at 24k, so a larger GPU raises the limit with the same code
      (portable-for-new-hardware rule). YaRN beyond 256k is out of scope.
9. **Quality (judged by tasks solved, not nats):** the six failing E2E-2 tasks (G532) are the targets: the search loop
   (Track 1, G558), the lessons file through MCP search (G533), the repeat-turn breaker (G532). Track 2 (G559):
   T2.2-T2.4 with its own frozen comparison rules (tracks plan section 11). Model ablation (G562) only as its own
   paired A/B where only the model hash differs.
10. **Close-out:** full suite on the exact tree (tools/run_suite.py, about 4 h 22), PR, merge, branch deleted locally
    and on GitHub, the handoff document. After the milestone: G610 contraction audit, G601 c strict parsing.

### E4. Days [estimate; re-planned in the charter's handoff line each evening]
- 11-18 night: E3.1 committed; E3.2 started.
- 11-19: E3.2 reviewed and committed; E3.3; one KAT queue: P3's reuse measurements + AS1 A/B.
- 11-20: E3.4; E3.5 a and b in parallel worktrees, one gate queue; T1.5 dry row, T1.3 freeze.
- 11-21: E3.7, the native baseline and Track 1 rows overnight (each E2E-2 row about 1.3 h [measured on llama.cpp]).
- 11-22: E3.8 a-c by measured payoff and E3.8b a (32k); Track 2 T2.2-T2.4; E3.8b b (64k) only if the stage 7
  transcripts call for it.
- 11-23: E3.9 remainder; the full suite starts on the exact tree.
- 11-24: PR, merge, handoff.
If a day slips, E3.8 and the ablation go first; E3.2, E3.7 and the close-out never slip.

### E5. The goal and the standard (user, 2026-11-19 14:16: the goal is every E2E-2 task solved, 32 of 32, not a result
near llama.cpp's; restated from the same day's 14:11)

The user: llama.cpp with the KAT GGUF is not the standard; Carthage can do better, and the combination is to be a
breakthrough. llama.cpp stays a yardstick, never the target. The standard on each axis is the model itself or the
hardware's limit:
- **Quality:** the bf16 original model, by Level B against S3's bf16 FloatOracle (pooled delta-NLL, KL, top-1). Native:
  +0.0173 nats [measured]; llama.cpp's GGUF: -0.0036 [measured]; target: at or below the GGUF (G637, a better format). llama.cpp's GGUF is measured the same way (G631) so "more faithful" is a number, not a belief.
- **Speed:** the GPU's bandwidth floor (85-90%, D12) for decode; warm-turn TTFT against a cold prefill; tasks per
  hour on E2E-2.
- **Tasks: the target is 32 of 32.** Every failing task gets its own diagnosis (the failure point, the cause, the lever:
  research/n5/results/n35/stage7/failures.md) and its fix is measured on that task first, then in full rows (at least 3,
  task by task, G473). llama.cpp's rows are a comparison line in the report, never the bar.
- **General, never tuned to the tasks (user, 2026-11-19 14:19).** Only general mechanisms count as fixes: the breaker,
  decoding, the search loop judged by tests, general lessons, engine and prompt-handling fixes. No task-specific
  prompt, hint or lesson; the prompt-hygiene check (no task, file or function name of either set) covers every prompt,
  approach and lesson. The 32 E2E-2 tasks are now seen; every claimed gain must also hold on a held-out public set
  (the Python exercises of the Aider Polyglot benchmark, research/n5/results/n37/heldout/, download approved by the
  user, frozen by hash, never used for diagnosis or tuning) (G633).
- **Decoding:** greedy stays the testing mode; seeded sampling (deterministic per request, the model card's settings)
  is built as an option and compared with greedy and the breaker over 3 rows each; the winner becomes the default
  (G632).
- **Breakthrough levers, in order of measured payoff:** the loops (the breaker, measured on the loop tasks now); the
  numerics only if G630 shows they matter; 32k context (E3.8b); decode levers (E3.8); the search loop judged by its
  frozen rule.

