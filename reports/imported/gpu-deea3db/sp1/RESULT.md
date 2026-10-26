# SP1 RESULT (2026-10-11): exact prompt-lookup speculation on the F2 engine

Runs: results/step5/sp1/runs.txt (3 repeats per model; repeats agree within 0.01x). Binary build/carthage-native.sp1
(F2 kernels + host-only proposal counter). K adaptive up to 8, ngram 3, max_new 256, greedy.

| Model | aggregate | code_edit | quote | json | summarise | chat | proposal rate (all) |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B (plain ~309 tok/s) | 1.41x | 2.19x (48%) | 2.08x (26%) | 1.31x (36%) | 1.11x (20%) | 1.00x (2%) | 19.7% |
| Qwen2.5-1.5B (~162) | 1.84x | 2.79x (83%) | 3.97x (92%) | 2.17x (38%) | 2.38x (48%) | 1.00x (2%) | 24.4% |
| Qwen2.5-3B (~86) | 1.54x | 1.59x (31%) | 2.51x (38%) | 2.16x (45%) | 1.26x (24%) | 1.00x (0%) | 19.6% |

(per-task % = passes where the drafter proposed anything)

Against the pre-registration:
1. Exactness: 45 / 45 runs token-identical to plain greedy - INSIDE.
2. Ordering code > (json, quote) > summarise > chat: 0.6B INSIDE; 1.5B MISS (quote 3.97 > code 2.79, summarise 2.38 >
   json 2.17); 3B MISS (code 1.59 below quote / json). The gain follows how much each model's ANSWER copies the prompt
   (proposal rate), which differs by model on the same prompt - task labels do not order it.
3. chat: proposal rate 0-2%, 1.00x - INSIDE; per the BACKLOG rule chat stops here and is NOT reported as a result.
4. code_edit 3B >= 2x: MISS (1.59x; 31% proposals - the 3B answer rewrote more than it copied). "0.6B below 3B": MISS
   on code_edit (2.19 vs 1.59) and on aggregate it holds only vs 1.5B / 3B by 0.13 / 0.43x.

Reading: on copy-heavy tasks exact lookup speculation still gives 1.3-4.0x on today's engine with zero quality cost;
on open chat it does nothing (no proposals). Cheaper multi-row verify helps exactly the passes that propose.
Not a new kernel lever; a SERVING DEFAULT question (lookup on for greedy requests: chat costs ~0) - filed for 5.8.
