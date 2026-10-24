# LH1 pruned-argmax LM head - offline study (2026-10-11)

Tool: tools/lh1_head_prune.py (real final states, WikiText-2, 3 windows x 256 positions; W4 head decoded from the .cbin
exactly as the GEMV reads it; decoded argmax == engine argmax 3/3). Per-model tables: RESULT_q06.md, RESULT_q15.md.

Findings:
1. **Basis correction:** the engine runs the LM head WITHOUT the Hadamard rotation (norm_quant(final_norm_, false)),
   so the backlog's "after the Hadamard" premise was wrong; the plain basis is the head's basis.
2. **Threshold matters:** the backlog rule named no threshold. A (exact top logit) is an oracle. B (best lower bound
   from the prefix pass alone) certifies almost nothing at f <= 0.8 (0.6B 9.3%, 1.5B 0%). C (full logits of the 8 rows
   with the largest prefix dot, exact, a small third stage) matches A to 0.1 pt: the winner is among the 8 best
   prefixes. The rule is applied to the best IMPLEMENTABLE threshold (B or C); this choice was made after seeing A -
   recorded as such.
3. **Qwen3-0.6B: SURVIVES** - f = 0.8: 98.9% of rows out (median; p10 87.3%), head bytes saved 17.7% (p10 8.1%);
   f = 0.75: 92.5% / 14.3%. Cause: energy concentrated in a few early dims (dim 7 alone 17% of ||h||^2); tail mass
   past f = 0.75 is < 8%.
4. **Qwen2.5-1.5B: KILL** - f = 0.8: 38.4% out, 0.1% bytes; best 9.4% at f = 0.9 (> 0.8).
5. Price on 0.6B: head ~0.44 ms of 3.55 ms at 98% of DRAM -> 17.7% = ~0.08 ms, minus two extra small stages ->
   <= ~0.06 ms (~1.7% U1), greedy / top-k only (no full logits), p10 position saves only 8%.

Verdict: LH1 survives its kill rule on 0.6B only; 1.5B killed. A prototype is FILED as LH1b (not built in this
item - no-drift rule), ordered after SP1 by price. Idea filed with it: an offline permutation of input dims by energy
(the head's layout is [K/8][N], so a fixed reorder of K is free at load) could move the cut below f = 0.75 - and may
rescue 1.5B; hypothesis only.
