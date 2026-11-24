# AI panel review of the master order (2026-11-04, E15 part 2)

## Setup
- mcp ai-chat, goal "verify": 6 answers from 5 families (DeepSeek and Mistral answered through fallback models; Kimi
  partly audited the prompt itself).
- The prompt was a generic summary of the stage order and the hard rules, with no code.
- Every answer gave the verdict FAIL.
- Verdicts are mine, checked against the code and the register: a vote is not evidence.

## Points, with how many answers raised them, and their dispositions

1. **A1 is made default (stage 2) before the full cost model (stage 3): 6 / 6.** Partly accepted.
   - The rule is met for A1 itself: its prediction exists and held within 4% (queue 13, pred_check 16 / 16).
   - Flipping before stage 3 is kept, deliberately: the cost model is then calibrated on the path that ships, not on
     AS1 and then again.
   - Accepted from ChatGPT: the flip also changes short contexts, and they were never measured. So stage 2 now
     requires the frozen speed-matrix cells (128-4,096 tokens, 1.5B / 3B) with DT1F on and off, plus queue 14's D8
     check, before the flip.
2. **Duplicates are merged only in stage 4: 5 / 6.** Accepted.
   - Calibrating D5 on duplicated code and then recalibrating after the merges wastes queues, and it breaks the
     one-implementation rule for longer.
   - Change: byte-identical merges (H1) land in stage 3 before their kernels are calibrated. Merges that change
     numerics go through their tier's gates.
3. **Stage-1 engine changes (G4, G6) have no prediction: 3 / 6.** Accepted.
   - Each stage-1 engine change now carries its hand roofline prediction. Until D5 exists, hand estimates are
     allowed if labelled as such.
   - G6 (capture at load) also updates the VRAM model (AGENTS.md rule 3).
4. **The cost model has no validation step: 1 / 6.** Accepted as a criterion.
   - D5 passes on predictions of measurements it was not fitted on (leave-one-out / held-out rows), not on its
     calibration rows.
5. **Serving (stage 6) before the quality tiers (stage 7): 2 / 6.** Refuted.
   - Serving uses the tiers already claimed. New tiers are new artifacts that serving loads like any other.
   - Accepted from ChatGPT: dense P3 reuses the 7B's scheduler and KV abstractions (built in x5), so there is one
     implementation, designed with the 7B's split memory in view.
6. **The 7B track is too late: 4 / 6.** Mostly refuted.
   - The 7B correctness items (G1: refuse unimplemented features) are already in stage 1. The rest of Track L is
     coverage and speed, ranked like everything else.
7. **The validation ladder and the GSM8K protocol come too late: 3 / 6.** Partly accepted.
   - The F1 protocol is in stage 0, frozen before any recipe-change measurement.
   - V4 (one regression model per certified family) is in stage 3, before Track A's GPU validation.
   - The new held-out set (F3) is needed only for Qwen2.5 recipe decisions (stage 7).
8. **Stage-0 numbers are provisional yet feed later decisions: 2 / 6.** Already accepted from Codex #10.
9. **No common run matrix for the queues: 2 / 6.** Already accepted from Codex #13: per-stage queue manifests.
10. **CUDA graphs captured before the VRAM attribution lock in waste: 1 / 6.** Refuted.
    - Capturing at load changes when graph memory is taken, not how much. The VRAM model counts it (point 3).
