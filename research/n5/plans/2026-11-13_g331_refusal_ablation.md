# G331: refusal-direction ablation as a runtime switch (plan, 2026-11-13)

Added by the user, 2026-11-13 ("can we add abliteration opt to the engine on off", then "add it to the plan" after the
choice of technique below). Order: after the MoE step (the Claude Code deadline comes first; the user may move it
earlier). Registered as FIXES G331 in the first commit after queue 66.

## What and why this design
- Abliteration (Arditi et al. 2024, "Refusal in language models is mediated by a single direction"; Labonne's
  abliteration write-up) removes a model's refusal behaviour by projecting a refusal direction r out of the residual stream.
- Carthage applies it **at runtime, not as a weight edit**. The 7B's weights are GPTQ / BPTS bit planes; orthogonalising
  them means re-quantising (precision loss plus a new build). The runtime projection is the same math and leaves every
  weight untouched. It also works on every family and can be switched per request.
- Technique, chosen for the least quality loss without training (training is excluded by the standing rule):
  1. **Norm-preserving projection** (the "biprojected" variants): remove the r component and restore the vector's norm.
  2. **Per-layer strengths found by search** (Heretic-style): optimise per layer the direction's source layer and the
     strength, scored on two things: the refusal count on a refused-prompt set, and the KL divergence from the original
     model on harmless prompts.
  - Rejected: DPO "healing" and uncensoring fine-tunes (training). Ready-made abliterated checkpoints stay possible as
    ordinary models (conversion only) but give no switch and need a full BPTS build each.
- Limits, stated so no report overclaims: it targets the refusal behaviour only. It does not add knowledge the model
  lacks, does not touch client or system-prompt rules, and may leave some hedging.

## Change
- Where: wherever an attention or MLP output is added to the residual (the existing residual-add + norm kernels, which
  already reduce over the hidden size): `o <- o - a_l * r (r^T o)`, with the norm-preserving rescale, per row.
  `r` is a unit fp32 vector of the hidden size; `a_l` is the per-layer strength. Embedding output: the same projection.
- Knob: `CARTHAGE_ABLATE = off (default) | on`, with the direction file `CARTHAGE_ABLATE_DIR` (a sidecar next to the model, as
  CARTHAGE_ROPE_TABLE), plus a per-request field on the server (`/v1/messages` and OpenAI routes). registry + docs/KNOBS.md.
- dispatch.json: one entry (the ablate variant of the residual-add kernels), numerics class "model change (gated config)".
- Direction tool `tools/ablate_dir.py`: captures residual-stream activations at the last prompt token through the
  existing test-only capture hooks for N refused and N harmless prompts (public sets: AdvBench-style vs Alpaca-style, train /
  held-out split), computes the per-layer mean differences, then runs the strength search; writes the sidecar.

## Prediction [calc]
- Cost per token: one dot + one axpy + one norm per row per layer over hidden 3,584 (7B) = ~21k FLOPs and no extra
  DRAM pass (fused into the existing reduction): < 1% of decode and prefill.
- VRAM: r (14 KB) + 28 strengths per model: nothing for the VRAM model to change beyond a constant.
- Numerics: **off = byte_identical** (the off path keeps today's kernel unchanged, its own template instance). On is a
  different model behaviour, gated on its own.
- GPU time: direction capture ~10-15 min per model; the strength search ~1 h per model [estimate].

## Tests first
- knob parse (off default, on, anything else refused); a missing / wrong-size sidecar refuses at load.
- off: token and logit digests equal to today's references (byte identity).
- kernel: the projection vs a host reference at 7 lengths; r^T o after projection ~0; the norm is preserved.
- per-request field reaches the engine; mixing on / off requests in a batch keeps each request's own setting.

## Gates (one queue, short)
1. off == today's references (byte identity).
2. Direction + search on the held-out split: refusal rate on held-out refused prompts (the target is near 0), KL on
   held-out harmless prompts below the searched bound.
3. Quality with it on vs off: GSM8K (G266's sequential rule, margin -2.0) and ppl512 / long NLL. The cost is reported as
   measured, never assumed. The models with a direction file are listed in the model docs.
- Size: ~1 day of code plus ~1.5-2 h GPU per model. The 7B first, then the MoE model.

## Second-pass review (2026-11-13 10:50, against the code; amends the plan above)
1. **Prefix reuse would serve the wrong KV rows.** `keep_for` (capi_bpts.cpp:100-108) decides what to keep from the
   token ids alone, and `Req` (capi_bpts.cpp:31-45) carries no configuration. With G271 on by default (earlier in the
   order), a request with the switch on reuses rows prefilled with it off, and the reverse: wrong tokens, no error.
   Fix, test first: the `Reuse` record carries a stamp (switch state + the direction file's hash); a different stamp
   gives keep = 0. The same stamp on warm (H03-T) and the snapshot paths (P4 / G140 / G141). Gate: on -> off -> on with a
   shared prefix equals three fresh runs (tokens + logits digests).
2. **The premise "the existing residual-add + norm kernels, which already reduce over the hidden size" is wrong for the
   7B.** The residual writes are plain `launch_add(x, y, n)` (engine_bpts.cu:45), an elementwise fp16 add with no
   reduction, at 8 sites on 4 forward paths: :1074 / :1085, :1224 / :1231 (the draft step), :1411 / :1418 (the batch
   path), :1577 / :1585. The change is one new kernel (per row: dot, axpy, rescale, add) that replaces `launch_add` at
   those sites; launches stay equal. Cost prediction unchanged (< 1%), "no extra DRAM pass" still holds.
3. **The draft step is a captured CUDA graph** (engine_bpts.cu:1188, :1271-1303), and graphs bake the kernel and its
   arguments. "Off = its own template instance" and "per request, mixed in one batch" cannot both hold there. Options:
   (a) a process-level switch only: off launches today's `launch_add`, byte identity by construction; (b) per request: the
   kernel reads a per-slot strength from device memory, and a strength of 0 must be proven byte-identical by the digest
   gate (o - 0 * r (r^T o) = o and the rescale is exactly 1.0 in IEEE arithmetic unless r^T o overflows); (c) two graph
   sets, which doubles the graph memory (16.2 MiB at 4 slots, comment at :1327) and changes the VRAM model. Order: (a)
   first; (b) only after its digest gate. The "14 KB" VRAM line holds for (a) and (b) only.
4. Checked, no issue: the Hadamard rotation is applied to layer inputs inside the quantiser (engine_bpts.h:304), so the
   residual stream and r share the plain basis; draft and verify each project their own layer output before the add, so
   the split planes need no linearity argument.
