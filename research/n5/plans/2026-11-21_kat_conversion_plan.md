# KAT conversion: analysis and plan (2026-11-21; register rows G741, G742, G747, G748)

## Findings [measured unless marked]
- G741 (finding): the GGUF is not a like-for-like 4-bit file. 21.39 GB against 18.77 GB (4.94 against 4.33 bits per
  weight); built with an importance matrix (802 chunks); Q6_K on dn_qkv, the head, half of q and 20 of 40 expert-down
  layers; Q8_0 on k, v, 14 of 30 dn_out, half the shared expert; Q5_K on o. G637's "about the same size" is wrong.
- Ours: plain min/max rounding, groups of 128, no calibration; only v and the embedding at W8.
- Engine arithmetic (fp16 stream, INT8 activations, kernels) costs KL +0.0004 of 0.0280: the loss is the weights.
- Fit tasks (evalfit.json), KL to bf16: default 0.0217; search on all W4 0.0162; dense W8 0.0078; + search on
  experts and head 0.0070; + experts g64 0.0070. So with the dense classes exact-ish the file is at the GGUF's 0.0076:
  the gap is the eight dense classes (dn_qkv, dn_z, dn_out, q, q_gate, k, o, shared; about 2 B weights).
- Dense W8 costs 0.78x decode: +675 MB read per token (+5.4 ms) and 404 fewer expert-cache blocks.
- Never tried on KAT: GPTQ (exists for the dense families: scripts/gptq_v2.py), dense groups of 64, W6 dense (G656),
  mixed widths per class chosen by measured error per byte. "Search on all W4" (KL -25%, zero speed cost) was measured
  and not shipped because the gate was all-or-nothing. The "80% / 1.1 GB" in G637 has no source file.

## G742 plan: dense classes at 4 bits with error compensation, widths by error per byte
Prediction [estimate]: dense GPTQ W4 g64 + search on experts/head: KL 0.010-0.013 on the fit tasks, decode 0.98-0.99x
(dense bytes 4.25 -> 4.5 bpw: +65 MB read per token, +0.5 ms; +66 MiB VRAM, about 41 cache blocks). With W6/W8 kept
only on the classes GPTQ leaves worst, target KL <= 0.0076 at decode >= 0.93x. Tier: precision. VRAM model: the fit
line and dispatch entry (G658) in the same commit as any shipped file.
1. calib.py: full X^T X for the eight dense classes (2048^2 or 4096^2 per linear), general text, never the task sets.
2. Offline proxy per class: output error under X^T X for min/max g128, search g128, search g64, GPTQ g128, GPTQ g64,
   W6, W8; with bytes per token from the cost model. Pick the cheapest set predicted at or under the GGUF's KL.
3. evalfit (CPU oracle over the dequantised weights, fit tasks) on 2-3 sets: fail-fast gate before any file.
4. Convert; Level B against bf16 on more than five tasks (G655: gate on KL); decode row; then one E2E-2 row.
CPU steps run under the measuring lock (they would slow the CPU experts of any row in flight).
Fallback already measured: search on every W4 class (KL 0.0162, zero cost) ships if 2-4 fail.

## Audit of 2026-11-21 09:20-09:45 (project record, speed budget, literature, DeepSeek): what changes in G742
Sources: three read-only reviews (register / ROADMAP; P12 decode split; papers) and one DeepSeek answer
(its citations for "JARQ", the 3,808-measurement sensitivity sweep and the softmax
reparametrisation of the head were NOT confirmed by the literature review: unverified).
Decisions, each with its evidence:
1. Round 1 stays GPTQ W4 on the eight dense classes: the large published step is RTN -> GPTQ (Llama-2-7B 6.11 -> 5.83);
   every successor (GPTAQ, MagR, CDQuant, QuantEase) adds 0.05 to 0.25 ppl at 4 bits [literature].
2. Calibration 16 sequences x 4,096 (65k tokens; amended 09:50 for long context): the standard is 128 x 2,048; the published overfit of small
   Hessians grows with K [literature + DeepSeek]. A damping-0.1 row is added (the project never varied damping).
3. Act-order + MSE stays its own row: 7B -0.7% ppl, 1.5B / 3B worse [measured, G204, historical].
4. Round 2 if the best row is between 0.0080 and 0.0162: W5 / W6 before W8 (0.6B: all-W5 beats every W4/W8 mix at
   equal bytes [measured, ROADMAP section 4]; G656 +290 MiB [calc]); check the pair fusion of dn_qkv / dn_z first
   (engine_forward.cu launch_qlinear_pair, read not run). Then GPTAQ (quantised-input correction) and a least-squares
   scale re-fit, each as one row.
5. Not pursued: rotations (online Hadamards; doubtful at group 128), low-rank compensation, frequency-based expert
   bits (EAC-MoE, Mixture Compressor: overfits the calibration domain), expert GPTQ (OLMoE 10.85 vs 10.82; KAT g64 and
   search on experts: nothing), head tricks (head W4 costs 0.0007).
6. Part of the gap to the GGUF is bits, not method: Q4_K_M is 4.9 bpw with 32-weight sub-blocks [literature]; imatrix
   alone is worth 10 to 30% of KL in community tests.
7. Calibration text: code + tool-call transcripts are recommended for a coding model [DeepSeek, unverified]; the
   set already has source code; a mixed-domain row is a candidate after round 1, never the task sets.
8. Before any GPU row of a converted file: bit-exact round trip against the GPTQ source (G216), head width audit
   (G215), header keys accepted (G218).
Speed (separate from fidelity): 57% of a token is CPU experts on cache misses (17.9 of 31.2 ms [measured, P12]).
Smaller experts: 3.25 bits = 34.5 to 39.3 tok/s [calc], rejected 2026-11-20 as W3 and unsafe on a uniform grid
[literature: sub-4-bit needs route-weighted per-expert objectives]; k = 7 experts +8 to 10% on llama.cpp [measured],
no native row; cache constants G496 +1.6 tok/s [calc]; certified head G136 up to 3% [calc]; symmetric experts +2%
[calc], blocked by G508. Missing: the CPU kernel's rate on 3-bit codes, a native k = 7 row, G494.

## Tool use (audit 2026-11-21 09:35-09:50: project record, web research, DeepSeek answer not kept in the tree)
Finding [measured, project record]: the stable tool-use failures are not the conversion's. The same tasks fail on the
GGUF (logstats 8 of 8 rows, paginate 7, inventory 7, winner 7, version 6, wordfreq 5); malformed calls are ~0 on native;
native W4 scores 25.5 against 23.6. Largest class: 39 of 74 failing runs stop after an edit with wrong code, no loop.
Never measured: fidelity by token type; any E2E row on a higher-fidelity native file.

### Conversion-side additions to G742 (each a measurement first)
C1. Scorer: break Level B / evalfit KL and top-1 down by span: tool-call tags, tool name, parameter keys, parameter
    values (Edit old_string apart), prose. Report mean and the 99th percentile. CPU only, on existing references.
    Predicted [estimate]: KL in tags / names / keys under the prose mean (they are high-margin); values near the mean.
C2. First-call exact match against bf16 per task (W4, GPTQ candidates): the cheap agent-level fidelity number.
C3. Head: W6 head row only if C1 shows the loss at near-tie value tokens (GGUF head is Q6_K; ours W4 costs 0.0007
    nats overall). +135 MB read per token = +1.1 ms, about 0.97x [calc]; so it needs its evidence.
C4. Calibration row "template": Grams from text rendered in the model's own chat template (system prompt, tool
    definitions, calls and results built mechanically from repository source, code and some multilingual text for
    expert coverage), never the task sets. Published gain at 4 bits is small (task-informed calibration +1.8 pp at
    2 bits; a quantiser author's test "less to gain than hoped"): one row, kept only if KL on tool spans improves.
C5. Long context: calibration at 4,096 (done), Level B on transcripts of 8k+ tokens, and one long-session row before
    a file ships (EMNLP 2025: 4-bit loses most on long inputs; GPTQ flips far fewer decisions than plain rounding).

### Server / decoding candidates the research adds (own register rows; not part of the conversion)
S1. Failed-call records: a failed call left verbatim in the transcript raises exact repetition (0.06 -> 0.54
    published, small models); "do not repeat" does nothing; replacing the call text by a description removes 76%.
    Candidate: mask the exact failed call string at the decoder on a completed repeat (G701 revised) and name the
    corrective next call in the error text (45% -> 84% recovery published).
S2. Vendor regime: the model card's own Claude Code evaluation used sampling with thinking on and preserved.
    Greedy + thinking off is outside it: the thinking / sampling arms move up, after the G740 instrument fix.
S3. Check that no thinking block or system message is silently dropped or merged in the rendering (llama.cpp's
    early-stop bug of that kind was fixed in a PR), and that the parser repairs the known duplicate close tag
    (about 1 in 128 calls on the base model) instead of dropping the call (G686).
S4. Grammar only inside an opened tool call (names, required keys; values free; never force a call): removes
    hallucinated tools; costs judgment if it forces calls. Low priority: 0 parser rejections today.
S5. Masking old tool observations with the prefix byte-stable (matches summarisation at half the tokens,
    published): for long sessions, with compaction (G407 / G408).
S6. Strip the client's per-request attribution line for cache stability: already done (the server drops it).
Unverified: DeepSeek's "tool-call accuracy 99% -> 70% by 8k tokens" (correlational community report) and its
sensitivity percentiles; not used.

## Thinking and sampling in the conversion (2026-11-21 09:55; reasoning, to be measured)
What a conversion can do is preserve the model under the regime it is served in; three places take the regime in:
T1. Gate metric. Under sampling the served distribution is softmax(logits / T) cut to top-k and top-p, not the
    argmax. The scorer adds, on the same references: KL at the card's settings (T 0.6, top-k 20, top-p 0.95; and
    T 1.0), and the overlap of the top-20 sets. A candidate file passes on greedy KL AND on the served-regime KL.
    Expected [estimate]: T 0.6 weights near-tie tokens more, so the dense-class gain shows larger there.
T2. Calibration text. A row whose Grams come from the model's own output in the served regime: generic prompts (not
    the task sets), the chat template, thinking spans and tool calls, generated by the GGUF on llama.cpp (fast), then
    fed to the bf16 oracle for the Grams. Replaces C4's mechanical transcripts if it scores better on tool and
    thinking spans. C1's span breakdown gets a "thinking" class.
T3. Budget. Thinking multiplies generated tokens and, when preserved, the context: decode tok/s and VRAM at long
    context weigh more, so byte-neutral formats rank first and any added dense byte is priced at the native context.
    The expert-cache replay (hit share) must include thinking transcripts: routing on reasoning prose may differ from
    code [unmeasured].
Speed side of sampling: top-k on the head output costs one partial sort per token [calc: negligible against 31 ms];
the seed is part of the recorded config, so the same host, config and seed give the same tokens.
Order: the regime itself is decided first by task rows (llama.cpp so far [measured]: thinking on 24, card sampling 26,
greedy mean 23.6 sd 1.6, one row each: no difference shown; thinking + sampling together never run).
