# G374 a + G356 c: exact copy drafts on the MoE (plan, 2026-11-14)

## Why
E2E-2 on the 30B (queue n32k, `run,terse`): decode is 73% of the wall, and Edit arguments that copy text already in
the context (old_string, unchanged new_string lines) are ~25% of the output tokens [measured]. Dense engines already
verify a prompt-lookup draft in one multi-row pass and keep plain greedy's tokens (`cdense_stream`, `verify_greedy`,
tests/test_dense_lookup.py). The MoE has no refusal anywhere: speculation is off only because no policy names it, it
has no CUDA graphs, and its 2..47-row expert path is slow (all experts on the CPU, a full stream sync per 16-row
sub-chunk, NE1 cache and HG1 overlap unused).

## Today (code map)
- Draft and accept: native/capi_dense.cpp:496-535; verify: engine_forward.cu:1107-1125 (1..16 rows); rollback sets
  `lens_`.
- MoE expert rows: 1 row = HG1 + NE1 (GPU-resident experts, one row) + CF1 `cm_experts_accumulate_row_y` (CPU, one
  row); 2..47 rows = `cpu_experts` over `cm_expert_accumulate` per distinct expert; >= 48 = PCIe ring.
- One-row token 42 ms, ~30 ms of it CPU experts bound by DRAM (17.37 GB/s, ~204 non-resident expert blocks of 2.5 MB).

## Step 0: measure what exists (no code; one short GPU step, folded into the next queue)
`carthage-native lookup 30b.cbin prompts.json K ngram max_new` on prompts cut from the E2E transcripts (a turn that
ends just before an Edit whose old_string copies a Read result), K = -4, -8, -16, ngram 0. It prints plain and
lookup tokens, tok/s, tokens per pass, and whether they are equal. It answers, before anything is built:
1. Exactness of M-row passes against one-row passes on the 30B shape (non-expert fusions that are one-row only, the
   long attention class, the CPU expert bodies). Unequal tokens = stop: find the diverging layer first (G355 c tools).
2. Acceptance: tokens per pass on real Edit turns (the offline replay said 1.64 over all text; copies should be
   longer).
3. The cost of today's M-row pass at M = 2..16, the baseline the new path must beat.
Prediction [calc]: tokens equal (CF1 and cm_qlinear do the same per-row arithmetic; the G355 c probe found partitions
digest-equal); today's pass costs >= 42 ms x distinct experts / 8 with no cache hits, i.e. ~130 / 205 / 320 / 460 ms
at M = 2 / 4 / 8 / 16 (distinct experts per layer 13 / 20.5 / 32 / 46 at 47% hit unused) -> speedup < 1 except on
long accepted runs; this is the number that sizes G356 c.

## Step 1 (G356 c): the 2..16-row verify class
In `moe_block`, extend the HG1 branch from S == 1 to S <= MOE_ROWS (16):
- `launch_ne1_experts` over M x k slots: M quantised input rows, `a_rows` maps slot j to row j / k; `ne1_hy_` and the
  scratch grow by x M (VRAM: 16 rows x 8 slots x H floats, < 1 MiB; recorded in the post-load admission).
- `cm_experts_accumulate_rows_y`: the distinct non-resident experts of the M rows, each read from DRAM once, the
  column-pair body over that expert's rows, then per row the combine in ascending expert order, exactly CF1's order.
- `ne1_plan` (cache admission) stays driven by one-row passes only, so placement, and with it the cache content,
  does not depend on whether a draft was tried: same host and config, same tokens and same later hit share.
- One implementation: the one-row CF1 entry becomes the M = 1 case of the rows kernel if byte-equal (test), else a
  register row.
Numerics tier: byte_identical (gate: tokens and per-layer digests equal to one-row passes on a tiny many-expert MoE
at M = 2, 3, 8, 16 for every placement, and on the 30B through step 0's command).
dispatch.json: new entry `moe.rows_hg1` (2..16 rows), `moe.subchunk16` narrowed to 17..47; `spec.moe.lookup`.
Prediction [calc]: pass cost = 42 ms x (non-resident distinct experts / 4.2 per layer) for the DRAM part:
M = 4: ~95 ms (4 tokens: x1.8 on an accepted run); M = 8: ~150 ms (x2.2); M = 16: ~215 ms (x3.1); a fully rejected
draft of M rows wastes pass cost - 42 ms.

## Step 2 (G374 a): the policy
- Adaptive K as dense (start 2-4, double on full accept, acc + 1 on a miss), ngram 0 suffix rule, cap 15 drafts.
- Proposal gate from the cost model, not a constant: draft only when expected accepted tokens x 42 ms exceeds the
  pass cost at that M (acceptance estimated from the running accept rate of the request; the match length of the
  suffix is the stable input). Recorded per GPU and model in spec_policy.json by an A/B, as for the dense entries.
- Server: `--spec-policy` entry for the 30B; default off until the E2E row passes.

## Gates and decision
1. Step 0 tokens equal (else stop).
2. Unit: tiny MoE row-count invariance; lookup == plain greedy at stops and at the context limit (the dense tests
   parametrised over the MoE); test_dispatch_kernels for the new class.
3. Tier 1 A/B on the Edit prompts: tokens equal, decode speedup >= 1.15 on them and >= 0.99 on a prompt with no
   copies (the policy must not cost when nothing repeats).
4. E2E-2 (32 tasks) `run,terse` with the policy: the same passes (exact), wall -8% or better. Prediction [calc]:
   25% of output tokens copied, x2 on them -> -12% of decode, -9% of wall; the earlier -15 to -20% assumed x3+.
Build step 1 only if step 0 shows equal tokens and >= 4 tokens per pass on Edit turns; otherwise the row closes
with step 0's table.

## Risks
- Non-expert row-count variance on the 30B (step 0 decides).
- Tiny models cannot exercise many distinct experts: the unit model needs >= 32 experts, 8 per token.
- HG1 flag and buffer protocol with M rows (the CPU experts of layer l run during layer l + 1's GPU work).
- CPU compute above ~4 rows per expert (G326): priced by step 0's M = 16 row.

## Codex plan r1 (2026-11-14): taken / declined, and the corrected price
Taken:
- 8 (the arithmetic was inconsistent). One model for both paths [calc]: pass = 12 ms (non-expert) + 30 ms x
  (expert blocks read from DRAM per layer / 4.24). Blocks per layer: today's M-row path reads every distinct expert
  (13 / 20.5 / 32 / 46 at M = 2 / 4 / 8 / 16); the step 1 path reads the non-resident 53% of them.
  Today: 104 / 157 / 238 / 337 ms against 84 / 168 / 336 / 672 ms of one-row decoding: x0.81 / x1.07 / x1.41 / x1.99
  on fully accepted passes. Step 1: 61 / 89 / 132 / 185 ms: x1.38 / x1.89 / x2.5 / x3.6. So the existing path may
  already pay at M >= 8; step 0 measures it before anything is built.
- Step 0 becomes a paired E2E row, not a prompt bench: the server already takes `--lookup K --lookup-ngram 0` and
  cdense_stream has no MoE refusal. `run,short,terse` on the 12 continuity tasks with `--lookup -15`: exact greedy
  means the transcript must equal the no-lookup row turn for turn (the exactness check on real agent traffic), and
  the decode seconds compare directly. The harness gets E2E1_SERVER_ARGS (recorded in server_cmd).
- 1: accepted rows must feed the adaptive cache's heat as one-row passes would (journal the routed ids per row, replay
  the committed prefix in order after acceptance); gate: placement map and counters equal to plain greedy's after
  each pass in the unit test. Tokens never depend on placement (tests/test_ne1_adaptive.py); this keeps the later
  hit share equal too.
- 4, 13: the row mapping is the dense one (rows = [cur, draft...]; row i's argmax checks draft i; commit 1 + acc
  rows); tests add a mismatch at every draft position, a stop inside the accepted prefix, the context limit inside a
  draft, and an eviction between passes.
- 3: on the tiny many-expert model compare each row's logits bytes with sequential passes, across resident / CPU
  transitions, not only tokens.
- 5: step 1 states the buffer lifetimes (host_out / ne1_hy_ per row; hg1_flush before verify returns).
- 9, 11, 12: the gate is priced from the acceptance-position histogram per M (step 0 gives it), the no-copy check is
  a set of prompts, and step 1 is built for the smallest M range step 0 shows profitable first.
Declined: 6 (the server has one decode slot); 10 (policies are already keyed by the hardware profile); 14 beyond the
admission measurement; 15 (default off is the kill switch; E2E rows are paired by exactness).
