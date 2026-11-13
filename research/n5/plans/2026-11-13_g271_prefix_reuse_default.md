# G271: prompt-prefix reuse on by default (design, 2026-11-13)

Speed step 2 of the pre-GATE #1 list (FIXES G271, with G315 / G316 and the code map's findings G337-G342). Tier:
**byte_identical** (CR1 and the aligned dense rule are exact by construction and by their tests; this plan changes
defaults and the server's reporting, no kernel).

## Why
The server starts with `--reuse 0`: every request prefills its whole prompt. An agent loop re-sends the whole history
each turn, so almost all of that prefill is repeated work. E2E-1 (Claude Code, bare tool set, 7B) ran with
`--reuse 64 --warm` and paid 12.7 s of TTFT over 14 turns [measured, run_7b_r1.json]; the same turns without reuse
would cost ~63 s [calc, model below].

## Cost model [calc from measured]
7B, fp16 KV, PA1. Prefilling rows [k, n) on k reused rows costs
`TTFT = 0.32 s + 2.37 ms x (n - k) + 0.432 us x (n^2 - k^2)`.
Fitted on queue 66's pa1 medians (16.13 / 46.68 / 65.87 s at 3,952 / 8,048 / 9,900 tokens, per-row cost linear in the
row's position) and the constant from E2E-1's small turns. Checks against E2E-1 [measured]: 1,132 rows from 0: 3.56 s
predicted vs 3.48-3.51; rows 1,140 -> 1,379: 1.146 s predicted vs 1.146.

## Change
1. **Default** `--reuse 64` and warm on (`--no-warm` and `--reuse 0` turn them off; `--warm` stays accepted).
   - 7B: CR1 (mode 2). Multi-slot handles keep CR1 per slot and have no warm (unchanged), now stated at startup.
   - dense: align 64 when the EC1-V1 record matches the binary, else 512 (unchanged rule).
2. **Startup JSON** gains `reuse` (off / cr1 / chunk256 / align64 / align512) and `warm` (true / false, with the delay)
   per engine: the effective values (G337, G341). `tools/ec1v1_validate.py` joins GATE #1's list (G337).
3. **Warm delay** (G315 / G316, corrected by G338): the answer's rows cost the same whether a warm or the next request
   prefills them, so a warm that starts at once loses nothing when the next request extends the same history, and a
   request that arrives during it waits only for rows it needed anyway. The 200 ms delay made 7 of 9 fast-tool turns
   miss the warm in E2E-1 r1. The delay becomes a measured value: arms 200 ms and 0 ms below, per engine (the dense
   rule re-prefills up to align - 1 rows twice, which is why an immediate warm lost 46-55% there).
4. **One callback-stop rule** (G340): the dense engine commits its reuse record after a callback stop, as the 7B does,
   if the test below shows the prompt's rows are untouched.
5. **The fake engine** caches the prompt only and gains the answer through warm(), as the real engines (G339).
6. **`tools/messages_loop.py`** (G342): a scripted `/v1/messages` agent loop. It starts from a captured Claude Code
   request (tests/fixtures/claude_code/capture_bare.jsonl: system, 3 tools, first user turn) and continues with the
   model's own answer plus a scripted reply (a canned tool_result for each tool_use, else the next scripted user
   text), with a scripted gap before each turn. Per turn it records TTFT (client, and the server's from /metrics),
   prompt tokens, cache_read, output tokens, the answer's sha256, and the model's predicted TTFT. Because every arm
   runs the same script and decoding is exact greedy, equal answer hashes across arms are the exactness check, and
   the first unequal turn is reported. It works on any served engine (the MoE model later).

Not in this step: a cancellable warm (G316 keeps it, decided by arm W0's waits), the ablation stamp of the reuse
record (G331's plan, with G331).

## Script and arms
Script S1 (bare tool set): 3 tasks x up to 4 turns; canned tool results of 40, 250 and ~3,000 tokens (a source file),
so the context reaches ~5k tokens; gaps of 50 ms (a fast tool) and 2 s (a slow tool or a person) by turn.
Arms, one server start each, same binary, interleaved twice (A B C D D C B A):
| arm | flags |
|---|---|
| OFF | `--reuse 0` |
| R | `--reuse 64 --no-warm` |
| W200 | `--reuse 64 --warm-delay-ms 200` |
| W0 | `--reuse 64 --warm-delay-ms 0` |

## Prediction [calc]
Written into `messages_loop.py`'s output per turn from the model above, with k = the cache_read each arm should get:
OFF k = 0; R k = CR1's keep of the previous prompt; W200 k = previous prompt + answer on 2 s gaps, as R on 50 ms gaps;
W0 k = previous prompt + answer on every turn after the first of a task. The totals are computed by the tool's dry
run on the real tokenizer before the GPU run and committed with the queue script. Expected order of total TTFT:
OFF >> R > W200 > W0; OFF / R >= 4x on S1. VRAM: no allocation (the reuse record is host ids; the KV rows exist).
Launches per reused row: 0. Decode: unchanged.

## Decision rule (written before the run)
- Exactness: every arm's answer hashes equal OFF's on every turn, and the server's cache_read equals the predicted k.
  Any difference stops the flip and is a P0 finding.
- Default reuse on: R's total TTFT <= 0.85 x OFF's.
- Warm on: the better of W200 / W0 has total TTFT <= R's and total wall time (TTFT + gaps + decode) <= R's + 1%.
- Delay: W0 if its total wall time <= W200's and no turn's client TTFT exceeds the same turn's in R by more than
  0.1 s; else W200.
- A prediction off by more than 15% on a turn of more than 100 prefilled rows is a model bug: explain before the flip.

## Tests first
- server: default flags give `reuse: cr1` / `warm: true` in the startup JSON; `--reuse 0`, `--no-warm`, multi-slot and
  n > 1 report what is effective; `--warm` with `--reuse 0` still refused.
- fake: reuse without warm = the previous prompt's LCP only; with warm = prompt + answer (the G315 case reproduced on
  CPU); the existing /v1/messages reuse tests re-read against it.
- dense (GPU, under the lock): reuse after a stop-string request == a fresh run, tokens + logits digest (G340).
- messages_loop.py on the fake: scripted turns, tool_result ids match the tool_use ids, hashes stable over two runs,
  gaps honoured, prediction columns present, a diverging arm reported at its first turn.
- 7B (GPU, under the lock): tests/test_bpts_reuse_cr1.py and test_bpts_reuse.py unchanged and passing.

## Gates and GPU plan (one short queue, ~25 min [estimate])
1. unit tests above; the dense G340 test; the 7B reuse tests.
2. S1 on the 7B: 8 server starts x ~1.5 min. Accuracy first (hash equality on the first pass), timing from both passes.
3. S1 on the dense 1.5B for its delay (4 starts x ~0.5 min); the 3B takes the 1.5B's rule unless its totals disagree.
4. Read-out with predicted vs measured per turn; then the default flips in one commit (flags, startup JSON, docs,
   KNOBS.md, tests), Codex review until clean.

## Plan review (Codex, 2026-11-13; research/n5/results/g271/codex_plan.txt, 14 findings, plan text only)
Checked against the code before accepting or declining (Codex saw no code). Amendments to the plan above:
- #1 accepted: the hash covers text, tool calls in block order, the stop reason and the output token count
  (`answer_hash`, tested). Token ids are not on the /v1/messages surface; token + logits digests stay the engine-level
  tests' job (CR1 test_reuse_point_equals_fresh, EC1-V1 test_boundary_cases_exact), which run in the gate.
- #2 checked: the reuse record lives in one engine of one process, so model, tokenizer, template and engine knobs
  cannot change under it; request sampling does not touch the KV. The one future state that does is G331's ablation
  switch, whose stamp is already planned (G331 plan, second pass #1). No change.
- #3 declined with evidence: a warm runs on the single worker thread after the job ends (server_main.cpp:846-860), and
  a request waits in the queue until it returns, so no request sees a half-written record; a failed warm invalidates the
  cached prompt (capi_dense.cpp warm, "the next is cold"). The existing warm tests stay in the gate.
- #4 accepted as already covered: the boundary suites (CR1 residues 0, 1, 15, 16, 17, 63, 64, 65 and the cap; EC1-V1
  boundary and 36-turn conversations) are gate step 1. Reuse is exact by construction (each row's kernel class equals
  a fresh prefill's), so near-tie cases need no separate oracle: any digest difference fails.
- #5 accepted (tests): a warm runs only after a run that ended on a stop id or the length limit (`warmable`,
  server_main.cpp:940: no callback stop, no overflow, no cancel, no failure). New server tests: after each terminal
  path (EOS, max_tokens, stop string, cancel, overflow, engine error) the next identical request reuses exactly what
  the rule says, and its tokens equal a fresh run (fake engine on CPU; one 7B check on the GPU).
- #6 accepted: arm set gains a branch turn (an unrelated prompt after a warmed turn) per pass, so the cost of a wasted
  warm is measured. W0 becomes the default only if that turn's client TTFT exceeds R's by <= 0.1 s; else W200.
- #7 accepted: 3 interleaved passes per arm (A B C D, D C B A, A B C D), the first server start of each arm discarded
  as warm-up only if its turn-1 TTFT is an outlier above the median of the others by > 15%. Ties (difference inside the
  pass-to-pass spread) choose the current 200 ms.
- #8 accepted: no numeric totals before the run. The prediction is the cost model at each turn's measured (n, k),
  and the exactness check stops all timing reading at the first differing turn. "cache_read equals predicted k" is
  replaced by the G302 getter check (cache_read == the reused-rows counter delta).
- #9 accepted: the dense 1.5B and 3B each run the arm set (4 x 3 starts x ~0.5 min); an engine without its own
  measurement keeps today's default. Multi-slot 7B handles keep reuse per slot with warm off, stated at startup.
- #10 partly: the 7B serves one request at a time (single slot), so the branch turn of #6 is the unrelated-client
  case. GPU-busy time per arm is read from nvidia-smi's utilisation samples at 1 s. Concurrent clients are G291's
  multi-slot timing (GATE #1).
- #11 checked: the server has one API key (server_main.cpp:1610-1617) and is a single-tenant local backend; reuse
  across requests is its purpose. Stated in docs: cache_read timing is visible to every holder of the key.
- #12 accepted: the switches stay (`--reuse 0`, `--no-warm`), the 7B flips first, the dense engines only by #9.
- #13 declined: the loop's requests are serial, cache_read comes from the request's own message_start, and the server
  TTFT delta is read after the stream ends and before the next request (a warm adds no TTFT sample). The client vs
  server TTFT difference is recorded per turn and a gap > 0.1 s is reported (G316's symptom).
- #14 checked: the engines allocate once at load (tools/vram_model_bpts.py; dense post-load admission) and reuse keeps
  rows inside the KV buffer already allocated. The startup line's measured MiB and nvidia-smi's peak per arm are
  recorded to show it.

## Step 1 (capability, no default change), 2026-11-13
`--no-warm`, the startup reuse line + JSON fields (reuse / warm / warm_delay_ms), the fake's prompt-only cache (G339),
terminal-path reuse tests (review #5, fake engine). Codex diff review: r1 (results/g271/codex_step1_r1.txt) #1 `warm`
missing from the startup JSON: fixed. r2 (codex_step1_r2.txt) #1 a refused start reports reuse null: declined, a
refused server serves nothing, so no rule is in effect and null is the correct value; clean otherwise.

## Queue 67 (the measurement), Codex reviews of its driver
r1 (results/g271/codex_q67_r1.txt): 8 findings, all fixed (a free port per start, nvidia-smi -i 0, per-task canned
tool results so the test task's Bash returns the test log, the startup reuse line required, the monitor and server
checked alive after the arm, kill-and-reap on stop). r2 (codex_q67_r2.txt): #1 CUDA_VISIBLE_DEVICES=0 forced, #2 the
server counts as up only when our child is alive and printed its reuse line, #3 a dead server with a failure status
fails the arm, #4 / #5 the monitor starts inside the try and the server is stopped even if the monitor's stop fails,
#6 `timeout -k 60` escalates; a server ignoring SIGTERM is not a real case (the server's handler sets g_stop, and
setpriv --pdeathsig TERM covers a killed driver).

## The flip (2026-11-13, after queues 67 / 67b; results/g271/README.md)
Every engine: `--reuse 64` + warm after 200 ms by default (the rule picked W200 on all three). Codex r1
(results/g271/codex_flip_r1.txt): #2 the driver's ARMS dict lost W200 to a comment: fixed (dry run); #1 `--reuse 0 --warm
--no-warm` starts: declined, flags apply in order and nothing is left to refuse (tested). r2: clean.
