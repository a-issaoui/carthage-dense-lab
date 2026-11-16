# Plan: G407 + G408 - Claude Code compacts before and at the window

Status: plan, 2026-11-15. Evidence: research/n5/results/claude_backend/cc_trace/README.md (Claude Code 2.1.322 against
a fake server) [measured unless marked].

## What is wrong today
1. G408: the launcher and the E2E harness set `CLAUDE_CODE_AUTO_COMPACT_WINDOW=W` under the alias `claude-opus-5-5`.
   The client reads values under 100,000 as 100,000 and knows that alias as a 1M model: it never compacts (a tool loop
   reached 57,063 tokens [estimate] with W = 24,576).
2. G407: when the prompt passes the window the server answers 400 `the prompt is N tokens; the context limit is M`. The
   client re-sends the same request three times and stops with 'API Error: 400'.

## Measured client rules used
- R1: with a model name that does not start with `claude-` and `CLAUDE_CODE_MAX_CONTEXT_TOKENS=D`, the client compacts
  before a request when `last input + last output usage + its estimate of the new messages >= D - max_out - 13,000`
  (runs f1, f2, f3, f5; fired 75 to 535 tokens under the formula, the estimate of one 418-token turn). The usage is the
  server's; `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` has no effect; with a `claude-` name D is ignored.
- R2: the summary request = the same system and tools + the conversation + an instruction of about 1,860 tokens
  [estimate, chars / 3.5], `max_tokens` = the configured output cap; the reply must be text.
- R3: a 400 whose message is `prompt is too long: N tokens > M maximum` makes the client drop the last turn group,
  summarise and continue.
- R4: D = 8,192 ends in 'Autocompact is thrashing'.
- R5: the non-`claude-` name changes the first request only in `output_config.effort` (medium -> high, which the server
  ignores), one beta flag, and the absence of an empty system-role message; the system text and tools are equal.

- R6 (h1-h3): on the 400 the client summarises a prefix sized from the numbers in the message (the summary request
  lands just under the stated M; `> 6000` stated -> 5,501 tokens, `> 8000` -> 7,569) and keeps the newer turn groups
  verbatim after the summary; without the numbers it never summarises. So the stated M decides the room the summary's
  reply gets.
- R7 (f3, t1 runs): every main and summary request carries `max_tokens` = `CLAUDE_CODE_MAX_OUTPUT_TOKENS`.

## Change
### Server (G407), native/server_main.cpp, `/v1/messages` only
What is served does not change: a prompt of up to W - 1 tokens is served and `max_tokens` is clamped to the room
(:1489; tests/test_server_messages.py test_t4_max_tokens_is_clamped_to_the_context: the client's default max_tokens is
larger than a small window, so a strict `N + max_tokens <= W` rule would refuse every request there, and other
Anthropic clients rely on the clamp). Only the refusal (N >= W) changes: 400 `invalid_request_error`,
`prompt is too long: N tokens > M maximum`, with M = W - R, R = min(max_tokens, --max-tokens-cap): the largest prompt
that still leaves the reply its whole max_tokens, which is the size the client must shrink to (R6: it sizes the summary
request to M, so M = W - 1 would leave the summary one token). When W < 2R (a window too small to reserve a whole
reply and keep half for the prompt: a stated bound), M = W - 1 and the message is still well formed.
`/v1/messages/count_tokens` never refuses on the window (the client counts a file before reading it); its body limit
(413), key, rate limit and read timeout stay. The OpenAI routes keep their wording and code.
No kernel, no VRAM; tier byte_identical for every request that is served.

### Launcher and harness (G408)
- One alias for every row, `qwen3-coder-30b` (not `claude-`: with a `claude-` name D is ignored, R1); the harness's
  `ALIAS` constant changes, so the 7B and llama.cpp rows use it too; `ANTHROPIC_MODEL` and
  `ANTHROPIC_SMALL_FAST_MODEL` name it; `CLAUDE_CODE_AUTO_COMPACT_WINDOW` is removed.
- `CLAUDE_CODE_MAX_CONTEXT_TOKENS = declared_window(W, out, I)` in e2e1.py next to `client_env` (the launcher already
  imports its definitions from there, G402: one definition). Proactive compaction must fire while the summary request
  still passes the server: `T + I <= M = W - out`, so `T = W - out - I` and, from R1, `D = T + out + 13,000 =
  W - I + 13,000`. I = the summary instruction counted by the model's tokenizer on the captured text (a fixture in the
  trace results; the test recounts it), plus the client's largest observed under-estimate of a turn (535 tokens, f1).
  W = 24,576, out = 4,096, I about 1,860 + 535 [estimate until counted]: T = 18,085, D = 35,181 [calc].
  A late trigger (the client under-estimates more) is caught by the server's refusal and R6.
- Anti-thrash bound checked at launch (R4): the first request after a summary = system + tools + the summary (<= out)
  + the kept tail; with proactive compaction the tail is empty, so the bound is `B + out < T` with B measured by the
  server's count_tokens on the first request (bare 1,178, default 4,459 [estimate]); the launcher refuses a window
  under it with the numbers. W = 24,576: 4,459 + 4,096 = 8,555 < 18,085.
- The launcher prints one line when the client's version is not the traced one (2.1.322): the rules above are
  measured, not documented.
- docs/CLAUDE_CODE.md and design.md :82, :135, :159 corrected.

## Tests first
- Server, fake engine: N = W - 1 served (reply clamped to 1 token, as today); N = W refused, message `^prompt is too
  long: \d+ tokens > \d+ maximum$` with N exact and M = W - min(max_tokens, cap); W < 2R gives M = W - 1, W = 2R gives M = R;
  count_tokens at W - 1, W and 4 x W answers the count; `/v1/chat/completions` keeps its message and
  `context_length_exceeded`; the existing clamp test stays green unchanged.
- `declared_window`: the golden value, T + I <= W - out at the boundary, monotone in W, refusal under the thrash
  bound; `client_env`: no AUTO_COMPACT_WINDOW, the variable set, the alias not `claude-`, one output cap everywhere.
- Replay with the real client against carthage-server `--fake-engine` (no GPU; skipped only when the client is not
  installed; version asserted): (a) proactive: a summary request arrives before any 400 and passes the server, and two
  compactions in a row succeed; (b) D raised so nothing fires: the server's 400 is followed by a summary request that
  passes, the newest tool result (a sentinel string) is in the request after the summary, and the task ends rc 0;
  (c) a single turn larger than the window ends in an error after a bounded number of requests.
- The rendered prompt (server side) of a three-turn tool exchange and of the summary request is byte-equal under
  the old and the new alias (the name and `effort` never reach the template).

## Prediction and measurement
- Bytes, FLOPs, VRAM: none.
- E2E-2 30B row: the largest prompt of queue n32z run 2 is 4,133 tokens (results/n32/qz/e2e2_30b_b.json, 126
  requests) [measured], far under T = 18,652: no compaction fires and no request is refused. But the name change
  removes the empty system-role message the client sends under a `claude-` name (G446), so the prompts change: one
  E2E-2 run of the 30B (about 35 min) measures G407 + G408 + G442 + G446 together before this branch merges.
  Prediction [calc]: the same pass count within the row's noise (9 of 12), wall within the 0.12% noise floor plus the
  removed turn (about 5 tokens per request).
- Constants after the review: the instruction is 1,293 tokens by the 30B's tokenizer [measured] (the chars / 3.5
  estimate said 1,817); with the 535-token client margin, D = 35,748 and T = 18,652 at the 24,576 window; below a
  window of about 19,800 (with one kept 30,000-character tool result in the bound, Codex r3) no proactive compaction fits and the launcher says so (the 7B's 10,240, llama.cpp's 8,192 and any window under 19,800
  rows rely on the refusal alone).

## Out of scope
G409 (pings), G413 (read cap) and G406 (images) are their own rows.

## Plan review (Codex, two rounds, 2026-11-15) and what was done with it
Taken: the late trigger is traced, not assumed (R6, runs h1-h3); `count_tokens` never refuses on the window while the
body limit (413), the key, the rate limit and the read timeout stay as they are; exact boundary tests; a sentinel in
the kept turn group; one output cap asserted on main and summary requests; the alias decided by rule, not by result
churn; the multi-turn byte-equality test; two compactions in a row, proactive and reactive.
- **The proved path is the reactive one** (server refusal + R6). Proactive compaction is best effort: I and the 535
  are observations, so a miss costs one refused request (tokenise only), never a failed session.
- **No API break (round 2, #1 taken):** the strict reserve was dropped after reading the existing clamp test; the
  served set is unchanged and only the refusal's wording and its stated M change.
- **Thrash with a kept tail** depends on the largest single tool result, which is G413's cap: the bound becomes
  `B + out + C < T` with C = the read cap G413 sets; until G413 lands the launcher checks it with the client's
  default Bash cap (30,000 characters) and says so.
- Not taken, with the reason: refusing other client versions (the client is the user's and updates itself; the
  launcher prints the traced version and the installed one, and the replay test asserts the version so a new client
  fails the suite here, where it is installed, instead of silently passing); moving `declared_window` out of the
  harness (G402 put the client's definitions there once; the launcher imports them); a production-engine boundary row
  (the admission `N + max_new <= W` is the convention the engine already serves; one request at the boundary is
  folded into the next GPU queue instead of a run of its own).
- Codex rounds 3-5 (code): the thrash bound counts one kept tool result (30,000 characters at 3.5 a token
  [estimate]); a token-dense result can exceed it, and then the server's refusal (G407) and the client's next
  compaction recover; G413's cap on a tool result is the bound that closes it. The replay test asserts two
  compactions in a row.
