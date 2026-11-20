# G629: tool results rendered in call order (2026-11-20)

## The finding

Two E2E-2 rows of the same suite, flags and model give an identical first reply and then diverge, although decoding
is greedy. In 3 of the 7 tasks the cause is the client: when one assistant reply holds several tool calls, Claude Code
runs them concurrently and returns the `tool_result` blocks of the next user message in completion order. The rendered
prompt then differs between runs and so does the greedy reply.

Evidence [measured], `research/n5/results/n37/t1_g695/g695_a.json` against `research/n5/results/n37/t1_g640/g640_a.json`:

| task | request | previous reply | results | prompt tokens |
|---|---|---|---|---|
| slugify | 1 (reply 2) | identical | same multiset, other order | 1,773 = 1,773 |
| csvreport | 1 (reply 2) | identical | same multiset, other order | 1,905 = 1,905 |
| median | 2 (reply 3) | identical | same multiset, other order | 2,008 = 2,008 |

The two rows ran different server binaries (`carthage-server-46caae7d` and `-e3a78754`); these three requests come
before any rule that differs between them acts, and the previous replies are identical.

## Design

One rule, in `native/anthropic_map.h` (`result_order`, called by `map_request`, which serves the streamed and
non-streamed `/v1/messages` and `/v1/messages/count_tokens`):

Within one user message, the positions occupied by `tool_result` blocks receive those blocks sorted by the position of
the `tool_use` block they answer (matched by `tool_use_id`) in the nearest earlier assistant message, with only system
messages allowed between the two. The rule is all or nothing per message. It applies only if:

- the message holds at least two `tool_result` blocks;
- every one carries a string `tool_use_id`, and no two carry the same id;
- the assistant message's `tool_use` ids are pairwise distinct;
- every result's id is one of them (results for a subset of the calls are enough).

Otherwise the message is mapped exactly as sent. This was chosen over a stable sort with unmatched results keeping
their slots because it has no partial case to reason about: either the order is fully determined by the calls, or
nothing moves.

Blocks that are not tool results (text) keep their own index. The mapper turns each run of text blocks into a user
message and each tool result into a tool message, in block order; that is unchanged, so text before, between and
after the results renders where the client put it. A refusal still names the block's index as the client sent it.

Flag: `--tool-result-order call|client`, default `call`; `client` is the server before this change (the A/B arm).
A wrong value is refused ("must be call or client"). The startup line gains `"tool_result_order"`. `/metrics` gains
`carthage_tool_results_reordered_total`: user messages put in order, per request (a history sent again is counted
again; `count_tokens` requests count too).

Prefix reuse: the order is applied before the template renders and the tokenizer runs. The reuse rule compares token
ids (`server_main.cpp`, the LCP of `ids` with `cached`), never the request body, and the warm renders the mapped
messages. So a request whose results arrive in another order reuses what the call-order request cached.

Not changed: `am::edited` and `am::repeat_run` read the raw body and match results to calls by id, so they do not
depend on the order.

## Prediction [calc]

- The prompt ids of the two recorded orders are identical under `call` (the same blocks, one order), and differ under
  `client` from the first reordered result on.
- Numerics tier: byte_identical for every request whose results already arrive in call order (the order returned is
  the identity, the same bytes reach the template). A request out of call order gets a different prompt than before:
  that is the intended change, not a numerics change in the engine.
- No kernel, dispatch or VRAM change: nothing below the tokenizer is touched. `research/n5/dispatch.json` and the VRAM
  model are not affected.
- Cost: O(results x calls) string compares per user message on the host; no measurable time against a decode step.
- Row-level effect [estimate]: the three tasks above stop diverging at these requests. Rows will still differ where
  other inputs vary (below).

## T0 [measured]

`research/n5/results/n37/g629_t0/result_order.py` over the 17 E2E-2 row records under `research/n5/results/n37`
(held-out excluded); output in `result_order.txt`.

The records keep each request's `tool_results` as (is_error, content) and the previous reply's `tool_uses` as
(name, input), both without ids. A result therefore cannot be matched to its call, and the number of user messages
out of call order cannot be counted from them. What can be counted:

- 1,752 user messages carry tool results; 1,173 of them carry two or more. Only these can be out of order: the
  upper bound.
- Grouping messages of the same task that answer the same calls with the same multiset of results gives 684 groups,
  549 of them seen once. 15 groups (96 messages, 14 tasks) appear in more than one order; 31 of those messages are not
  in their group's most frequent order. Two orders of one multiset cannot both be the call order, so at least 31
  messages arrived out of call order: the lower bound.

The exact count needs the ids in the record (a new register row, below), or the new counter on the next row.

## Tests

`tests/test_server_messages.py`, `test_g629_*`:

- seam: all six orders of three results render the call-order prompt (text, context and ids) under `call`, and six
  different prompts under `client`; text blocks keep their index; a subset of the calls is ordered; an unmatched id, a
  repeated result id, a repeated call id, a single result, a string assistant message, a user message in between and a
  first message leave the order as sent; an empty system message in between does not block the rule; a refusal names
  the client's block index.
- server (fake engine, streamed and not): under `call` and under the default a request in another order reuses exactly
  what the same request reuses and counts the same tokens; under `client` the reuse stops at the first result; the
  counter is 2 (count_tokens and the request) or 0.
- flag values refused by name; `--help` lists the flag.
- `tests/test_server_recurrent_reuse.py` `test_g621_thinking_off...`: the startup field, default and override (GPU).

No separate mutant: `--tool-result-order client` is the server without the rule, and every positive test has its
`client` arm failing the equality.

## Validation still to run

- T1/T2 on the GPU: two rows of the same configuration; the three tasks above give identical requests at the recorded
  points, and `carthage_tool_results_reordered_total` gives the exact out-of-order count.

## Other inputs that vary between the two records (not implemented here)

Seven tasks in each record:

- `ls -la` modification times in tool results: 4 tasks in g695_a (base, median, ringbuffer, template), 3 in g640_a. It
  is the first difference in ringbuffer (request 4, 2,741 against 2,739 tokens) and template (request 1).
- git commit hashes in tool results: 3 tasks (base, ringbuffer, template); git `Date:` lines: 2 tasks (base, template).
  The hash depends on the commit time, so `find` over `.git/objects` differs too: base diverges at request 2 (2,441
  against 2,439 tokens) after `find /tmp/w -type f | head -30`; the record cuts the content at its snippet length, so
  the differing line itself is not visible [estimate].
- test timings ("in 0.01s"): 1 task (median).
- weekdays differs at reply 5 with identical recorded inputs: g640_a's binary ended the turn (G532 end), g695_a's
  served it (G695 remind). That is the code change between the two binaries, not an input.

Harness-side pin (`research/n5/results/claude_backend/e2e1/e2e1.py`, `make_repo`): commit with fixed
`GIT_AUTHOR_DATE` and `GIT_COMMITTER_DATE` (the hashes become constant), then set every file's and directory's mtime
under the repository to one fixed time (`os.utime`, `.git` included). `find` order and timings need a different
answer (a sorted listing cannot be imposed on the model's command; timings are the tool's own).
