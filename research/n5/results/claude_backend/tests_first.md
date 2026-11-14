# Claude Code backend (native POST /v1/messages): tests first, 2026-11-12

The design is in `design.md` in this directory, copied from the session scratchpad. The tests are in
`tests/test_server_messages.py`. The marker module is `tests/messages_pending.py`, which follows the
`tests/g208_pending.py` pattern: xfail strict, `raises=MessagesPending`. The stage marker is `"/v1/messages"` in
`native/server_main.cpp`. Once the marker is in, a missing stage feature is a hard failure.

The fixtures are in `tests/fixtures/claude_code/capture_{default,bare,tool}.jsonl`. They are Claude Code 2.1.322's
own requests, with these changes:
- The headers are cut to the eight the tests read. `x-api-key` and `authorization` are `<redacted>`.
- `device_id` is zeroed and the session UUIDs are fixed.
- The scratchpad paths are mapped to `/tmp/carthage-fixture`, and the user name is replaced with `user`.

The bodies are otherwise whole, because the token counts and the turn-2 prefix depend on every byte.

Status: 90 tests collected, **10 passed, 80 xfailed** (all of them MessagesPending). ruff and `pyright --warnings` report 0 warnings.
CPU only: no GPU and no build. A pending test raises before it builds the seam or starts a server.

## Pinned numbers [measured]
The reference mapping (design 3.2, in the test) on the redacted fixtures, with the Qwen2.5 tokenizer and template:

| fixture | tokens |
|---|---|
| default turn 1 | 11,010 |
| `--bare` turn 1 | 1,079 |
| tool turn 1 | 11,010 |
| tool turn 2 | 11,142 |

Turn 2 starts with all 11,010 tokens of turn 1. Its common prefix with turn 1's prompt plus the fake reply is 11,041
tokens. Both give 21 whole 512-row blocks, so the expected reuse is 10,752 rows [calc].

The design's figures were 11,187, 11,325 and 1,157. Those were measured on the unredacted captures with
`render_template.py`, which keeps the billing line and joins the system blocks with "". Design section 4's numbers
need updating to these.

## Tests

| test | design | status |
|---|---|---|
| `test_fixture_is_redacted` x3 | section 4, fixtures | runs, passes |
| `test_fixtures_carry_what_the_tests_read` | section 1: path `?beta=true`, model, max_tokens 128000, system blocks, in-message system, placeholder tool, turn-2 tool_use / tool_result | runs, passes |
| `test_reference_token_counts` x4 | T1 counts, 3.2 (billing and DeferredToolPlaceholder absent) | runs, passes |
| `test_turn2_prompt_starts_with_turn1` | 3.5, the precondition for prefix reuse | runs, passes |
| `test_pending_marker_is_honest` | the marker module | runs, passes |
| `test_t1_render_matches_the_official_template` x8 | T1: native map + render == transformers, Qwen2.5 and Qwen3, plus the pinned counts | pending (seam) |
| `test_t2_accepted_shapes` x12 | T2 and 3.2: mid-messages system, system as str or absent, tool_result as str / blocks / is_error, result then text, cache_control, tool_choice auto / none, sampling fields, no tools, thinking dropped | pending (seam) |
| `test_t2_refused_shapes` x13 | T2 and 3.2: a 400 naming the field for unknown top-level, message and block fields, image, document, tool_choice any / tool, max_tokens missing or 0, messages missing or empty, bad role, a tool without input_schema | pending (seam) |
| `test_t2_known_claude_code_fields_are_ignored_by_name` | 3.2: thinking, context_management, output_config, metadata | pending (seam) |
| `test_family_is_chosen_from_the_template_text` | 3.3 | pending (seam) |
| `test_t3_hermes_parser` x20 | T3 and 3.4: see the parser cases below | pending (seam) |
| `test_t3_tool_choice_none_rejects_every_call` | 3.4 | pending (seam) |
| `test_t3_holdback_never_streams_part_of_a_call` x2 | 3.4, the `<tool_call` hold-back | pending (seam) |
| `test_t3_holdback_is_released` | 3.4 | pending (seam) |
| `test_t3_xml_family` x4 | 3.3, Qwen3-Coder | pending (**later** gate: `<function=` in anthropic_map.h, not a stage deliverable) |
| `test_t4_stream_text` | T4, section 1: the event sequence, end_turn, usage | pending (server) |
| `test_t4_stream_tool_use` | T4 and 3.4: text then tool_use, one compact input_json_delta, stop_reason tool_use | pending (server) |
| `test_t4_non_streaming` | 3.4, non-streaming | pending (server) |
| `test_t4_a_bad_call_never_becomes_a_tool_use` x2 | 3.4: a malformed call, or a call to the deferred placeholder, comes back as text plus `carthage_tool_call_rejected_total{reason}` | pending (server) |
| `test_t4_tool_choice_none` | 3.4 | pending (server) |
| `test_t4_auth` | 3.2: x-api-key, Bearer, both, wrong and missing keys -> 401 authentication_error | pending (server) |
| `test_t4_model_alias` | 3.2: `--model-alias`, unknown model -> 404 not_found_error | pending (server) |
| `test_t4_max_tokens_is_clamped_to_the_context` | 3.2: 128000 -> min(max_len - prompt, cap), stop_reason max_tokens | pending (server) |
| `test_t4_prompt_longer_than_the_context_is_refused_with_the_numbers` | 3.2: 400 with "prompt is 11010 tokens; context limit is 2048" | pending (server) |
| `test_t4_unknown_field_is_refused_naming_it` x2 | 3.2 | pending (server) |
| `test_t4_every_captured_request_is_accepted` x3 | sections 1 and 3.2: whole requests with the anthropic-beta header, the turn-2 round trip | pending (server) |
| `test_t4_count_tokens` | 3.1 | pending (server) |
| `test_t5_prefix_reuse_turn2` | T5 and 3.5: cache_read_input_tokens == reused-counter increase == 10,752 | pending (server) |

The 20 parser cases in `test_t3_hermes_parser`:
- plain text: at EOS and at the length limit;
- valid calls: one call, one with every JSON type, two calls, a call after text, trailing whitespace;
- rejected: text after a call, malformed JSON, two objects, trailing garbage, arguments not an object, unknown tool,
  the deferred placeholder, a missing required field, a wrong type, a bool where an integer is expected;
- unterminated: at EOS and at the length limit;
- a literal call inside a code block.

The seam tests run `build/anthropic_map`, which is `native/anthropic_map.h` through a stdin/stdout driver like
`build/chat_template`. The server tests run `build/carthage-server --fake-engine` with the Qwen2.5-1.5B tokenizer
and template. Both are CPU only, and no GPU marker is needed.

## Design ambiguities the tests resolve
1. **The seam's protocol.** Design 3.2 says only "host-testable". The tests fix three ops: `render` (body ->
   context + text, or an `{status, type, message}` error), `family` (template -> hermes / xml / none) and `parse`
   (chunks + finish -> blocks, stop_reason, rejected reasons, text_deltas). The Makefile target is
   `build/anthropic_map`.
2. **Text-block joins.** The top-level `system` blocks are joined with "\n", as in design 3.2. Blocks inside a
   message (user, tool_result, in-message system, assistant) are joined with "", which is the server's existing
   OpenAI content-part rule. Under the "one implementation" rule these two joins form one helper with a separator
   parameter.
3. **The message-level `output_config`.** The captures carry it on the in-message system message. Design 3.2 lists
   only top-level fields. The tests ignore it by name; any other unknown message or block key is a 400 naming it.
4. **The empty in-message system.** `--bare` sends `content: []`. The tests keep it as an empty system message,
   which Qwen2.5 renders natively.
5. **Block order.** In a user turn, text runs become user messages and each tool_result becomes a tool message,
   in block order. `is_error: true` adds the prefix "Error: ". A tool without a description omits the key.
6. **Auth with both headers.** `--bare` sends both. Every credential presented must match, so a right x-api-key
   with a wrong Bearer is a 401 (fail closed).
7. **The model name in message_start.** Either the alias the client sent or `--model-id` is accepted.
8. **Parser policy:**
   - The rejection-reason vocabulary is `malformed_json`, `not_an_object`, `unknown_tool`, `missing_required`,
     `wrong_type`, `unterminated`, `text_after_call` and `tool_choice_none`. These are also the label values of
     `carthage_tool_call_rejected_total`.
   - A rejected output goes out as the raw text, verbatim across its text blocks. A whitespace-only run before a
     call is held back, not dropped, so it can be restored on rejection.
   - Whitespace after the last call is not "text after a call". JSON `true` is not an integer.
   - The tool_use id matches `toolu_[0-9a-f]{24}`. The `input_json_delta` is one compact JSON (`separators=(",",":")`)
     with the keys in the order the model emitted them.
9. **The fake engine must account for reuse.** `Fake` has no reuse today: `last_reused()` is 0, and
   `metrics.reused` is only enabled for real engines. T5 needs `--fake-engine --reuse 512` to emulate the dense rule
   (the LCP with the cached prompt, aligned down) and to report `cache_read_input_tokens`. The test accepts a cache
   of the prompt alone or of the prompt plus the reply, since both give 10,752.
10. **Error types and wording.**
    - Unknown model: 404 `not_found_error`.
    - Overlong prompt: 400 `invalid_request_error`. The regex accepts the existing wording ("the prompt is N
      tokens; the context limit is M").
    - `max_tokens: 0`, and a tool without `input_schema`: 400.

## Not covered yet (open)
- A valid call followed by an invalid one in the same turn. The first is already streamed, so the policy is
  undecided; decide it before implementing the parser.
- The mid-stream `event: error`, `ping`, and stop_reason `stop_sequence` with `stop_sequence` set.
- Qwen3 `thinking` -> `enable_thinking`.
- Non-text tool_result content.
- E2E-1..3, which need the GPU and the CLI.

## To register in research/n5/FIXES.md
The orchestrator does this: tracked files were not edited here.
- `tests/messages_pending.py` repeats `tests/g208_pending.py`'s gate helpers (`absent`, `require_feature`). This is a
  FIXES H row: merge them into one parameterised pending helper.
- Design section 4's token counts are stale (11,187 / 11,325 / 1,157 -> 11,010 / 11,142 / 1,079 on the redacted
  fixtures with the 3.2 mapping).
- Design 3.2 omits the message-level `output_config` that Claude Code sends.
- The fake engine has no reuse accounting (needed by T5).
