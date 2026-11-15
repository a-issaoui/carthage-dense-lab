# Carthage as a Claude Code backend: native POST /v1/messages (design, 2026-11-12)

Goal: `ANTHROPIC_BASE_URL=http://127.0.0.1:PORT claude` works against build/carthage-server within ~4 days.
Scope: one new endpoint in native/server_main.cpp plus a small mapping/parser header, on the existing engines,
tokenizer, native Jinja renderer, prefix reuse and admission. No engine change, so no dispatch.json or VRAM-model change.
Numerics tier: byte_identical (the prompt tokens are what the official template gives; decoding is greedy).

## 1. What Claude Code sends [measured, CLI 2.1.322, capture_server.py, three runs]
- **Endpoints:** in `-p` mode, exactly one call per turn: `POST /v1/messages?beta=true`. No `/v1/models`, no
  `/v1/messages/count_tokens`, no HEAD probe. The query string is already stripped (server_main.cpp:961).
  Interactive mode (side calls with the small/fast model, e.g. titles) is not captured yet: E2E-3 below.
- **Headers:** `anthropic-version: 2023-06-01`, `anthropic-beta: claude-code-20250219, interleaved-thinking-2025-05-14,
  context-management-2025-06-27, per-turn-control-2026-07-01, mid-conversation-tool-changes-2026-07-01,
  thinking-token-count-2026-05-13, advanced-tool-use-2025-11-20, effort-2025-11-24`. Auth: `x-api-key` from
  ANTHROPIC_API_KEY, `Authorization: Bearer` from ANTHROPIC_AUTH_TOKEN (with both set, the default mode sent
  only `x-api-key`; --bare sent both). Body JSON, no content-encoding (CLAUDE_CODE_GZIP_REQUEST_BODIES exists, off).
- **Body keys:** model (`claude-opus-5-5`, the default; ANTHROPIC_MODEL overrides), messages, system, tools, metadata,
  `max_tokens: 128000`, `thinking: {type: adaptive, display: omitted}`, `context_management: {edits:
  [{type: clear_thinking_20251015, keep: all}]}`, `output_config: {effort: medium}`, `stream: true`. No temperature.
- **system:** a list of 3 text blocks (a billing line without cache_control, then 2 with `cache_control: ephemeral`).
- **messages:** turn 1 = `user` (2 text blocks: a system-reminder + the prompt), then a **`role: "system"` message
  inside messages** (environment, deferred-tool list, agent types, skills; 9.2 k chars). Turn 2 appends
  `assistant [text, tool_use{id,name,input}]` and `user [tool_result{tool_use_id, content: str, is_error: false,
  cache_control}]`. cache_control moves to the latest block each turn; nothing earlier changes.
- **tools:** fresh config 12 = Agent, Bash, Edit, ListAgents, Read, ReportFindings, ScheduleWakeup, Skill, ToolSearch,
  Workflow, Write + `DeferredToolPlaceholder` (`defer_loading: true`, "never call"). `--bare`: 3 (Bash, Edit, Read).
  input_schema is JSON Schema 2020-12 with `$schema`; no cache_control on tools.
- **Sizes** (Qwen2.5 tokenizer, official template incl. tools, generation prompt; render_template.py):

| run | tools | chars rendered | tokens turn 1 | tokens turn 2 | turn-2 common prefix |
|---|---|---|---|---|---|
| default, fresh config | 11 rendered | 46.6 k | 11,187 | 11,325 | 11,187 tokens (all of turn 1) |
| `--bare` | 3 | 4.3 k | 1,157 | | |
Split of turn 1 [measured]: system 1,427, tools 7,355, messages 2,310 tokens. Qwen3-Coder's template: 11,761 at turn 2.
The user's own config (plugins, MCP servers, skills list) is larger and was not captured (it would run their hooks).
- **Response the client accepted** [measured: it printed the text, and ran Bash then sent the tool_result]:
  `message_start{message{id,type,role,model,content:[],stop_reason:null,usage}}`, per block
  `content_block_start{index, content_block{type:text,text:""} | {type:tool_use,id,name,input:{}}}`,
  `content_block_delta{text_delta | input_json_delta{partial_json}}`, `content_block_stop`, then
  `message_delta{delta{stop_reason: end_turn|tool_use|max_tokens, stop_sequence}, usage{output_tokens}}`,
  `message_stop`. `ping` is accepted. Errors: JSON `{type:error, error:{type, message}}`, or `event: error` mid-stream.

## 2. The server today (native/server_main.cpp)
- Routes: /v1/chat/completions, /v1/completions, /v1/models, /healthz, /metrics (1369-1393); anything else 404.
- Prompt: messages -> `{"messages": [...], "add_generation_prompt": true}` -> the model's own HF template through the
  native Jinja-subset renderer (chat_template.h:1-20, character-exact with transformers) -> encode (1125-1138).
  Not hard-coded per model. **Measured:** build/chat_template reproduces transformers byte for byte on the captured
  turn-2 request with tools, for the Qwen2.5 and Qwen3 templates (native_render_check.py: MATCH, 46,946 chars);
  Qwen3-Coder.jinja is refused ("unsupported tag 'macro'"; it also uses `|items`, `|safe`).
- Tools: refused at parse (P5): `tools`, `tool_choice`, `functions`, ... (603-610); roles other than
  system/user/assistant (559-560), non-text parts (1116), message `name` (578-580).
- Streaming: OpenAI chunks, `data: [DONE]` (1271-1345); text via Detokenizer + StopMatcher hold-back (textstream.h,
  824-868); special tokens are dropped from text, but `<tool_call>` (151657) / `</tool_call>` (151658) are
  **non-special** single tokens in Qwen2.5 and Qwen3, so they reach the text.
- Engines: dense via cdense_* (capi_dense, 2000-2010), the 7B via cbpts_* (capi_bpts, --bpts, 1979-1994; `plain_only`:
  only greedy / temperature / top_p, others refused 1215-1227). Context = --max-len (default 4096, 330), one KV of
  slots x max_len allocated at load and checked by the VRAM admission (2015-2027). 7B presets: max_len 512-2048
  (tools/serve_plan.py:38-45); KV8V stage 1 (queue 63) measured 13,696-token prompts at TTFT 56-57 s.
- Limits: prompt >= max_len and `max_tokens + prompt > max_len` are refused with the numbers (1144-1150): Claude
  Code's `max_tokens: 128000` would be refused. Body 1 MiB, headers 16 KiB, 30 s to arrive (41-42).
- Prefix reuse: --reuse 0|64|512 (EC1 v1, LCP-checked, 18-21; since N5 G271 the default is 64 + warm after 200 ms, results/g271/README.md), --warm re-prefills prompt + answer in the shape the next
  turn's template renders (H03-T, 777-812); the 7B: --reuse 64 = class-preserving (23-24).
- Auth: only `Authorization: Bearer <key>`, constant time (1359-1366); `x-api-key` is not read. Loopback-only without a
  key (--insecure-local). Concurrency: one engine thread, admission 1 + --max-queue (690-697, 429 beyond); the 7B
  with --bpts-slots N batches greedy requests (725-745). One request per connection, `connection: close`.
- Model name: must equal --model-id, else 404 (1119-1121).

## 3. Design
**3.1 Route.** `POST /v1/messages` (query ignored) -> `parse_messages_request` -> the shared `generation()` core
(admission, encode, room check, queue, engine, warm) -> an Anthropic writer (JSON or SSE). `/v1/messages/count_tokens`
returns `{input_tokens}` from the same render + encode (cheap, no engine); it is not called today but costs ~20 lines.
**3.2 Request mapping** (new header `native/anthropic_map.h`, pure functions, host-testable like chat_template.h):
- Fields: required model, messages, max_tokens; used system, tools, tool_choice (auto/any/tool/none), stream,
  stop_sequences, temperature, top_p, metadata (ignored). Known Claude Code fields accepted and ignored by name:
  thinking, context_management, output_config (no effect on a non-thinking model; Qwen3: thinking maps to the template's
  enable_thinking only when the model has it). Anything else: 400 naming the field (fail closed; the e2e test catches
  a CLI release that adds one).
- Defaults: greedy (`temperature` absent -> 0, the standing rule), every penalty neutral (generation_config's
  repetition_penalty 1.1 is not applied: it is refused on plain_only engines and not part of Anthropic semantics).
- `max_tokens` is an upper bound: `max_new = min(max_tokens, max_len - prompt, --max-tokens-cap)`; only a prompt with
  no room left is refused (400 `invalid_request_error`; on /v1/messages "prompt is too long: N tokens > M maximum", the
  wording Claude Code's reactive compaction reads, N5 G407). Corrected 2026-11-15 (G408): CLAUDE_CODE_AUTO_COMPACT_WINDOW
  does not make it compact (values under 100,000 read as 100,000); the client compacts before the window with a model
  name not starting with claude- and CLAUDE_CODE_MAX_CONTEXT_TOKENS (e2e1.py declared_window, results/claude_backend/cc_trace).
- system blocks -> one system message (text joined with "\n"; the `x-anthropic-billing-header` block is dropped: it
  changes per CLI version and would break reuse). `role: system` inside messages -> a system message in place (the
  Qwen2.5 template renders a non-first system turn natively; templates that raise get it merged, per template, tested).
- user text blocks -> one user message; `tool_result` -> a `tool` message (content str or text blocks joined;
  `is_error: true` prefixes "Error: "); images / documents -> 400 "text-only model". assistant text + `tool_use` ->
  `{content, tool_calls: [{type: function, function: {name, arguments: input}}]}`. `thinking` blocks dropped.
- tools -> `{type: function, function: {name, description, parameters: input_schema}}`; `defer_loading` tools are not
  rendered and are never callable. Key order is kept (the renderer's tojson = json.dumps order).
- `cache_control`: ignored for semantics; reuse is automatic (3.5). Model name: any name the client sends is accepted
  only if it is --model-id or listed by `--model-alias NAME` (Claude Code uses its default model name, and a small/fast
  name in interactive mode; set ANTHROPIC_MODEL / ANTHROPIC_DEFAULT_*_MODEL / ANTHROPIC_SMALL_FAST_MODEL instead when
  possible). Auth: `x-api-key` or `Authorization: Bearer`, same constant-time compare.
**3.3 Tool-call format per family** (chosen at load from the template text, never from the model name):
- Hermes (Qwen2.5-Instruct, Qwen3): `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>`, results as
  `<tool_response>` in a user turn: the official template does all rendering; nothing hand-written.
- Qwen3-Coder / Qwen3.5+ XML: `<tool_call>\n<function=NAME>\n<parameter=P>\nvalue\n</parameter>\n</function>\n</tool_call>`
  (official template: ~/Dev/llama.cpp/models/templates/Qwen3-Coder.jinja; confirm against the HF repo of the exact model
  when it is chosen). Needs `macro`, `|items`, `|safe` in chat_template.h first. Parameter values are strings, typed back
  from input_schema (integer / number / boolean / object via JSON parse; failure = malformed).
**3.4 Output parser, strict and fail-closed** (a state machine over the detokenized stream):
- TEXT: stream text_delta; hold back any suffix that could start `<tool_call>` (the StopMatcher rule).
- On `<tool_call>`: close the text block (drop a whitespace-only one; any other keeps its text exactly, trailing whitespace included), buffer to `</tool_call>`, then validate: exactly
  one JSON object (Hermes) / one function element (XML); `name` in the rendered tools; `arguments` an object; every
  `required` property present; top-level types match the schema; no trailing garbage. Valid -> `tool_use` block with
  id `toolu_` + 24 hex, `content_block_start{input:{}}`, one `input_json_delta` with the full compact JSON, stop.
  Several calls in one turn -> several blocks (Claude Code runs them).
- Invalid, unterminated at EOS / max_tokens, or text after a call that is not another call -> the raw text goes out as a
  text block, stop_reason `end_turn` (or `max_tokens`), counter `carthage_tool_call_rejected_total{reason}` and one
  stderr line. Never a guessed or repaired call. Anthropic `tool_choice: none` -> tools still rendered, any call text is
  rejected the same way; `any` / `tool` are refused (400) until constrained decoding exists.
- stop_reason: `tool_use` if any valid call, else `end_turn` on EOS / `<|im_end|>`, `stop_sequence` on a stop string
  (with `stop_sequence` set), `max_tokens` on length.
- usage, with the Messages API's semantics (2026-11-12, decided: Claude Code adds the three input fields up for the
  context size, so a full-prompt input_tokens double-counts the cache):
  `cache_read_input_tokens` = rows reused, `input_tokens` = prompt ids - rows reused, `cache_creation_input_tokens` = 0
  (present, no explicit cache writes), output_tokens = generated ids. Source: the Anthropic prompt-caching guide,
  "Tracking cache performance" (docs.anthropic.com/en/docs/build-with-claude/prompt-caching: input_tokens counts the
  tokens after the last cache breakpoint, not read from or written to the cache; total input = cache_read + cache_creation
  + input), and the Messages API reference's `usage` object (docs.anthropic.com/en/api/messages); cited from the
  documentation as known, not fetched here (no network). The rows reused come from the engines' prefill getters
  (cdense_prefill_reused / cbpts_prefill_reused, set once the prefill is done), so message_start already carries the
  final split. That split lives only in message_start (and in a non-streaming message's usage): message_delta's usage
  is exactly `{output_tokens}`, the shape the measured session accepted (section 1; Codex r2 #1). count_tokens returns the
  whole prompt as `input_tokens` (no cache there).
- Non-streaming: the same state machine, one JSON message at the end.
**3.5 Prefix reuse.** Measured: turn 2's rendered prompt starts with all 11,187 tokens of turn 1 (system and tools
byte-identical across turns; Claude Code's system-prompt snapshot is on by default). So `--reuse` + `--warm` cover it
with no new mechanism; H03-T's warm renders the assistant turn as the next request will (tool_calls via tojson), and
the LCP check keeps it exact when the model's own JSON spacing differs. Serve the agent preset with --warm-delay-ms
long enough that tool runs (seconds) do not race the warm (measured: immediate warm cost +46-55% in tight loops).
**3.6 Context budget [calc].** Prompt turn 1: 11.2 k (default tools) or 1.2 k (`--bare` / `--tools Bash,Read,Edit,Write,
Glob,Grep`). 7B KV8V cold TTFT: ~46 s at 11.2 k (47.8 s measured at 11,776) vs ~3 s at 1.2 k (linear 33.5 s x 0.086 +
attention 23 s x 0.086²). The recommended launch: a reduced tool set, CLAUDE_CODE_MAX_CONTEXT_TOKENS from e2e1.py declared_window (G408; not AUTO_COMPACT_WINDOW),
CLAUDE_CODE_MAX_OUTPUT_TOKENS <= --max-tokens-cap, CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1.
**3.7 MoE later.** Only the template (already data) and the parser family change (3.3); the mapping, writer, reuse and
tests stay. gpt-oss uses the harmony format (a third parser family); North Mini Code: read its template when chosen.

## 4. Tests, written first
Fixtures: the captured requests (capture_{bare,default,tool}.jsonl), auth redacted, paths normalised.
- T1 mapping: each fixture -> the context JSON; rendered with the native renderer == transformers' apply_chat_template
  (the reference script render_template.py) byte for byte, for Qwen2.5 and Qwen3 (and Qwen3-Coder once the renderer
  supports it); token counts on the redacted fixtures 11,010 (default) / 11,142 (tool turn 2) / 1,079 (--bare) [measured,
  tests_first.md; section 1's 11,187 / 11,325 / 1,157 are the unredacted captures with the billing block kept].
- T2 mapping edge cases: mid-messages system; tool_result str vs block list vs is_error; image -> 400; thinking blocks
  dropped; defer_loading tool not rendered; unknown field -> 400 naming it; billing block dropped; aliases; x-api-key
  and Bearer accepted, wrong key 401.
- T3 parser (table of model outputs): plain text; one call; two calls; call after text; text after a call; malformed
  JSON; unknown tool; missing required arg; wrong type; unterminated at EOS; at max_tokens; `<tool_call` split across
  tokens (hold-back); a literal `<tool_call>` inside a code block (rejected, not guessed); XML family equivalents.
- T4 SSE writer: event order and JSON shape against the sequence above; ids unique; usage numbers; error event.
- T5 server with --fake-engine (no GPU, tests/test_server_native.py style): fake text containing a Hermes call ->
  the exact SSE byte stream; max_tokens 128000 -> clamped; over-long prompt -> 400 with the numbers; prefix reuse
  counters on turn 2 (10,752 rows = 21 whole 512-row blocks of the 11,041-token common prefix on the fake, --reuse 512).
- E2E-1 (GPU, under the measuring lock, after queue 63): `claude -p` against the real server, the dense 3B and the 7B,
  `--tools Bash,Read,Edit` in a temp repo, a 5-task script (list, read, edit a file, run a test, fix a failing test);
  record tool-call validity rate, rejected calls, TTFT / tok/s per turn, reuse rows, task success.
- E2E-2: the default tool set (11.2 k prompt) on the 7B: TTFT, compaction behaviour (G408: MAX_CONTEXT_TOKENS, not AUTO_COMPACT_WINDOW).
- E2E-3: interactive `claude` (TTY) once against capture_server.py to list the side calls and their model names.
