# Plan: stage 3 of the KAT engine - tokenizer and chat template of `qwen3_5_moe`

Status: design, tests and implementation, 2026-11-17, CPU only. Not yet reviewed (the panel is unreachable, Codex
review is the next step before commit). Register rows served: G435, G437 (part a, the split block only), G438.
Line numbers are of commit b2f6883c, before this change. Source of every reference value: transformers 5.18.0 /
tokenizers 0.23.2 (`Qwen3_5Tokenizer`), run once on the checkpoint's four tokenizer files, offline, no remote code.

## 1. What exists and is reused
| Block | File | Reused for KAT |
|---|---|---|
| Byte-level BPE, NFC, added tokens, split-pattern matcher | native/tokenizer.h | all of it; one flag and one table added |
| Jinja subset renderer (macros, `|items`, `|safe`, `loop.previtem`, slices) | native/chat_template.h | all of it; literal macro defaults added |
| Tool-call family and output parser (`xml`: `<function=` / `<parameter=`) | native/anthropic_map.h:357-361, :399-540 | unchanged: KAT's template is the `xml` family |
| Stop ids from generation_config.json (number or list) | native/server_main.cpp:2260-2280, tools/serve.py:67-80 | unchanged: `[248046, 248044]` is read as is |
| Host drivers | build/tokenize, build/chat_template, build/anthropic_map | one option, one op added |

No second tokenizer, renderer or parser is written.

## 2. Gaps found (each is a register row to write)
1. native/tokenizer.h:389-392 refuses KAT's split pattern: its words are `[\p{L}\p{M}]+` and its punctuation class
   excludes `\p{M}`. native/unicode_tables.h has no `\p{M}` table.
2. native/tokenizer.h:296 and native/capi_tokenizer.cpp:88-92 ignore tokenizer_config.json's `added_tokens_decoder`.
   transformers adds the seven entries tokenizer.json lacks (ids 248070-248076, audio and TTS tokens), so the
   vocabulary is 248,077, not 248,070, and `<tts_pad>` is one id, not several.
3. native/capi_tokenizer.cpp:59 reads the template only from tokenizer_config.json. transformers prefers a sibling
   chat_template.jinja. KAT's two copies differ: the config copy raises 'System message must be at the beginning.'
   on a later system message, the .jinja file renders it (G435's point).
4. native/chat_template.h:906 refuses macro parameter defaults; KAT's `render_content(content, do_vision_count,
   is_system_content=false)` has one, so every render failed.
5. No thinking split exists (G437 a): native/anthropic_map.h has only the tool-call parser.
6. tools/gen_unicode_tables.py cannot be run or `--check`ed on this host: UnicodeData-16.0.0.txt is absent and
   downloads are not allowed in this task.
7. The stage-1 venv path is recorded nowhere (research/n5/results/n35/q35_gate_b.py:15-22 says `<venv python>`).
8. An empty message list: transformers raises its own error before the template runs, the native path returns the
   template's 'No messages provided.' Both refuse; the texts differ.
9. KAT's license and source revision are not recorded locally, so its template is not copied into tests/fixtures.

## 3. What is new
- `uni::kMarks` (321 ranges, 2,501 code points [measured]: Mn + Mc + Me of Unicode 16.0.0), measured from the reference
  regex engine on every code point with the method that reproduces the committed kLetters and kNumbers exactly; the
  generator emits it from the same UnicodeData.txt (gap 6: its `--check` is still to run).
- `pretokenize(s, ndig, marks)`: with `marks`, a word is a run of letters or marks and a mark is not punctuation. The
  third accepted pattern sets it; any other pattern is still refused.
- `Tokenizer::from_file(path, config)`: merges `added_tokens_decoder` in id order through the same per-token checks
  as tokenizer.json's list (`add_token`, the old loop body). An entry that restates an existing added token must match
  its content and flags exactly, otherwise the load is refused. Checked on every local model: no file disagrees.
- `ctok_open`: chat_template.jinja beside the config is the template; without the file, the config's. The two local
  models that ship both (Llama-3.2, Qwen3-Coder-30B) have identical copies, so nothing changes for them.
- Macro parameter defaults, literals only (the same value whenever jinja2 evaluates it); a non-literal default, a
  non-default parameter after a default and keyword arguments stay refused.
- `ThinkSplit` (native/anthropic_map.h): thinking up to `</think>`, trimmed as the template trims
  `reasoning_content`; the answer after the close, its whitespace and repeated closes; a `<tool_call>` inside the
  reasoning ends it and the call goes to the existing Parser; an unclosed block is all thinking. Streaming holds back
  trailing whitespace and a possible tag prefix, so no chunking changes the result.
- `build/libctok_host.so`: native/capi_tokenizer.cpp built by the host compiler, so the serving ABI is tested by
  ctypes without loading the CUDA library.

Numerics tier: none (no kernel, no dispatch entry, no device allocation; dispatch.json and the VRAM model unchanged).
The tokenizer change is byte_identical for every existing family: their patterns do not set `marks`, their configs
restate tokenizer.json's added tokens exactly.

## 4. Not in this stage (stays open under G437)
The server wiring: `thinking_delta` SSE frames and the signature, input `thinking` blocks to `reasoning_content`
(native/anthropic_map.h:219-222 drops them), the request's `thinking` field to `enable_thinking`, and the
`preserve_thinking` decision by measurement. KAT's vendor sampling defaults (temperature 1.0, top_p 0.95, top_k 20)
are read by tools/serve.py but Carthage decodes greedily (standing rule; G438, the conditional sampling decision).

### 4.1 Server wiring of ThinkSplit: not started, what it needs (review follow-up, 2026-11-17)
Not started because native/server_main.cpp is compiled only into build/carthage-server, an nvcc build (Makefile:142-150)
that links the engine sources: the `--fake-engine` tests (tests/test_server_messages.py) run that binary, so testing the
wiring means rebuilding the GPU binary, which this CPU-only stage may not do. Exactly what is needed:
1. **Tags from the template, one copy.** A `think_tags(src)` beside `family(src)` (native/anthropic_map.h:361) returns
   {open, close}: `<think>` / `</think>` when the template text holds both, else empty (no split: the 30B and Qwen2.5
   are unchanged, G437's prediction). `ThinkSplit` takes the close tag and the tool-call open tag as constructor
   arguments in place of its constants (native/anthropic_map.h:893); the tool-call tag comes from the same constant the
   `Parser` uses (native/anthropic_map.h:530, made reachable), so `<tool_call>` is written once.
2. **Whether the prompt ends in an open block** is read from the rendered prompt, not assumed per family: the split is
   open when the rendered text ends with the open tag plus whitespace (KAT with thinking on; false with
   `enable_thinking` false). Store the tags in `Server::tok` at startup (native/server_main.cpp:2424, beside `family`).
3. **Output** (native/server_main.cpp:1692-1730 and the stream loop after it): a `ThinkSplit` in front of the `Parser`
   in `messages_reply`. Non-stream: feed the whole text, emit a `thinking` block (with a signature) before the blocks
   of `blocks_of(parser, answer, finish)`. Stream: per engine event, thinking text goes out as `content_block_start`
   type thinking, `thinking_delta` frames, then `signature_delta` and `content_block_stop` when the split closes; the
   answer part is fed to the parser as today, with block indices shifted by one. `finish()` on the last event.
   `am::Block` gains a thinking kind (native/anthropic_map.h, `Block::json`).
4. **Input:** `assistant_message` (native/anthropic_map.h:199-232) passes a `thinking` block as the turn's
   `reasoning_content` instead of dropping it (:219-222); `redacted_thinking` is accepted and skipped; the request's
   `thinking` field maps to the template's `enable_thinking` (G302).
5. **Tests first** in tests/test_server_messages.py with `--fake-engine` on a model directory holding the KAT tokenizer
   and template: G437 (a) and (b) as written in the row, plus a 30B / Qwen2.5 row showing no change, and reasoning
   tokens counted against max_tokens.
6. **Build:** `make build/carthage-server` (nvcc) under the measuring lock's rules; no kernel, dispatch or VRAM change
   (tier: none, server only). Size [estimate]: 150 to 200 lines of C++ plus the tests, over the ~150-line bound.
`preserve_thinking` (G437 c, d) stays a measurement on a recorded session.

## 5. Predictions and measurements
| Quantity | Predicted [calc] | Measured |
|---|---|---|
| tokens.json | 35 KB | 53.3 KB: 287 texts, 2,010 ids, 114 decode rows |
| chat.json | 80 KB | 130.0 KB: 104 cases, 12 of them refusals |
| Fixture generation | no prediction made | 10.2 s, 523 MB peak RSS |
| tests/test_q35_tokenizer.py | under 15 s | 14.6 s, 1.13 GB peak RSS, 12 tests (first version 37.7 s: see below) |
| The four affected test files | no prediction made | 603.6 s, 259 passed, 1 skipped; peak RSS 4.13 GB |
| VRAM, GPU launches | 0 | 0 (no GPU process, `CUDA_VISIBLE_DEVICES=''`) |

Both fixture sizes missed by more than 15% (+52%, +62%). Cause: the estimate counted the texts, not the JSON: each id
costs about 7 bytes, the decode rows repeat every text twice (with and without special tokens), and each chat case
carries its own copy of the messages and the tool schemas. The first chat.json was 292 KB; the kwargs matrix was cut
to the thinking variants on the conversations that have reasoning. The first
version of the new test file took 37.7 s against the 15 s predicted: it started one driver process per added token (33
loads of a 248,077-entry tokenizer.json at about 0.7 s each). The fixture already holds each added token alone, so the
loop was replaced by a lookup: 14.6 s. The combined run's 4.13 GB peak is 3% over this task's 4 GB cap; the new file
alone peaks at 1.13 GB, so the peak comes from tests/test_tokenizer_native.py (every code point, now for five
tokenizers). Register row to write.

## 6. Gates
| Gate | Result [measured] |
|---|---|
| Token ids equal to transformers on the fixture corpus | pass: 287 / 287 texts, 2,010 ids, with and without `add_special`; each of the 33 added tokens alone is its id |
| Decode equal (with and without special tokens) | pass: 114 / 114 sequences in both modes |
| Rendered prompts byte-equal | pass: 104 / 104 cases (92 texts byte-equal, 12 refusals refused, three reasons checked verbatim) |
| Split pattern with marks against HF tokenizers on adversarial text | pass: 35,006 / 35,006 texts (20,000 random mixes, every mark in six contexts) |
| Live comparison with HF tokenizers on the checkpoint (tests/test_tokenizer_native.py) | pass (`[qwen3.5]`, 59 s) |
| Serving ABI: .jinja precedence, config tokens, prompt token counts, stop ids | pass: vocabulary 248,077; `<tts_pad>` = [248072]; stop ids [248046, 248044] are single tokens; five malformed configs refused |
| Thinking split: inverse of the template on every chunking | pass: every fixture turn with reasoning, whole / per character / random cuts; 11 edge cases |
| Existing families unchanged (tokenizer, template, messages tests) | pass: the 259 above include tests/test_chat_template_native.py and tests/test_server_messages.py; build/test_tokenizer 0 failed |
