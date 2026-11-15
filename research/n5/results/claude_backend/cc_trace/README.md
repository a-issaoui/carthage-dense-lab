# Claude Code against a scripted fake server: client-side trace findings

Date: 2026-11-15. Client: Claude Code 2.1.322, `--bare` unless a run says otherwise, in the E2E harness's environment
and box (`research/n5/results/claude_backend/e2e1/e2e1.py`). No engine and no GPU: every number is [measured] on the
fake server, and a token count is the fake's estimate (JSON characters / 3.5), not a tokenizer's.

Tool: `tools/cc_trace.py`. The runs were made with its scratch version (`<scratch>/trace/cctrace.py` and `ptyrun.py`,
merged into the tool). Each `<run>.json` here is that run's trace scrubbed by `tools/cc_trace.py NAME --work
<scratch>/trace/w/<run> --scrub-only --scrub-out DIR`: local paths read `<work>`, `<repo-root>`, `<home>`, ids read
`<id>`, each request keeps the first 200 characters of its last message. The raw traces, the request bodies and the
screen logs stayed in `<scratch>/trace/w/<run>/` and are not kept.

## Runs

Options are those that differ from the tool's defaults; `count` is the number of count_tokens requests among the
requests. The timeout of each run is in its file (`args.timeout`). `i0b` is the run named i0 (the first attempt left
no trace).

The fake's script changed while the runs were made, and the traces show it: t3a and t3c answer the client's summary
request with a tool call (the client reports "summarization produced empty response"); t3d (the answers started again at data01
after each compaction, so it looped to its timeout: 11,851 requests, 25 MB) is not kept; t3e, with the
same options, is the script `tools/cc_trace.py` has (it continues at data07 and finishes). The findings below cite
t3e, not the earlier runs.

| run | options | rc | timed out | wall s | requests | count |
|---|---|---|---|---|---|---|
| b_cap20k_20 | `--turns 1 --file-kb 20 --env BASH_MAX_OUTPUT_LENGTH=20000` | 0 | no | 1.0 | 2 | 0 |
| b_cap20k_28 | `--turns 1 --file-kb 28 --env BASH_MAX_OUTPUT_LENGTH=20000` | 0 | no | 1.1 | 2 | 0 |
| b_cap20k_40 | `--turns 1 --file-kb 40 --env BASH_MAX_OUTPUT_LENGTH=20000` | 0 | no | 1.0 | 2 | 0 |
| b_nocap_20 | `--turns 1 --file-kb 20 --unset BASH_MAX_OUTPUT_LENGTH` | 0 | no | 1.0 | 2 | 0 |
| b_nocap_28 | `--turns 1 --file-kb 28 --unset BASH_MAX_OUTPUT_LENGTH` | 0 | no | 1.0 | 2 | 0 |
| b_nocap_40 | `--turns 1 --file-kb 40 --unset BASH_MAX_OUTPUT_LENGTH` | 0 | no | 1.0 | 2 | 0 |
| base | `(defaults)` | 0 | no | 1.7 | 4 | 0 |
| c0 | `--turns 1 --file-kb 60` | 0 | no | 1.0 | 3 | 1 |
| c1 | `--turns 1 --file-kb 60 --env CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS=2000` | 0 | no | 0.9 | 3 | 1 |
| c2 | `--turns 1 --file-kb 300` | 0 | no | 1.0 | 2 | 0 |
| claudealias | `--turns 40 --file-kb 2 --unset CLAUDE_CODE_AUTO_COMPACT_WINDOW --env CLAUDE_CODE_MAX_CONTEXT_TOKENS=24576` | 0 | no | 3.6 | 41 | 0 |
| f1 | `--turns 80 --file-kb 1 --unset CLAUDE_CODE_AUTO_COMPACT_WINDOW --env ANTHROPIC_MODEL=qwen3-coder-30b --env CLAUDE_CODE_MAX_CONTEXT_TOKENS=24576 --env CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096` | 0 | no | 5.6 | 86 | 0 |
| f2 | `--turns 80 --file-kb 1 --unset CLAUDE_CODE_AUTO_COMPACT_WINDOW --env ANTHROPIC_MODEL=qwen3-coder-30b --env CLAUDE_CODE_MAX_CONTEXT_TOKENS=30000 --env CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096` | 0 | no | 5.0 | 83 | 0 |
| f3 | `--turns 80 --file-kb 1 --unset CLAUDE_CODE_AUTO_COMPACT_WINDOW --env ANTHROPIC_MODEL=qwen3-coder-30b --env CLAUDE_CODE_MAX_CONTEXT_TOKENS=24576 --env CLAUDE_CODE_MAX_OUTPUT_TOKENS=2048` | 0 | no | 3.3 | 85 | 0 |
| f4 | `--turns 80 --file-kb 1 --usage-scale 0.5 --unset CLAUDE_CODE_AUTO_COMPACT_WINDOW --env ANTHROPIC_MODEL=qwen3-coder-30b --env CLAUDE_CODE_MAX_CONTEXT_TOKENS=40000 --env CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096` | 0 | no | 3.1 | 81 | 0 |
| f5 | `--turns 80 --file-kb 1 --usage-out 2000 --unset CLAUDE_CODE_AUTO_COMPACT_WINDOW --env ANTHROPIC_MODEL=qwen3-coder-30b --env CLAUDE_CODE_MAX_CONTEXT_TOKENS=30000 --env CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096` | 0 | no | 4.0 | 84 | 0 |
| h1 | `--turns 60 --file-kb 1 --limit 8000` | 0 | no | 6.5 | 71 | 0 |
| h2 | `--turns 60 --file-kb 1 --limit 8000 --overflow-msg "prompt is too long: {n} tokens > 6000 maximum"` | 0 | no | 7.7 | 75 | 0 |
| h3 | `--turns 60 --file-kb 1 --limit 8000 --overflow-msg "prompt is too long"` | 0 | no | 9.4 | 101 | 0 |
| half | `--turns 40 --file-kb 2 --usage-scale 0.5 --unset CLAUDE_CODE_AUTO_COMPACT_WINDOW --env ANTHROPIC_MODEL=qwen3-coder-30b --env CLAUDE_CODE_MAX_CONTEXT_TOKENS=24576` | 0 | no | 3.9 | 43 | 0 |
| i0b | `--turns 1 --script (7 steps)` | -15 | yes | 44.5 | 0 | 0 |
| i1 | `--turns 1 --script (11 steps)` | 1 | no | 19.5 | 0 | 0 |
| i2 | `--turns 1 --script (13 steps)` | 1 | no | 21.5 | 0 | 0 |
| i3 | `--turns 1 --script (5 steps)` | -15 | yes | 39.3 | 2 | 0 |
| i4 | `--script (17 steps)` | -15 | yes | 284.8 | 8 | 0 |
| i5 | `--turns 2 --unset ANTHROPIC_SMALL_FAST_MODEL --script (7 steps)` | -15 | yes | 35.3 | 4 | 0 |
| i6 | `--turns 1 --first-byte-s 25.0 --script (6 steps)` | -15 | yes | 54.5 | 1 | 0 |
| i7 | `--turns 1 --png-kb 1500 --script (4 steps)` | -15 | yes | 38.7 | 2 | 0 |
| i8 | `--turns 1 --no-bare --script (4 steps)` | -15 | yes | 50.2 | 2 | 0 |
| i9 | `--turns 1 --unseed-key --script (6 steps)` | -15 | yes | 33.4 | 2 | 0 |
| p85 | `--turns 40 --file-kb 2 --unset CLAUDE_CODE_AUTO_COMPACT_WINDOW --env ANTHROPIC_MODEL=qwen3-coder-30b --env CLAUDE_CODE_MAX_CONTEXT_TOKENS=24576 --env CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=85` | 0 | no | 4.2 | 45 | 0 |
| p95 | `--turns 40 --file-kb 2 --unset CLAUDE_CODE_AUTO_COMPACT_WINDOW --env ANTHROPIC_MODEL=qwen3-coder-30b --env CLAUDE_CODE_MAX_CONTEXT_TOKENS=24576 --env CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=95` | 0 | no | 4.4 | 45 | 0 |
| r_off | `--env CLAUDE_CODE_ENABLE_AWAY_SUMMARY=0 --env CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION=false --env CLAUDE_CODE_DISABLE_TERMINAL_TITLE=1 --script (17 steps)` | -15 | yes | 285.2 | 7 | 0 |
| r_on | `--script (17 steps)` | -15 | yes | 285.0 | 8 | 0 |
| s1 | `--turns 1 --unseed-key --script (7 steps)` | -15 | yes | 34.5 | 0 | 0 |
| s2 | `--turns 1 --unseed-key --unset ANTHROPIC_API_KEY --env ANTHROPIC_AUTH_TOKEN=e2e1-dummy-loopback-key --script (7 steps)` | -15 | yes | 34.3 | 2 | 0 |
| s3 | `--turns 1 --script (7 steps)` | -15 | yes | 34.8 | 2 | 0 |
| s4 | `--turns 1 --no-bare --unseed-key --script (7 steps)` | -15 | yes | 34.5 | 0 | 0 |
| s5 | `--turns 1 --no-bare --unseed-key --unset ANTHROPIC_API_KEY --env ANTHROPIC_AUTH_TOKEN=e2e1-dummy-loopback-key --script (7 steps)` | -15 | yes | 34.5 | 2 | 0 |
| s_attr | `--turns 1 --env CLAUDE_CODE_ATTRIBUTION_HEADER=0` | 0 | no | 1.4 | 2 | 0 |
| s_base | `--turns 1` | 0 | no | 1.3 | 2 | 0 |
| s_g412 | `--turns 1 --env CLAUDE_CODE_DISABLE_TERMINAL_TITLE=1 --env CLAUDE_CODE_ENABLE_AWAY_SUMMARY=0 --env CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION=false --env CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK=1` | 0 | no | 1.4 | 2 | 0 |
| s_git | `--turns 1 --env CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS=1` | 0 | no | 1.4 | 2 | 0 |
| s_haiku | `--turns 1 --unset ANTHROPIC_SMALL_FAST_MODEL` | 0 | no | 1.3 | 2 | 0 |
| s_haikuset | `--turns 1 --unset ANTHROPIC_SMALL_FAST_MODEL --env ANTHROPIC_DEFAULT_HAIKU_MODEL=claude-opus-5-5` | 0 | no | 1.4 | 2 | 0 |
| s_hint | `--turns 1 --env CLAUDE_CODE_GATEWAY_HINT_HEADERS=1` | 0 | no | 1.4 | 2 | 0 |
| s_simple | `--turns 1 --env CLAUDE_CODE_SIMPLE_SYSTEM_PROMPT=1` | 0 | no | 1.4 | 2 | 0 |
| s_sysp | `--turns 1 --flags "--system-prompt You_are_a_coding_agent."` | 0 | no | 1.4 | 2 | 0 |
| t1a | `--turns 20` | 0 | no | 2.5 | 21 | 0 |
| t1b | `--turns 20 --unset CLAUDE_CODE_AUTO_COMPACT_WINDOW --env ANTHROPIC_MODEL=qwen3-coder-30b --env CLAUDE_CODE_MAX_CONTEXT_TOKENS=24576` | 1 | no | 1.8 | 9 | 0 |
| t1c | `--turns 30 --file-kb 2 --unset CLAUDE_CODE_AUTO_COMPACT_WINDOW --env ANTHROPIC_MODEL=qwen3-coder-30b --env CLAUDE_CODE_MAX_CONTEXT_TOKENS=24576` | 0 | no | 3.3 | 34 | 0 |
| t1d | `--turns 40 --file-kb 1 --unset CLAUDE_CODE_AUTO_COMPACT_WINDOW --env ANTHROPIC_MODEL=qwen3-coder-30b --env CLAUDE_CODE_MAX_CONTEXT_TOKENS=24576` | 0 | no | 3.5 | 43 | 0 |
| t1e | `--turns 40 --file-kb 1 --unset CLAUDE_CODE_AUTO_COMPACT_WINDOW --env ANTHROPIC_MODEL=qwen3-coder-30b --env CLAUDE_CODE_MAX_CONTEXT_TOKENS=8192` | 1 | no | 1.9 | 7 | 0 |
| t1f | `--turns 40 --file-kb 1 --unset CLAUDE_CODE_AUTO_COMPACT_WINDOW --env ANTHROPIC_MODEL=qwen3-coder-30b --env CLAUDE_CODE_MAX_CONTEXT_TOKENS=24576 --env CLAUDE_CODE_MAX_OUTPUT_TOKENS=1024` | 0 | no | 3.5 | 42 | 0 |
| t3a | `--turns 20 --limit 20000` | 1 | no | 1.8 | 9 | 0 |
| t3b | `--turns 20 --limit 20000 --overflow-msg "the prompt is {n} tokens; the context limit is {m}"` | 1 | no | 1.8 | 10 | 0 |
| t3c | `--turns 12 --limit 20000` | 1 | no | 1.7 | 9 | 0 |
| t3e | `--turns 12 --limit 20000` | 0 | no | 2.3 | 20 | 5 |
| t5a | `--turns 1 --first-byte-s 330.0` | 0 | no | 601.5 | 3 | 0 |
| t5b | `--turns 1 --first-byte-s 400.0 --ping-s 10.0` | -15 | yes | 800.1 | 2 | 0 |
| w36 | `--turns 40 --file-kb 2 --unset CLAUDE_CODE_AUTO_COMPACT_WINDOW --env ANTHROPIC_MODEL=qwen3-coder-30b --env CLAUDE_CODE_MAX_CONTEXT_TOKENS=36000` | 0 | no | 3.6 | 42 | 0 |

## Findings
- t1a today (alias claude-opus-5-5, AUTO_COMPACT_WINDOW=24576): 21 requests to 57,063 est tokens, never compacts.
- t3b today + server limit 20,000 with Carthage's wording: the same request is sent 3 times, then "API Error: 400 ..." and the run ends (rc 1).
- t3e today + limit 20,000 with "prompt is too long: N tokens > M maximum": client drops the last turn group, sends a summary request
  (same system, same tools, conversation prefix kept + a ~1,860 est-token instruction as the last text block, max_tokens 4096),
  then 5 count_tokens calls, then continues from a 4,176-token prompt; the task finishes (rc 0).
- claudealias: CLAUDE_CODE_MAX_CONTEXT_TOKENS=24576 with the claude- alias is ignored (no compaction to 31,597).
- t1d alias qwen3-coder-30b + MAX_CONTEXT_TOKENS=24576, max output 4096: proactive compaction after usage 7,368 (not after 6,949..7,148 in p85).
  t1f max output 1024: after 10,296. w36 (declared 36,000): after 18,542. => threshold = declared - max_output - 13,000.
- p85 / p95: CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=85 / 95 does not raise the threshold.
- t1e declared 8,192: "Autocompact is thrashing" error, run ends.
- half: usage reported at 0.5x -> compaction at est 13,981 (usage 6,990): the client sizes compaction from the server's usage.
- first request, alias claude-opus-5-5 vs qwen3-coder-30b: same system text, same tools (3,488 chars), same thinking and max_tokens;
  differences: output_config.effort medium -> high; beta header loses per-turn-control-2026-07-01; the claude alias appends an empty
  {"role":"system","content":[]} message, the other does not; stderr logs [claude-code:unrecognized_model].
- no temperature, top_k or tool_choice in any body; tool keys: see below. No request left loopback.
- T2 switches (first request, --bare -p): the system prompt is 3 blocks, 438 chars (billing header line, "You are a Claude agent, built on
  Anthropic's Claude Agent SDK.", "CWD: ...\nDate: ..."); est 1,178 tokens of which the three tool schemas are the bulk.
  CLAUDE_CODE_SIMPLE_SYSTEM_PROMPT=1, CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS=1: no change. CLAUDE_CODE_ATTRIBUTION_HEADER=0: removes the
  billing line (104 chars, the server drops it anyway). --system-prompt X: replaces only the CWD/Date block (109 chars less, loses CWD).
  => G426: nothing to gain under --bare; decided by measurement.
- The G412 switches and ANTHROPIC_DEFAULT_HAIKU_MODEL change nothing in a -p run: 2 requests, same model, in every variant (also with
  ANTHROPIC_SMALL_FAST_MODEL unset: no Haiku request in -p).
- CLAUDE_CODE_GATEWAY_HINT_HEADERS=1 adds x-claude-code-prompt-id and x-claude-code-request-class: main. x-claude-code-session-id is always sent.
- Interactive --bare sessions on a pseudo-terminal (i3, i5; first-run questions pre-answered in the throwaway home):
  the client prints at start: 'CLAUDE_CODE_AUTO_COMPACT_WINDOW="24576" reads as 24,576 tokens, so Claude Code treats it as the 100k minimum'.
  Only main requests arrive (2 for one tool turn, 4 for two user turns): no title, no suggestion, no Haiku request, also with
  ANTHROPIC_SMALL_FAST_MODEL unset. First request est 1,167 (same prompt as -p).
  A first run in a fresh HOME asks: theme, security notes, "use this custom API key?" (Enter = No, the key is then rejected and the
  session has no credentials), trust this folder (default "No, exit"). The launcher's users meet these if their HOME is new.
- i6 Esc during a 25 s silent response: the client stops; no request is re-issued (1 request in 54 s).
- i7 Read of a 1.5 MB noise PNG: arrives as tool_result.content = [{"type":"image","source":{"type":"base64","media_type":"image/jpeg",
  "data": 619,908 chars}}] (the client re-encodes to JPEG); the request body is ~620 kB.
- i8 default (no --bare) interactive: 4 tools: Bash, Edit, Read + 'DeferredToolPlaceholder' with a 'defer_loading' key; a
  {"role":"system"} message with a '# Environment' text precedes the user turn; system 6,230 chars; first request est 4,459.
  No tool_choice, temperature or top_k in any body.
- t5a no first byte for 330 s (-p): at 300 s the client re-sends the same streaming request; at 600 s it sends it non-streaming
  (x-stainless-timeout 300). So a silent stream is abandoned at 300 s on a custom base URL, twice, then the fallback.
- t5b pings every 10 s during a 400 s silent first byte: the stream is held; the client waits the full 400 s and continues (no re-send).
- i4 interactive, 3 turns then 3 minutes without input (focus-out sent): exactly 180 s after the last answer one recap request arrives:
  same system, same tools, the whole conversation + one appended user instruction (est +94); printed as "recap: ...". The next real
  turn does not contain the recap exchange. So the recap shares the conversation's prefix and evicts nothing; it costs one short generation.
- i9 the "Detected a custom API key ... Do you want to use this API key?" question (default: No) appears once in a HOME that never
  answered it; answering No records the key as rejected, and under --bare the session still uses it (2 requests arrived).
- Read caps (-p): a 60 kB file (1,181 lines): the client first POSTs the file text to /v1/messages/count_tokens, then returns the
  whole file when the count is within the cap (est 18,926 <= 25,000 default) -> a 21,891-token request. With
  CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS=2000 the same Read returns an error result instead. A 322 kB file is refused by
  size (256 kB) without a count. So the Read cap is enforced with the SERVER's count_tokens: it must be exact and cheap.

## Fine threshold (f1-f4, 1 kB tool results, non-claude alias) [measured]
| run | D | max out | D - out - 13,000 | last usage without compaction | usage at which it fired |
|---|---|---|---|---|---|
| f1 | 24,576 | 4,096 | 7,480 | 6,945 | 7,363 |
| f2 | 30,000 | 4,096 | 12,904 | 12,379 | 12,797 |
| f3 | 24,576 | 2,048 | 9,528 | 9,035 | 9,453 |
The client fires 75-535 tokens below the formula in all three: it adds its own estimate of the messages that follow
the last server usage (one ~418-token turn here). The summary request carries max_tokens = the configured cap.
f4 (D 40,000, usage reported at half): no compaction in 80 turns (last reported usage 17,239 < 22,904): the threshold
reads the server's usage only.
f5 (D 30,000, the server reporting output_tokens 2,000 per reply): fired at input usage 10,707 instead of 12,797:
2,090 earlier, so the threshold counts input + output usage of the last reply, plus the client's estimate of what
follows. Rule [measured, 4 runs]: compact when last input + last output + est(new messages) >= D - max_out - 13,000.

## Reactive compaction sizes its drop from the message (h1-h3) [measured]
1 kB tool results, refusal at 8,000, the claude alias (no proactive compaction):
- h1 `prompt is too long: 8220 tokens > 8000 maximum`: the client summarises a PREFIX (messages 1-23 + the
  instruction, 7,569 tokens: just under the stated maximum) and keeps the newer turn groups verbatim after the summary
  (the next request: summary + the 6 newest groups, 3,911 tokens). The task finishes.
- h2 the same with `> 6000 maximum` stated: the summary request is 5,501 tokens: the drop follows the stated M.
- h3 `prompt is too long` without numbers: no summary request; 400s repeat with shrinking history (9,659, 9,241...).
So the numbers are required, and the stated M decides how much room the summary's reply has: a server that states the
last servable prompt leaves the summary almost no reply room.

## No subscription needed (s1-s5, an expired login in the throwaway home, no route to Anthropic) [measured]
- s1 (`--bare`, ANTHROPIC_API_KEY, key not approved): the client asks 'Detected a custom API key... use this API
  key?' with No preselected; the first typed prompt answers it, and no request reaches the server.
- s4 (default session, the same): answered No, the banner reads 'Claude Max' (the stored login) and nothing reaches
  the server.
- s3 (the key approved), s2 (`--bare`) and s5 (default) with ANTHROPIC_AUTH_TOKEN: no question, the banner reads 'API
  Usage Billing', every request reaches the loopback server (s2, s5 with `Authorization: Bearer`), no outside
  connection. So the launcher passes the key as ANTHROPIC_AUTH_TOKEN (N5 G442).

## Tool-result caps (b_* runs, the fake calls Bash `cat data00.txt`) [measured]
- No BASH_MAX_OUTPUT_LENGTH: a 21,504-character output comes back whole; 28 kB and 40 kB outputs are saved to a file
  in the session and the result is a `<persisted-output>` preview of 2,410 characters.
- BASH_MAX_OUTPUT_LENGTH=20000: the 20 kB output (21,504 characters) is already saved and previewed. So the variable is
  the threshold, and every Bash result is at most that many characters (N5 G413 sets it to tool_result_cap).

## Recap switch (r_on / r_off: 3 turns, focus out, 215 s idle) [measured]
- r_on: one recap request ("The user stepped away...") among 8 requests.
- r_off (CLAUDE_CODE_ENABLE_AWAY_SUMMARY=0, CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION=false,
  CLAUDE_CODE_DISABLE_TERMINAL_TITLE=1): no recap, 7 requests. The launcher sets the three (N5 G412).
