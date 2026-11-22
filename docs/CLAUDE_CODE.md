# Claude Code on Carthage

Claude Code runs against the Qwen3-Coder-30B-A3B (the default) or KAT-Coder-V2.5-Dev (`--model kat`, its section
below) served by Carthage on the GTX 1650 (4 GB). One tool starts both
sides from the definitions the end-to-end rows use (N5 G402; what those rows measured, and at which window, is
stated at the end):

```
python3 tools/claude_code.py serve            # terminal 1: the server, on loopback, under the measuring lock
python3 tools/claude_code.py run              # terminal 2: claude, in the directory to work in
python3 tools/claude_code.py run -p "..."     # one prompt; everything after `run` goes to claude
python3 tools/claude_code.py env              # print the client's environment and command instead
```

The launcher's own options (`--model`, `--port`, `--window`, `--dry-run`) come before the mode.

`serve` takes 47 s to load, 80 s when the model file is not in the page cache [measured, queue n32z run 2] and refuses to start while another process is on the
GPU (N5 G401). The key is random, made once, in `~/.local/state/carthage/claude_code/key` (mode 0600). The server
listens on 127.0.0.1 only.

## The profile

The serve command and the client's environment are the harness's own definitions (`serve_30b`, `client_env`,
`CLIENT_FLAGS` and `TERSE` in `research/n5/results/claude_backend/e2e1/e2e1.py`); `tests/test_claude_code_launcher.py`
holds the launcher to them.

| Setting | Value | Why |
|---|---|---|
| Client | `--bare --tools Bash,Read,Edit` | The first request is 1,212 prompt tokens and 3 tools. Without `--bare` it is 11,375 tokens and 12 tools [measured, fake engine]: about 59 s before the first token at the 30B's 192 tokens/s prefill, against 6 s [calc], and 46% of the window. Only `--bare` is measured. |
| System prompt | the `terse` sentence, appended | Fewer narrated tokens (N5 G372, G378). |
| Window | 24,576 tokens (`--window N` for another) | The elastic KV slab with the RoPE sidecar (N5 G378 e): answers equal in both KV layouts to 22,327 tokens, VRAM unchanged [measured, queue n32y]. 32,768 is refused at load: its KV cache alone is 3,072 MiB against 2,831 MiB free, and every 1,024 positions take 40 expert blocks from the cache, so the longest window that loads is not the fastest (N5 G400). A window of 8,192 or less needs no sidecar; a longer one finds `MODEL.rope*.bin` next to the model when `CARTHAGE_ROPE_TABLE` is unset. |
| Output cap | 4,096 tokens per answer | The harness's cap. |
| Tool-result caps | Read 13,377 tokens, Bash 13,377 characters at the 24,576 window (`tool_result_cap`) | One tool result must fit under the compaction point after a summary; by default Read returns up to 25,000 tokens and Bash about 30,000 characters, so one large result could pass the window by itself. Bash is capped in characters at the tokenizer's floor of one character a token (numbers and JSON [measured]); the client counts a Read with the server's exact count. N5 G413. |
| Key | `ANTHROPIC_AUTH_TOKEN` (a bearer token), model name `carthage` | No Anthropic login, subscription or network is used: as `ANTHROPIC_API_KEY` the client asks on first use whether to take the key, with No preselected, and answered No it uses a stored subscription login instead; as a bearer token it never asks [measured, an expired login in the home, no route to Anthropic: N5 G442, `research/n5/results/claude_backend/cc_trace`]. |
| Compaction | `CLAUDE_CODE_MAX_CONTEXT_TOKENS` = 35,748 at the 24,576 window (`declared_window` in the harness) | The client summarises the conversation once a prompt reaches about 18,650 tokens, early enough for the summary request to get its whole reply; if a prompt still passes the window, the server answers `prompt is too long: N tokens > M maximum` and the client summarises then (N5 G407, G408) [measured on a fake server, Claude Code 2.1.322]. `CLAUDE_CODE_AUTO_COMPACT_WINDOW` has no effect below 100,000, and with a model name starting with `claude-` the client ignores the window. Below a window of about 13,600 tokens (a summary, the first request and one capped tool result must fit under the trigger) no proactive compaction fits and the launcher says so. These rules are the traced client's, not documented ones: a new client version is re-traced with `tools/cc_trace.py`. |
| Tool shell | zsh, with a trap that orders the tool's `grep` | The Bash tool's `grep` prints files in a varying order under zsh and bash (6 orders in 46 runs under bash [measured]); the model reads that output, so a session was not reproducible (N5 G384). The trap is zsh only: `BASH_ENV` does not reach the tool's shell [measured]. Without zsh the launcher refuses to start. |
| VRAM cap | 3,600 MiB (`VRAM_KILL_MB`) | Peak 3,584 MiB [measured, queue n32z run 2]. |

Decoding is exact greedy: the same host, model and configuration give the same tokens.

## What is measured

E2E-2 (12 small repository tasks, hidden tests, the agent boxed), profile `run,short,terse`, the 24,576 window, queue
n32z run 2 (`research/n5/results/n32/qz`) [measured]: 9 of 12 tasks pass (95% interval 47% to 91%), 61.4 successful
tasks per hour, 57 turns, 109,190 prompt and 9,303 output tokens in 528 s, peak VRAM 3,584 MiB. The row was run twice:
both runs are equal turn for turn on all 12 tasks, and equal to the 8,192-window row of queue n32x run 2. The long
window costs nothing measurable there: request wall -0.03% and -0.15%, inside the 0.12% difference between the two
runs.

With the current client settings (model name `carthage`, the bearer key, the compaction window: N5 G407, G408, G442,
G446), queue n33a (`research/n5/results/n33/qa`) [measured]: 8 of 12 pass, 615.6 s, 67 turns, 140,710 prompt and
10,738 output tokens; no request refused, no compaction needed (largest prompt 3,588 tokens). Every prompt is 5 tokens
shorter (the empty system message the client sends only under a `claude-` name), which changed the first reply in 7 of
12 tasks: greedy decoding then follows other trajectories, so the row differs by one task (rename) and by its number of
turns, not by speed (57.3 against 56.7 ms of wall per output token).

Not the same as the launcher, and stated so:
- The rows run the agent in a box with the repository bound at a short path (`short`) and python3 allowed without a
  prompt (`run`). The launcher runs claude in your directory with your permissions; nothing is boxed.
- A long conversation costs prefill: 11,996 new prompt tokens took 62 s [measured, queue n32y]. Reused prefixes are
  not paid again (`--reuse 512`).

## KAT-Coder-V2.5-Dev on Carthage

`--model kat` serves KAT (family `qwen3_5_moe`) natively and starts the client as the reference rows do (N5 G770):

```
python3 tools/claude_code.py --model kat serve
python3 tools/claude_code.py --model kat run
```

- Server: the harness's `serve_kat` (file `kat-dev-g64s.cbin`, window 32,768, thinking off, greedy) with
  `--stagnation-note on --repeat-turn-results same` (the second since N5 G771: a command repeated while its output
  changes is not ended as a loop; the rows were measured without it, and 9 targeted tasks with it passed 9 of 9
  twice). Client: the same flags as above with the text of the rows' profile
  `run,short,terse,validator,selfcheck,lessons,free` appended to the system prompt.
- E2E-2, 32 tasks [measured, `research/n5/results/n37`]: 25 (row g64s_w32, this file and window), 26 and 25 (the
  two reference rows before it). One row does not rank two settings.
- Memory [measured, `research/n5/results/n37/g758_peak`]: 1,236 MiB after load; one request of 32,466 prompt tokens
  peaks at 3,592 MiB, 8 MiB under the server's 3,600 MiB line, and took 186 s for its prefill and 118 tokens.
- The rows measure three tools (`--tools Bash,Read,Edit`). The default tool set, MCP servers, subagents and very
  long sessions are not measured yet (N5 G769).
- As for the 30B: the rows box the agent and allow python3 without a prompt; the launcher runs claude in your
  directory with your permissions.

## KAT-Coder-V2.5-Dev through llama.cpp

Before Carthage ran the family, KAT was served by llama.cpp (build 5a4afd8) with the settings the rows of queues
n34a to n34d measured:

```
llama-server -m Kwaipilot_KAT-Coder-V2.5-Dev-Q4_K_M.gguf --host 127.0.0.1 --port 8765 --api-key-file KEYFILE \
    -a carthage -c 24576 -np 1 --temp 0 --seed 0 -ngl 99 --n-cpu-moe 39 --jinja \
    --chat-template-kwargs '{"enable_thinking":false}' --reasoning-budget 0

ANTHROPIC_BASE_URL=http://127.0.0.1:8765 ANTHROPIC_AUTH_TOKEN=$(cat KEYFILE) ANTHROPIC_MODEL=carthage \
ANTHROPIC_SMALL_FAST_MODEL=carthage CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 CLAUDE_CODE_ATTRIBUTION_HEADER=0 \
CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096 claude --bare --tools Bash,Read,Edit
```

`--n-cpu-moe 39` is the fit for 4 GB at this window (peak 3,162 MiB); the client sends no temperature, so the
server's `--temp 0` makes every reply greedy.

What is measured (E2E-2, 32 tasks, profile `run,short,terse`, `research/n5/results/n34`) [measured]:
- Decode 18.3 tok/s. Eight rows of this model pass 22 to 26 of 32 (mean 23.6, standard deviation 1.6) at 16 to 25
  successful tasks per hour; the Qwen3-Coder-30B on Carthage passes 20 to 21 at 37 to 41 per hour (two rows).
- One row does not rank two settings: a prompt change with no intended effect moved the count by 4 (N5 G473).
- `CLAUDE_CODE_ATTRIBUTION_HEADER=0` removes a first system block that differs per conversation; with it the server
  reuses the system prompt, and a new conversation's first reply starts after 0.6 to 3.4 s instead of 6.4 to 9.1 s
  (N5 G461).
- Tried and not kept: thinking on (24, and 23 with `preserve_thinking`), a verify instruction (23, slower), the
  model card's sampling (26, a tie with greedy), `--load-mode none` (no gain), every drafting mode (`--spec-type
  ngram-mod`, a 0.8B draft model: slower or equal).
- Open: 6 experts per token (`--override-kv qwen35moe.expert_used_count=int:6`) decodes 25% faster and passed 23 in
  its one row; its quality is not yet read (N5 G464).
