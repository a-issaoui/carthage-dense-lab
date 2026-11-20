# General harness control design from the literature (2026-11-20)

Written 2026-11-20 08:45 to 09:10 while the T1 run held the tree. Register: FIXES G684 to G687. Nothing here is built;
every rule is a hypothesis until its T0 and T1. Numbers are the sources' own [reported, not verified] unless marked [measured] (ours).
Abstracts of 2608.23651, 2611.11581, 2602.07900 and 2610.32131 read at arxiv.org by me; the rest is from the three
search reports. The router review of the KAT model card is still pending and may add items.

## Our measured failure modes
F1 Rejected command resent unchanged: 35 to 40 client rejections per row [measured].
F2 Does not stop after a correct edit: code correct at the end in 23, 23 (control) and 23, 23, 24 (combined) of 32,
   scored 20, 20 and 22, 21, 22 [measured].
F3 Probing loop before any edit; the `end` rule then ends the turn on an untouched tree (roman, flatten) [measured].
F4 Six tasks always wrong: requirement misread [measured].
F5 77,099 output tokens against llama.cpp's 47,491 on the same tasks; 20 to 22 against 26 [measured].

## What the sources say, mapped
| # | Mechanism | Source | Reported effect | Mode |
|---|---|---|---|---|
| M1 | A failed call kept verbatim in the transcript makes the repeat MORE likely; "do not repeat" text does nothing; deleting the attempt is worst; replace the verbatim call with a runtime-written description, or make the failed string unreachable at the decoder | arXiv 2608.23651 (135M to 1.7B models) | repeat prob. 0.06 -> 0.54; description removes 76% | F1, F3 |
| M2 | Guidance after an error goes in a NEW USER TURN that keeps the failed exchange, naming the admissible alternative | arXiv 2611.11581 (13 open models, 3B to 70B, deterministic reruns); arXiv 2607.14167 | +14.2 points (7-8B), +10.5 (32-70B) on ToolMaze; 14/50 -> 36/50 with alternatives | F1 |
| M3 | Remove the error-prone format: code never travels through shell quoting; write a file with Edit, run it | Anthropic "Building effective agents" app. 2; Aider code-in-JSON post | no number / all four models worse | F1 |
| M4 | Cycle detection on hashed (tool, args) with cycle length 1 to 5, guarded by "working tree unchanged"; two strikes: feedback, then finish | Gemini CLI loopDetectionService; OpenHands StuckDetector (4 same pairs, 3 same errors, A-B-A-B over 6) | none measured | F2, F3 |
| M5 | Score / submit the working tree at any limit | SWE-agent autosubmit | no ablation | F2 |
| M6 | Budget shown to the model | arXiv 2511.17006 (web-search agents) | about 18% fewer calls at equal accuracy | F2, F5 |
| M7 | Asking for more self-testing does not raise correctness, only cost | arXiv 2602.07900 (5,000 runs, SWE-bench Verified) | 0 to 13 of 500, not significant | F2; explains the selfcheck regressions |
| M8 | Misread tasks: check against examples literally present in the task text; restating the spec helps only with an oracle or a stronger reviewer | ClarifyGPT, TiCoder, SpecRover | not autonomous | F4 |
| M9 | Token-level prompt parity with the reference chat template | vLLM Kimi K2 post | 218 -> 971 successful tool calls | F5 |
| M10 | Card sampling instead of greedy; Qwen docs warn that greedy gives endless repetition (stated for thinking mode) | Qwen model cards and quickstart | no agent-benchmark comparison found | F2, F3, F5 |
| M11 | 4-bit error appears as extra tokens and longer trajectories before it appears as lost accuracy | arXiv 2610.32417, 2611.02368 | up to 3.5x energy per finished task | F5 |
| M12 | The same small model varies 28 to 44 points across harnesses; no-progress loops and budget exhaustion are 57% of Qwen3-Coder-Next's failures | arXiv 2610.32131 | - | confirms F2/F3 are the main class |

## Control algorithm (server side, general, no task names)

```
per conversation (stateless: recomputed from the request history each turn, as the breaker is today)
  S = sequence of tool turns; key(turn) = hash(tool, canonical args); rejected(turn) = client refused it
  edited = an Edit or a writing command has succeeded since the last user request
  changed_since(i) = an edit succeeded after turn i

R1 rejected call (F1)                                              [M1, M2, M3]
  when the last tool result is a client rejection:
    a. render that assistant call in the prompt as a short description ("a python3 -c one-liner with comments was
       refused"), not verbatim; the client still sees its own history
    b. append the admissible form as a user-turn text: "Write the code to a file with Edit, then run: python3 FILE"
       (per rejection class: multi-line -c, heredoc, compound git)
    c. block re-emission: if the next call's canonical args equal a rejected one, the server answers itself with the
       same guidance instead of forwarding (decode-time unreachability is a later, engine-level option)

R2 no-progress cycle (F2, F3)                                      [M4]
  loop = a cycle of length 1..5 over key(), repeated >= 3 times, with no successful edit inside it;
         a rejected call never counts as a repeat (R1 owns it)
  strike 1: describe instead of replay ("ran X three times, same result, no file changed") + user-turn guidance
  strike 2: if edited: FINISH. If not edited: never end; require an Edit or a final answer next
            (tool_choice restricted for one turn)

R3 finish (F2)                                                     [M5, M6]
  FINISH = end the turn with a short final text; the harness scores the tree at any exit, timeout included
  budget line each turn ("tool calls left: k"), derived from the time limit and the measured median turn

R4 verification without over-testing (F2, F4)                      [M7, M8]
  no self-check prompt; after the first successful edit, one harness-run check: the repo's existing tests plus the
  examples copied verbatim from the task text; a failure comes back once, as a description; cap repair rounds at 3

R5 parity before behaviour (F5)                                    [M9, M10, M11]
  token-level diff of our rendered prompt against the model's own chat_template.jinja for a recorded Claude Code
  request; then card sampling as its own arm (the standing condition: only if it clearly beats greedy);
  quantisation checked by multi-token divergence, already the format experiment
```

Thresholds (3 repeats, cycle 5, 3 repair rounds) are the sources' values and are to be set by T0 replay on our
recorded rows, not imposed.

## Validation, cheapest first
| Rule | T0 (offline, minutes) | T1 targets | Cancel if |
|---|---|---|---|
| R5 parity | token diff on recorded requests | - | no diff: suspect cleared, move on |
| R1 | replay the 5 rows: fires on every rejection, nowhere else | flatten, getpath, duration, undo, template + guards | fewer rejections resent is not seen at T1 |
| R2 | replay: fires on roman, template, winner, undo loops; zero fires on the 15 always-passing tasks | roman, template, winner, undo + guards | any fire on a passing task's transcript |
| R3 | rescore of timed-out trees already done: +1 to +3 per row | getpath, duration, undo | - |
| R4 | examples extractable from how many of the 32 task texts (count first) | paginate, inventory, wordfreq, version, winner, logstats | fewer than half of the task texts carry examples |

## Not supported by evidence, so not built
One-step temperature bump as loop recovery (anecdote only); grammar-constrained tool calls as a quality lever at 30B
(repairs format, not judgment); requirement checklists (our selfcheck arm and 2602.07900 agree); a finish tool's
effect on resolved rate (no ablation).

## Limits
M1 is measured on models up to 1.7B, M2 up to 70B; neither on a 35B MoE at 4-bit. Several 2026 preprints are
single-group. Every rule above is a hypothesis until its T0 and T1.

## Addendum 08:50: the KAT model card and the router (card read by me at huggingface.co; router from the review agent)
- The V2.5-Dev card names no router. Claude Code is its benchmark harness: "agent=claude_code@2.1.195, pass@k=1,
  temperature=1.0, top_p=0.95, 256k ctx". Quickstart: thinking on by default; non-thinking example temperature 0.7,
  top_p 0.8, top_k 20, presence_penalty 1.5; `preserve_thinking` "particularly beneficial for agent scenarios".
  Serving: vLLM / SGLang with the qwen3_coder tool-call parser. The vendor shows no greedy and no thinking-off agent run.
- Only the older KAT-Dev card names claude-code-router. Review verdict: lossy, patch-driven conversion; not a model
  for a native server. Its `tooluse` transformer forces a tool call every turn plus an ExitTool; unparsable arguments
  become `{}` silently; legacy drops is_error, top_p, top_k; no loop handling; issue #1397 reports its reasoning
  transformer corrupting Qwen3.6 tool arguments [reported].
- Adopt: R6 the card's settings as arms, each alone: (a) non-thinking card sampling incl. presence_penalty 1.5;
  (b) thinking on with preserve_thinking. Greedy stays default until an arm clearly wins (standing condition).
  Keep is_error and rejection text intact; tolerant argument repair that returns an error to the model, never `{}`.
- Avoid: forced tool call each turn, silent `{}`, flattened system blocks, fabricated signatures.

## Addendum 08:58: the reference tool-call parser (read by me: vLLM v0.19.0 vllm/tool_parsers/qwen3coder_tool_parser.py, SGLang main qwen3_coder_detector.py)
- Same format and the same value conversion as native/anthropic_map.h validate_xml / convert (ours cites it).
- The reference is tolerant where ours rejects: a missing </parameter> ends at the next <parameter= or </function>;
  a missing </function> or </tool_call> is accepted; a bare <function= without <tool_call> is parsed; a value that
  does not convert degrades to a string; an unknown tool or parameter passes through, so the CLIENT answers with an
  error the model sees. Ours returns malformed_call / wrong_type / unknown_tool and the tail becomes text with no
  error to the model (G673). Zero such rejections fired in the three combined rows [measured], so this is robustness,
  not the cause of the measured failures.
- Ours is stricter in one useful way: the reference cuts a value at the FIRST </parameter>, ours at the structural
  close, so file content containing that text survives.
- Text: the reference keeps only text before the first call; text between or after calls is dropped.
- SGLang's detector declares supports_structural_tag ("qwen_3_coder"), and vLLM main has structural_tag_registry.py
  and tool_strict_level.py (listing only, not read): the reference stacks can constrain the call's structure at decode.
- R7 (candidate): on a call our parser rejects, return a tool_result-style error naming the fault to the model
  instead of silent text; accept the reference's three tolerant closes. T0: replay recorded outputs, count fires.

## Addendum 09:10: vLLM main today (commit f8ff2135; read by me: tool_parsers/__init__.py, qwen3_engine_tool_parser.py, AGENTS.md, parser/qwen3.py)
- qwen3coder_tool_parser.py is gone. `qwen3_coder` and `qwen3_xml` both map to Qwen3EngineToolParser, a thin adapter
  over vllm/parser/qwen3.py: one state machine for <think> reasoning AND tool calls (ParserEngine).
- New versus v0.19.0: whitespace-tolerant tags (`< parameter = x >`); a repeated key keeps its first position, last
  value wins; a duplicate </think> in content is dropped; <tool_call> inside reasoning ends reasoning implicitly;
  explicit recovery transitions (issue 58227): unclosed function name followed by </tool_call>, <tool_call> or
  <function= closes the call and starts the next; </function> then <tool_call> without </tool_call> accepted;
  <|im_start|>/<|im_end|> are turn boundaries. </function> no longer ends an unclosed value inside the param regex
  (the state machine ends the args at FUNC_END instead).
- The converter now emits every value as a string; schema typing moved to parser_engine.py `_coerce_dict`
  (seen as a search fragment only; the 49 KB engine file is not read).
- Structural tag "qwen_3_coder" is an xgrammar builtin and only takes effect under VLLM_ENFORCE_STRICT_TOOL_CALLING:
  constrained tool calls are opt-in, off by default.
- For R7: add the recovery transitions above to the T0 replay list; with thinking on (R6 b) the reasoning-to-tool
  implicit end and the duplicate </think> are the cases our parser must be checked against.

## Addendum 09:40: why the card recommends what it does (user question; sources read in full by a research agent, not re-read by me: arXiv 2607.05471v1 [R], the KAT card [K], the Qwen3.6-35B-A3B card [Q], the Qwen quickstart [D]; generation_config.json read by me)
- The KAT card gives NO reason for any setting; its sampling values and its preserve_thinking sentence are the base
  card's text with the model name swapped. The only stated reason anywhere is Qwen's for presence_penalty ("reduce
  endless repetitions", at "a slight decrease in model performance") and the Qwen3 quickstart's "DO NOT use greedy
  decoding ... performance degradation and endless repetitions" (thinking mode). No source gives a greedy,
  thinking-off or quantised result. generation_config.json: do_sample true, temperature 1.0, top_k 20, top_p 0.95.
- Training conditions that explain behaviour [reported]:
  - RL is PPO with importance ratios over sampled rollouts: the policy was only ever exercised stochastically
    (values not stated). Inference: under greedy, a state that repeats gives the same action, so a loop is a fixed
    point the training never had to learn to leave.
  - Repetition is penalised only inside one turn (content repetition, redundant intra-turn tool calls). Repeating
    the same call across turns carries no stated penalty: nothing trained against F1 / F3.
  - A model judge penalises "Missing Custom Validation", "Relevant Existing Tests Not Executed", "Missing Broader
    Regression Testing", "No Bug Reproduction Attempt": testing after an edit (F2) is rewarded behaviour, not a
    defect a prompt can remove (agrees with the cancelled T1 arm and with 2602.07900).
  - Errors in training are execution failures (injected dependency faults, transient failures, truncated output),
    marked <tool_use_error>, and the taught response is to continue diagnosis. A permission-rejected command appears
    in no source: the model treats a rejection like a transient failure and retries.
  - Harnesses were randomised (mini-swe-agent, Claude Code, Codex, OpenClaw, OpenHands; several tool protocols;
    full history, sliding window, summary compression): Claude Code and compaction are in-distribution.
  - Training fed exact tokens through /generate after measuring token drift on about 40% of samples through the chat
    endpoint: token-exact rendering matters, and ours is token-identical (G675).
  - Published Claude Code numbers: claude_code@2.1.195, temperature 1.0, top_p 0.95, 256k context, one run;
    thinking state not stated (the values are Qwen's thinking-mode values).
  - Excessive parallel tool calls in one turn were penalised above a threshold; several calls per turn stay normal.
- What this changes in the design (each a hypothesis with its own T0 / T1):
  - R4 works with the trained drive, not against it: give the model one cheap, harness-run validation result so
    the judged behaviour is satisfied, then FINISH; never ask for less testing by prompt.
  - R1: present a rejection in the trained failure shape with a diagnosis to act on (the admissible form), since
    "try again" is the trained response to a bare failure.
  - R2 must live in the harness: no trained aversion to cross-turn repeats exists to be prompted awake.
  - Parity class 3 (`Error: ` prepended to is_error results) gains priority: the trained marker is Claude Code's own
    result text, which the vendor's conversion most likely passed through unchanged [inference].
  - R6 arms in this order: (b') the vendor's evaluation condition as closely as the sources allow (thinking on,
    preserve_thinking, 1.0 / 0.95 / top_k 20, seeded per request so identical requests still give identical tokens,
    G632); (a) non-thinking card sampling; (c) greedy with presence_penalty alone, which stays deterministic.
    Our only data so far: llama.cpp card sampling, thinking off, 26 of 32 against greedy 26 (one row each, G463);
    llama.cpp thinking on 24 and 23 (G532), without confirmed preserved thinking.
