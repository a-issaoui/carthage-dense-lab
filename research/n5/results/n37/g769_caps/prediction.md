# G769: capability sessions of the unmodified client on the final configuration. Written 2026-11-22 01:05, before any run.

Question: which of the client's capabilities that the E2E rows never exercise work on the native server
(kat-dev-g64s.cbin, window 32,768, `--stagnation-note on`, the reference variant's text, boxed, loopback)?
The rows run `--tools Bash,Read,Edit` only.

Sessions (caps.py), each twice, one server start:
| session | client flags | task | passes when |
|---|---|---|---|
| default | `--bare --tools default` | find a function with Grep, list files with Glob, read, fix, write a note with Write | the fix and the note are in the tree; which of Grep, Glob, Read, Write were called is reported |
| mcp | the rows' flags and `--mcp-config` with one local stdio server of one tool | call the tool, write its answer to a file | a call named `mcp__caps__*` and the file holds the tool's answer (a hash the model cannot guess) |
| agent | `--bare --tools default` | delegate a count to a subagent through the Agent tool, write the counts | a call of the Agent tool, a nested request with another system prompt, the counts right |
| cycles | the rows' flags | a script that asks to be run again, 100 times, one run per command | 100 or more Bash calls in one session, the final code in the file |

Every session also reports: the tools offered in its first request, first-request prompt tokens, turns, wall,
answers that were not HTTP 200, rejected calls, the proxy's failures, stagnation notes.

Predictions [estimate: no model exists for these; the measured figures become it]:
- default: first request 12,000 to 20,000 prompt tokens (the rows' three tools: about 1,600 [measured, row
  g64s_w32]); passes 2 of 2; Grep, Glob, Read and Write all called.
- mcp: passes 2 of 2.
- agent: the Agent tool is offered and called; 1 or 2 of 2.
- cycles: 100 calls, 400 to 900 s; the stagnation note does not fire (every result differs); passes 2 of 2.
- No answer other than HTTP 200 and no proxy failure in any session.

Rule, fixed now: a capability "works" when both sessions pass with no protocol fault; "fails" when both fail; one
of two is reported as such. Nothing is tuned and rerun inside this experiment: a failure is a register row with its
transcript's first divergence. GPU budget: 45 minutes [estimate]; a session stops at its own limit (600 s, cycles
1,800 s).

Dry run on the fake engine, before the GPU run [measured]: `--bare` alone offers Bash, Edit and Read only, so the
two sessions that need the full set pass `--tools default`; the MCP tool is offered as `mcp__caps__lookup`.

Second and third dry runs [measured, fake engine, client 2.1.322], before the GPU run:
- Under `--bare` the client offers Bash, Edit and Read whatever `--tools` names (`default` and an explicit list
  both). The full set needs `--bare` off: 12 tools (Agent, Bash, Edit, Read, Write, Skill, ToolSearch, Workflow,
  ListAgents, ReportFindings, ScheduleWakeup and a deferred-tool placeholder). This client has no Grep or Glob tool:
  search goes through Bash. So `default` and `agent` run with `--tools default` and no `--bare`, the default task
  asks for a find, a fix and a note through Write, and its pass needs the fix, the note and a Write call.
- The fake server (window 6,144) refused that first request as about 11,400 tokens by its own estimate; the
  12,000 to 20,000 prediction for the real tokenizer stands as written.

## Read-out 2026-11-22 01:20 [measured] (run1.json, run1.log; 13 min 21 s under the lock, load 0.8 at the start)
| session | 1 | 2 | requests | first / largest prompt tokens | tools called |
|---|---|---|---|---|---|
| default (12 tools offered) | pass | pass | 5, 5 | 11,634 / 12,371 | Bash 4, Read 2, Edit 1, Write 1 |
| mcp (4 offered) | pass | pass | 3, 3 | 1,670 / 1,819 | mcp__caps__lookup 1, Bash 1 |
| agent (12 offered) | pass | pass | 7, 9 | 11,637 / 12,930 | Agent 1, then Write; 2 and 3 distinct system prompts |
| cycles (3 offered) | fail | fail | 6, 6 | 1,618 / 2,105 | Bash 5, then the server ended the turn |

All 44 answers HTTP 200, no rejected call, no proxy failure, no connection outside loopback, peak 3,588 MiB.
By the rule: the full tool set with Write, an MCP tool and a subagent through the Agent tool work (2 of 2 each).
The 100-cycle session fails (0 of 2), and not on the protocol:
- The server's repeat breaker (`--repeat-turn end`, hold, limit 5) ended the turn at the fifth identical answer:
  "the same answer was given 5 times in a row and no file was changed". Each of the five results was different
  ("step 1 of 100 ... step 5 of 100"): the command was making progress. The breaker compares the answers only
  (am::assistant_tail_run), not their results. A general false positive: any loop that repeats one command while
  the world moves (polling, a stepper, a retry that advances). Registered G771.
- Its text says "no file was changed"; the command had written a file through the shell. The server cannot know
  it (G735); the sentence claims more than the server sees. In G771.
- So "100 consecutive tool cycles with no protocol fault" is not measured by this session. Addendum below.

Predictions: first request with the full set 11,634 tokens against 12,000 to 20,000 (3% under the low end; the
fake server's estimate was 11,400); default, mcp, agent as predicted; cycles predicted 2 of 2 and failed 0 of 2:
the prediction looked at the stagnation note (result-aware, it did not fire: 0 notes) and forgot the breaker.
Other observations: agent2 called ScheduleWakeup twice before writing (the task passed; a tool of the full set the
model has no use for here). The rows and the launcher run `--bare`: three tools; a user who wants Write, Agent or
an MCP server gets them with `--mcp-config` (works under `--bare`) or by leaving `--bare` off, at 10,000 more
prompt tokens per conversation. Task quality with the full set is not measured by any row.

## Addendum 2026-11-22 02:25, written before its run: 100 tool cycles, measured apart from the breaker
Two sessions, each twice, on the server built from the tree with G771's flag (default: the same behaviour as run 1):
- cyclesn, the default server flags of run 1: every command differs (`python3 step.py N`), so no repeat rule is
  in play. This is the measurement of "100 consecutive tool cycles with no protocol fault".
- cycles (the run-1 session, one identical command) with `--repeat-turn-results same`: G771's T1.
Predictions [estimate from run 1: 8 s and about 100 prompt tokens per cycle]:
- cyclesn: 2 of 2, 101 or more requests each, every answer HTTP 200, no rejected call, largest prompt 11,000 to
  16,000 tokens, 800 to 1,500 s per session, peak under 3,600 MiB.
- cycles under same: 2 of 2, repeat_turn_ended 0 and reminded 0 at the end; same size and time.
Rule, fixed now: a capability "works" at 2 of 2 with no protocol fault and "fails" at 0 of 2; 1 of 2 is reported as
1 of 2. The flag stays off by default whatever this shows (one session type is no default's evidence); it becomes
the KAT launcher's candidate only at 2 of 2 with 0 ends. A failure is read at its first divergence and registered;
nothing is tuned and rerun here. The run-1 failure stays recorded as it is.
Known limit of the flag, stated before the run: a model stuck on one command whose output differs every time for
no reason of progress (a timestamp, a duration) is no longer ended by this breaker under same; the stagnation
note and the client's own limits are what remain. T0 saw none in 31 recorded ends.

## Addendum read-out 2026-11-22 02:55 [measured] (run2n.json, run2s.json, run2.log; 24 min under the lock; server e4ad99a4)
| session | 1 | 2 | requests | Bash calls | largest prompt | wall s |
|---|---|---|---|---|---|---|
| cyclesn, default flags | pass | pass | 5, 5 | 101, 101 | 10,728 | 217, 209 |
| cycles, `--repeat-turn-results same` | pass | pass | 103, 103 | 102, 102 | 11,059 | 459, 453 |

All 216 answers HTTP 200, no proxy failure, peak 3,586 MiB in both.
- cycles under same: 100 request and tool cycles in a row in each session, the final code written, 0 turns ended,
  0 reminders (2 answers counted and served: the first repetition of each session). The run-1 failure is the
  breaker's and the flag removes it: G771's T1 passes, 2 of 2. This is also the measurement of "100 consecutive
  tool cycles with no protocol fault": 206 requests, no rejected call.
- cyclesn passes its check, but it is not 100 cycles: the model wrote the commands `step.py 1` to `step.py N` as
  many calls in one answer, so the 101 calls took 5 requests. One answer in each session reached the reply's
  token limit inside a call (1 call rejected as unterminated, served by the truncated-call rule; the session went
  on). What it measures: 101 tool calls and their results in batches of about 25 are carried correctly. The
  session's instruction "one run per command" does not stop a model from sending many commands in one answer.
Predictions: both 2 of 2 as predicted; ends and reminders 0 as predicted. Missed: cyclesn requests (predicted 101
or more, measured 5: batching was not thought of), "no rejected call" (1 per cyclesn session), and the time of
both (predicted 800 to 1,500 s; measured 209 to 217 s and 453 to 459 s: 4.5 s per cycle, not run 1's 8 s, whose
answers carried the same call several times over). The largest prompt, 10,728 and 11,059, is at the low edge of
11,000 to 16,000.
By the rule: the flag stays off by default and is now the KAT launcher's candidate; it enters the launcher only
after the targeted tasks and guards with it on (results/n37/t1_results).

## Addendum 2 (G772), written 2026-11-22 03:30 before the run: the distinct-command session, chained
Change: step N takes as its argument a mark that only step N-1 prints, so the commands cannot be written ahead;
the session's check adds "at least 100 answers carried a call". Server e4ad99a4 on the rows' default flags
(`--stagnation-note on`, the breaker counting answers only), cyclesn twice.
Prediction [calc from the identical-command sessions: 103 requests, 4.5 s per cycle]:
- 2 of 2; 101 to 110 requests per session (a mistyped mark costs one more); every answer HTTP 200;
- turns ended and reminders by the breaker: 0 (no two answers are identical);
- largest prompt 10,500 to 13,500 tokens; 400 to 600 s per session; peak under 3,600 MiB.
Rule: 2 of 2 is the measurement of 100 consecutive distinct tool cycles on the default flags; a failure is read at
its first divergence and registered, nothing is tuned and rerun here.

## Addendum 2 read-out 2026-11-22 03:58 [measured] (run3n.json, run3.log; 26 min under the lock)
| session | pass | requests | Bash calls | largest prompt | wall s |
|---|---|---|---|---|---|
| cyclesn 1 | pass | 103 | 200 | 20,852 | 758 |
| cyclesn 2 | pass | 103 | 200 | 20,852 | 750 |

All 206 answers HTTP 200, no rejected call, no turn ended or reminded, peak 3,590 MiB. 100 consecutive distinct
tool cycles work on the default flags, 2 of 2: with the identical-command sessions under the flag this is the
capability's measurement (G772 closed).
Predictions: pass, requests (103 in 101 to 110) and zero breaker events as predicted. Missed: the largest prompt
(20,852 against 10,500 to 13,500) and the time (750 to 758 s against 400 to 600). Cause [measured, from the last
request's history]: 98 of 100 answers carried the step's command twice, the second with the description "... again";
the second run fails ("wrong argument") and its error is carried in the history, so every cycle costs two calls and
two results. The model was the identical-command sessions (one call's result per cycle); the duplicate was not in it.
The duplicate rule does not drop these: the two calls differ in the `description` field (G773).
