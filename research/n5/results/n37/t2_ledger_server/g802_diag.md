# G802 diagnosis: why the server's own list (25/32) does not reproduce the rig's list gain (29, 28)

CPU only, read-only. Sources: run1.json / t2_units.json / t2_units2.json / gptq/g64s_w32.json (per-turn records),
raw_turns.jsonl of t2_ledger_server_1 and t2_units (compact script output), native/server_main.cpp list_writer /
write_list, native/anthropic_map.h (note placement), tools/ledger_units.py `units`.
Scripts: scratchpad/gate/{tr.py, recon.py, eq.py, cmp.py, edits.py}.

## Outcomes (base = g64s_w32, no list)

| task | base | rig t2_units | rig t2_units2 | server list |
|---|---|---|---|---|
| paginate | F (1/2 hidden fail) | P | P | F (1/2) |
| table | F (1/4) | P | P | F timeout 375 s |
| version | F (2/3) | P | P | F (2/3) |
| logstats | F (1/4) | P | P | F (1/4) |
| movefn | P | **F** (1 of 3 ran) | **F** | F (1 of 3 ran) |
| template | P | P | P | F timeout 375 s |

Premise correction: movefn does NOT fail only in the server row. It fails in all three list rows (rig 0 of 2,
server 0 of 1) and passes only without a list. It is a list effect common to both forms, not a server-form gap.
In every list row the model edits the three existing files and never creates dates.py. The base created it with an Edit
on dates.py in the same reply.

## 1-2. Content: the rig's list against what the server's list could draw on

Server rule (list_writer): calls from t0 up to the first successful Edit/MultiEdit/NotebookEdit/Write. Reads are
Read/Glob/Grep with a path. A note goes on each user message holding such reads, appended ("\n" + note) to that
message's LAST tool_result block (by client block index). That block becomes a `tool` message in the template.
Units = ledger_units.py `units` on {request: message t0 content, files: [{path, Read result}]}.

Reconstructed from the raw requests (recon.py/eq.py, the helper run as the server runs it):

| task | reads before 1st edit | units (server) | identical to rig gen.json units | rig lines | rig lines with no server source |
|---|---|---|---|---|---|
| paginate | pager.py, test_pager.py (msg 1) | 7 | yes (id, kind, ctx, text) | 9 | 0 |
| table | table.py (msg 1) | 8 | yes | 14 | 0 |
| version | test_version.py, version.py (msg 1) | 7 | yes | 15 | 0 |
| logstats | logs.py (msg 1) | 8 | yes | 9 | 0 |
| movefn | utils.py, report.py, schedule.py (msg 3) | 6 | yes (test_report.py has no prose) | 8 | 0 |
| template | template.py (msg 1) | 4 | yes | 7 | 0 |

40 of 40 units identical, so the `ask` prompt is byte-identical to the rig's. 0 of 62 rig lines lack a source.

The answers are not logged. The token counts pin them anyway [measured]. For each task, the note turn's request
(usage input + cache_read) minus the base's same turn (whose history up to there is call-for-call identical, 6/6)
gives the note's size. I recomputed it with the KAT tokenizer, rendering the RIG's own lines in the server format
("\n" + LIST_HEAD + "\nR{k}. line"):

| task | rig list in prompt: measured / calc | server note: measured / calc from rig lines |
|---|---|---|
| paginate | 168 / 168 | 191 / 191 |
| table | 283 / 283 | 311 / 311 |
| version | 301 / 301 | 330 / 330 |
| logstats | 310 / 310 | 333 / 333 |
| movefn | 152 / 152 | 174 / 174 |
| template | 191 / 191 | 212 / 212 |

12 of 12 exact. With identical units and greedy decoding, the server's notes held the rig's lines, the same count and
almost certainly the same text [calc: token-exact, not a byte proof]. **Content difference: 0 of 6.**

Rig lines (exact) are in t2_units/notes/{task}.txt (byte-identical in t2_units2). Load-bearing ones:
- paginate 1 "page_count: returns 0 when total is 0."
- version 6 "compare: missing parts count as 0."
- logstats 7 "... first_error ... with surrounding whitespace stripped ..."
- table 11 "second line is rule of '-' joined by '-+-'."
- template 2, 6 (escapes, ValueError).

## 3. Position and timing

| task | note on msg (block it rides on) | model's first reply | first edit msg | replies between note and first edit |
|---|---|---|---|---|
| paginate | 2 (Read test_pager.py result) | identical to base | 3 | 0 |
| version | 2 (Read version.py result) | identical to base | 3 | 0 |
| movefn | 4 (Read schedule.py result) | 2 replies identical to base | 5 | 0 |
| table | 2 (`ls /tmp/w/` output) | identical to base | 5 | 1 |
| template | 2 (`ls /tmp/w/` output) | identical to base | 5 | 1 |
| logstats | 2 (`find ... -name "*.py"` output) | identical to base | 7 | 2 |

- The note existed before the first edit in 6 of 6. The "edit in the first reply, so no list" case did not occur here.
- In 6 of 6 the model's first reply (its plan and first calls) was made without the list and is byte-for-byte the base's.
  The rig's list was in message 0, so the rig's first reply already differed: paginate and version read only and
  skipped the test run; logstats read, then edited at once.
- The note sits in a `tool` message after the file text, under "[Carthage requirement list ... (R = requirement):]".
  In 3 of 6 it rides on `ls`/`find` output, not the file. The rig's list is part of the user's own request, under
  "The behaviours required, all of them:".
- Cost: every note turn had cache_read 0 (full re-prefill after the internal generation on the single slot). TTFT was
  6.0 to 6.6 s against 2.6 to 3.7 s for the base (6/6). With the two 375 s timeouts this explains most of wall +54%.

## 4. Per task: what the server-list run did differently from the passing rig run

- **paginate**: after the note (msg 2), the server run made one Edit (start = (page-1)*per_page), ran the tests (OK)
  and ended. It never touched page_count (total // per_page + 1 gives 1 for total 0). The rig read first, ran the
  tests, then fixed both page_count and paginate in one reply and checked page_count(0,3)=0. The note was there one
  reply before the edit; R1 was ignored.
- **version**: the server run wrote one Edit plus a test run in the reply right after the note. Its compare() decides
  length differences by length (a longer list is newer), so "1.0" != "1". That breaks R6 "missing parts count as 0",
  which was in the note. 2 of 3 hidden tests fail, as in the base. The rig padded missing parts with 0 (max_len loop).
- **logstats**: after the note, the server run did the base's exploration (find test*, find all, git log/show), then
  its Edit. first_error = " ".join(parts[3:]) collapses inner whitespace, against R7/R8 and lesson L2. The rig edited
  right after reading and used line.split(None, 3)[3].strip().
- **table**: after the note, the server run explored (ls test*, git log), then made one Edit whose rule is
  '-'.join(['-']*w) (2w-1 dashes). It then spent 15 replies, about 35 calls, concluding that Python's str.join was
  broken (pycache, sitecustomize, xxd), and timed out. The rig's first Edit, right after reading, matched the docstring
  example (R9/R14) on the first check.
- **template** (fails only here; base and rig pass): the server run's reply after the note was an ls plus a "rules
  analysis" python call. Its first Edit was missing `import re` and patched it, then a '{{' handling bug led to
  trace loops until the timeout. The rig's single Edit right after reading was correct.
- **movefn**: server and rig behave the same way. They make identical edits to utils/report/schedule, never create
  dates.py, then spend the rest of the turns on sys.path and import probes. Not a server-form gap.

## Conclusion

The gap is **position/timing, not content**:
- Content: 0 of 6 tasks differ. Units are 40 of 40 identical, 0 of 62 rig lines lack a source, and note sizes are
  token-exact 6 of 6.
- Position: 6 of 6 notes ride in a tool message after the file text (3 of 6 on ls/find output), not in the user
  request.
- Timing: 6 of 6 first replies were made without the list (identical to the base). In 3 of 6 the edit came in the very
  next reply after the note and broke a listed line (paginate R1, version R6) or ignored it (movefn).
- Of the 5 server-form failures (paginate, table, version, logstats, template), all 5 are position/timing. movefn (the
  6th) fails with any list.

## Recommendation (smallest server change)

Behind the same --ledger server flag, put the list in message t0 instead of on a tool result. Use the rig's exact
form: append to the request text "\n\nThe behaviours required, all of them:\n1. ...\nN. ...". Use it from the request
at which the list is first written onward, with no LIST_HEAD and no R prefix. That makes the prompt from the note turn
on equal to the rig's prompt with the history the model already wrote. It costs nothing more than today: today's note
turn already re-prefills from 0. Keep the rows numbered for the end gate as now.

The one remaining difference from the rig is the first reply, made without the list. The server cannot close that: it
sees no file before the client reads one. If the targeted run still fails, that residual is what is left, and the fix
moves to the client side (a list before the session, as --self-list does).

Targeted run (6 tasks, one row, rule fixed before it):
- Mechanical check, before any score: on the note turn, request tokens = base same-turn tokens + the rig's list size
  (168, 283, 301, 310, 152, 191). A miss means the placement is not the rig's.
- Expect, if position is the cause: paginate, table, version, logstats pass (rig 8 of 8 over two rows, server 0 of 4);
  template passes (base and rig pass); movefn fails (0 of 3 in list rows, list effect).
- Trajectories from the note turn on should look like the rig's. For example, paginate edits page_count and paginate
  in one reply; version pads missing parts with 0.
- Rule: 4 of 4 on the four, or 3 of 4 with template passing, means position confirmed and a full row follows.
  1 or fewer means the first reply (timing) is the cause and the server form is dropped for the client form.
  2 means one repeat.

## Findings to register (not yet in FIXES.md; this diagnosis edits nothing)

1. movefn fails in every list row (rig 0 of 2, server 0 of 1), passes without a list. The list (or its line
   "move from utils.py to dates.py") does not make the model create the new file. G802's "failed only in the
   server-list row" holds for template only.
2. list_writer attaches the note to the message's last tool_result by client block index, which can be `ls`/`find`
   output rather than the read file (3 of 6 here).
3. A note turn always re-prefills from 0 (cache_read 0, 6 of 6; TTFT +3 s): the internal generation on the single slot
   evicts the conversation prefix.
4. The rig's per-turn prompt_tokens (the carthage_prompt_tokens_total delta) includes the internal generation's
   prompt. For example, paginate t1 shows 2943 against the request's own 2396. Token totals of server-list rows
   overstate the session's prompts.
