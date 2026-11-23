# T1-L0: the server's list in the first message (G802 b), targeted

Written before the run, 2026-11-23 03:22. Arm: server built from the commit that moves the list into message 0 (`--ledger server`,
gate off, `--stagnation-note on --repeat-turn-results same`), kat-dev-g64s.cbin, window 32,768, the rig's variant
run,short,terse,validator,selfcheck,lessons,free, no rig list. Tasks: paginate, table, version, logstats (passed with
the rig's list in both its rows, failed with the server's note and without a list), template (failed only in the
server-note row), movefn (fails with any list: a control for the shared list effect). One run each, about 15 to 25 min
[estimate].

Check before scoring: on the first list request, the request's tokens equal the no-list baseline's same turn plus the
rig's list size (168, 283, 301, 310, 152, 191 tokens for the six tasks) [measured in g802_diag].

Prediction [estimate]: paginate, table, version, logstats pass (4 of 4); template passes; movefn fails.

Rule (fixed):
- 4 of 4, or 3 of 4 with template passing: position confirmed; a full row (32 x 1, then the repeat if >= 28) follows;
- 2 of 4: one repeat of the six, then read the pair by the same rule;
- 1 or fewer: the first reply (made before any file is read, so before any list) is the cause; the server form is
  dropped for now and recorded; the rig's --self-list stays the measured form.

## Read-out 2026-11-23 03:46 (rc 0, no infra failure) [measured]
| task | server list as a note (t2_ledger_server) | list in the first message (this run) | rig list (t2_units, t2_units2) |
|---|---|---|---|
| paginate | fail | **fail** | pass, pass |
| table | fail (timeout) | **pass** | pass, pass |
| version | fail | **pass** | pass, pass |
| logstats | fail | **pass** | pass, pass |
| template | fail (timeout) | **pass** | pass, pass |
| movefn | fail | **pass** | fail, fail |

The audit line shows the list placed in message 0 on every list request. Wall 7.5 min for the six (443 s of task
time against about 1,000 s in the note row for the same tasks).
**Rule: 3 of 4 with template passing: position confirmed; the full row follows** (results/n37/t2_list0, its rule
written before it). One run per task: movefn's pass, against its failures with every list so far, is one session and
no claim.
