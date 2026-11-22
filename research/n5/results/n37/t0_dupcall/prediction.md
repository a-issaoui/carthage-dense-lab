# G773 T0: calls repeated inside one answer with one field changed. Written 2026-11-22 04:06 before the replay
Question: in the recorded development conversations (held-out excluded), how often does one answer carry two calls
of the same tool whose inputs are equal apart from one property, which property is it, and what did the second
run do? Read from the longest request of each task in every raw_turns.jsonl (the history as the client sent it,
so calls the server already dropped as whole duplicates are not in it).
Prediction [estimate]: such pairs exist in under 5% of answers with calls outside the chained session; the
property is Bash's `description` in nearly all; pairs differing in a property the tool's schema requires (command,
file_path, old_string ...) are a different thing (two meant calls) and are counted apart.
Rule (fixed, from the register row): a drop rule is built behind a flag only if no pair that differs in a
non-required property alone was meant to differ (read: the two results and the next answer); the rule compares
the schema's required properties, so it is general for any tool. Under 3 such pairs outside the chained session:
not built before the merge, the row stays open with the count.

## Read-out 2026-11-22 04:12 [measured] (replay.json: 72 conversation files, 5,795 answers with calls)
| pair inside one answer, same tool | count |
|---|---|
| Bash, only `description` differs (not required by the schema) | 200: 194 in the chained session, 6 elsewhere |
| Bash, only `command` differs | 27 (two meant calls) |
| Read, only `file_path` differs | 250 (two meant calls) |
| identical inputs | 414 (older runs, before the whole-duplicate rule, and its own sessions) |

The 6 outside the chained session: undo (4, in four runs, two of them byte-identical reruns) and template (2 in one
answer); in all 6 the two results are equal and the commands only read or print. In the chained session the second
run failed in all 194 (the step had moved on). No pair differing in `description` alone was meant to differ.
Prediction: right on the property (Bash `description`, every pair) and on the share (6 of about 5,500 answers
outside the chained session, 0.1%).
Rule: 6 pairs, none meant to differ: the drop on the schema's required properties is built behind a flag, off by
default. Value stated apart: rare in task rows (0.1% of answers); it matters where a repeated command is not
idempotent and in long polling sessions (half the calls and results of the chained session).
The devset2 batch in flight (d2_go) lies under the same root and was read while incomplete; it had no such pair.

## The flag: `--dup-calls required` (written 2026-11-22 04:15, before the build and before any run)
Change: a third value of `--dup-calls`. Under it a call is a copy of the call right before it when the tool and the
values of every property the tool's schema requires are the same (JSON values, whatever the key order); a tool that
requires nothing keeps the whole-input comparison; a copy after a different call is kept, as under drop. Default
unchanged (drop).
- Tier: byte_identical with the flag off (the comparison is reached only under the new value). No kernel, dispatch
  or device allocation: bytes moved, FLOPs, launches and VRAM unchanged [calc]; peak at or under 3,592 MiB.
- Chained 100-step session with the flag [calc from run3n]: the copy is no block, so about 100 Bash calls (200
  measured), 103 requests, carthage_dup_calls_dropped_total about 98 per session, largest prompt 10,500 to 13,500
  tokens (20,852 measured), 450 to 620 s (750 to 758 s measured; the model still generates the copy, only its run
  and its result leave the history), 2 of 2.
- Known limit, stated before the run: an optional property that changes what the call does is outside the
  comparison. In the replay 250 pairs of Read differ in file_path (required: kept), but two Reads of one file with
  different `offset` right after each other would be one call under this value. That is why the value is no default
  and why the launcher does not pass it until a task row says so.
- Rule: 2 of 2 with about one call per answer and no rejected call: the row records the value as measured for this
  session shape. It reaches the KAT launcher only after the 9 targeted tasks twice (at or above cy_a 9, cy_b 8, as
  for G771) and no task where a dropped call was needed (read from the dropped-call stderr lines against the
  transcript). Otherwise it stays a flag and the arm is recorded.
