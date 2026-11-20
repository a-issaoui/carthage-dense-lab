# T1: the end rule waits for an edit (G695 b), written 2026-11-20 before the run

Register: FIXES G695. Plan: research/n5/plans/2026-11-20_g695_end_only_after_an_edit.md. T0:
research/n5/results/n37/g695_t0/end_before_edit.txt (of 14 recorded ends, 12 came before any edit and all 12 failed).
One change: while no call of an edit tool has succeeded in the conversation, the second identical answer is served,
the next request carries one reminder at its tail, and the turn ends at the third (`--repeat-turn-unedited remind`,
the default). Greedy, thinking off, breaker `end`, box and decoding as in the frozen rows.

Numerics tier: byte_identical wherever the rule does not act (no kernel, dispatch or VRAM change; no launch or sync
added). A reminded request's prompt grows by the reminder's tokens at its tail; its cached prefix is reused.

Runs (tools/queue.sh), about 50 min [estimate from recorded walls]:
- `g695_end`, `g695_remind`: roman, flatten, winner in the standard combined variant, same binary and order, one flag
  apart (`--repeat-turn-unedited end` against the default). Recorded with the old server: fail 3 of 3 rows each, 60 s,
  70 s and 60 to 126 s.
- `g695_a`: weekdays, template, slugify, median, csvreport, ringbuffer, base in the `free` variant, in g640_a's order.
  g640_a (server e3a78754) is the same-order reference (G694).

| Quantity | Prediction |
|---|---|
| `g695_end` | equals the frozen rows: the three tasks fail, each with one "repeat turn ended" before any edit [calc: same rule, greedy] |
| `g695_remind`: spared and reminded | one of each in roman and in flatten at the turn where `g695_end` ended; winner at least one [calc from the T0] |
| `g695_remind`: the answer after the reminder | differs from the repeated one in at least 2 of the 3 tasks [estimate] |
| `g695_remind`: tasks passing | 1 of 3 [estimate, range 0 to 2] |
| `g695_remind`: wall | roman and flatten 10 to 315 s longer than in `g695_end` (the turn goes on to its own end or the limit) |
| `g695_a` weekdays | spared once and reminded once at the fourth-traceback repeat (g640_a turn 6); +1,876 tokens and about +65 to 80 s [calc] if the model repeats the long reply; pass 0 or 1 [estimate] |
| `g695_a` slugify, median, csvreport | no spared, reminded or ended line; every reply equals g640_a's (token counts, tool calls) |
| `g695_a` ringbuffer, base, template | the same until a first repeat, if any; template is not predicted (unexplained timeout in g640_a) |

Decision rule, fixed now:
- Confirmed for T2 (one full row with a loss term in its prediction): in `g695_remind` at least 2 of the 3 tasks
  answer the reminder with a different answer, and slugify, median and csvreport of `g695_a` equal g640_a reply for reply.
- Cancelled: slugify, median or csvreport differs from g640_a before any spared or reminded line (the rule changed a
  request it should not touch), or no task in either run follows a reminder with a different answer.
- Undecided, read the transcripts: exactly one task answers differently.
- Not claimed from this run: a score. A pass is recorded per task and compared pairwise only.
