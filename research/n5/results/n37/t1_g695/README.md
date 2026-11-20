# T1 read-out: a repeated turn ends only after an edit (G695 b), 2026-11-20

Server 46caae7d (sha256 32cbe6fa8c9b), Claude Code 2.1.322, greedy, thinking off. Prediction: prediction.md (written
before the run). All numbers [measured] from the row records here.

| Row | Tasks | Result |
|---|---|---|
| g695_end (`--repeat-turn-unedited end`, G532's rule) | roman, flatten, winner | 0 of 3; roman and flatten ended with no edit |
| g695_remind (default) | same | 1 of 3: flatten passes; 4 reminders, 2 followed (both flatten), 2 ignored (roman, winner) |
| g695_remind_r2 (the rule's one rerun) | same | 1 of 3: flatten passes; 4 reminders, 3 followed (flatten twice, winner), 1 ignored (roman) |
| g695_a (`free`, guards) | weekdays, template, slugify, median, csvreport, ringbuffer, base | 6 of 7; reference g640_a 5 of 7 (template fails there); 1 spared, 1 reminder, 0 ended |

Against the decision rule:
- "At least 2 of 3 tasks answer the reminder with a different answer": first run 1 of 3 (undecided), the rerun 2 of 3.
  Per task over both runs: flatten 2 of 2 (passes both), winner 1 of 2 (fails both), roman 0 of 2 (the identical
  193-token answer a third time). Read: **confirmed for T2 as a partial fix**: it recovers flatten; a reminder does
  nothing for roman.
- "slugify, median, csvreport equal g640_a reply for reply": **not met, and the criterion was invalid** (the same
  error as G640's T1, repeated: a model bug of the prediction, not of the server). Every task's first reply is
  identical in both runs. The first difference is in the request the client sends next:
  - csvreport reply 2, slugify reply 2, median reply 3: the tool results of a reply with several calls come back
    as the same set in a different order (prompt token counts equal);
  - ringbuffer reply 5, template reply 2: `ls -la` output carries wall-clock times;
  - base reply 3: prompt 2,441 against 2,439 tokens with equal results in that request (an earlier result differs; not located);
  - weekdays reply 6: equal prompt count and 1,875 output tokens in both, one parsed call here and text only in the
    reference (not explained; registered).
  The server change cannot act before a repeat, and no repeat precedes these differences.

Not claimed: a score. winner took different paths in the three rows (1 edit, 0 edits, 14 turns), so its comparison
says nothing about the rule.
