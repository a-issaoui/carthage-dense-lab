# T0: the voluntary stops no detector catches, on eight E2E-2 tasks (2026-11-22) [measured]
Source: the 50 recorded runs of ../t0_ledger (622 task-runs, held-out excluded). Scope: version, paginate, wordfreq,
logstats, inventory, winner, table, intervals: 113 voluntary-stop task-runs, 58 unique transcripts (grep: ../t0_grep).
Products rebuilt on CPU from the recorded edits and the hidden tests re-run boxed: the rebuilt verdict equals the
recorded one on 160 of 160 task-runs of these tasks. Scripts: common.py, rebuild.py, probes.py, grp.py, view.py;
records.json holds one line per task-run (the probe column: the failing calls and wanted values).
The two classifications are a reader's labels on compact command and output fields, not a mechanical rule.

## What the model checked after its last edit (unique transcripts / task-runs)
| class | failing | passing |
|---|---|---|
| (a) no check | 1 / 1 | 0 |
| (b) the shipped tests only | 25 / 51 | 1 / 1 |
| (c) own input that does not reach the failing requirement | 21 / 42 | 0 |
| (d) reached it, the output showed the defect, stopped anyway | 10 / 18 | 0 |
| (e) reached it, the check could not show the defect | 1 / 1 | 0 |
| reached it, output correct | 0 | 13 / 36 |
| total | 58 / 113 | 14 / 37 |

## What is wrong in the product
| class | unique / task-runs |
|---|---|
| incomplete: a stated part left as shipped or unwritten | 32 / 60 |
| a stated requirement misread | 14 / 29 |
| right reading, a bug | 12 / 24 (logstats 9 / 18, the one requirement that is only implied) |
| requirement stated nowhere | 0 |

## Per task (failing hidden test; where the text states it)
- version 13 / 21: `newest` left as `max(versions)` or wrong on ties and two-digit parts; stated twice in the docstrings.
- paginate 9 / 19, one product: `page_count` left as `total // per_page + 1`; "0 when there are no items".
- wordfreq 7 / 19: no guard for n < 0 (n = 0 works by slicing, and is what gets tested); "n <= 0 gives an empty list".
- logstats 10 / 19: the message is re-joined on single spaces; "the rest of the line is its message" (implied only).
- inventory 8 / 18: an unknown item raises ValueError; "Raises KeyError for an unknown item".
- winner 6 / 8: one or two of three shipped bugs fixed; each stated.
- table 3 / 5: the first column never right-aligned, an exception the text does not make.
- intervals 2 / 4: "touch" read as adjacent integers; the text defines touch as end equals start.

## Reading
- The requirement is in text the model read in 113 of 113; in 60 the stated part was never worked on.
- 93 of 113 failing task-runs never put the failing requirement in front of the model after the edit ((b) and (c));
  36 of 37 passing ones did, and the one passing transcript that saw a wrong output edited again.
- 18 saw the defect in their own output and stopped: a printed value needs a judgement; an assertion written from the
  text before the output is seen does not.
- So the lever is the choice of what to check, made from the text and not from the code just written (G738's kill
  rule stands: a probe input chosen in the author's pass repeats its blind spot). Registered: G768.
