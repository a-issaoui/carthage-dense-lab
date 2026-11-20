# T2 read-out: one full E2E-2 row in the `free` condition, 2026-11-20 (interim: reruns pending)

Prediction and rule: prediction.md. All [measured], one row.

- Score **24 of 32** against the combined rows' 22, 21, 22. Predicted 26 to 28, point 27: **missed, below the range**.
- By the rule, 24 is undecided: the flipped tasks are rerun alone twice (reruns/), then read with the row.
- Flips against the combined rows: roman, flatten, getpath pass (0/3 before); weekdays fails by timeout (3/3 before).
  winner fails here and passed in t1_free with the same binary and variant (run-to-run difference, G629).
- Unchanged failures: paginate, inventory, wordfreq, version, logstats, winner, undo (timeout).
- Refusals 0 (tools/t0_replay.py). Output tokens 74,636 against about 77,000: -3%, predicted -12 to -19%: **missed**.
  Cause seen in the record: three requests ran to the 4,096-token cap (weekdays turns 4 and 6, template turn 8),
  12,288 tokens and 379 s; without them the row is at -19%. A reply that runs to the cap is G640's subject.
- Time (tools/row_timeline.py): 3,206 s; first token 28.6%, decode 71.1%, client 0.5%.
