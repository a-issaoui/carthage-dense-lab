# T2: one full E2E-2 row in the `free` condition (written 2026-11-20 before the row)

Follows t1_free (confirmed by its rule). Same server binary, breaker `end`, greedy, thinking off; variant
`run,short,terse,validator,selfcheck,lessons,free`; 32 tasks, about 50 min [estimate].

Prediction [estimate]: 26 to 28 of 32, point 27. Basis: the combined rows' 22, 21, 22 [measured]; roman, flatten,
winner, getpath move from 0/3 to pass (+4), duration and template from 2/3 to pass (+0.7) [T1, one run]; paginate,
inventory, wordfreq, version stay failed (no refusals in them); undo and logstats stay failed.
Output tokens: 62,000 to 68,000 against the combined mean of about 77,000 [estimate, -12 to -19%].

Rule, fixed now:
- Confirmed: at least 25, and no task that passed in all three combined rows fails (one such failure is rerun alone
  twice before it counts).
- Not confirmed: 23 or fewer (inside the combined rows' reach plus one).
- 24: the flipped tasks are rerun alone twice and read with the row.
- A task that flips against the combined rows is rerun alone twice (validation tiers, T2).
- This is its own condition. It is not compared with llama.cpp's 26 until llama.cpp has a row in it.
