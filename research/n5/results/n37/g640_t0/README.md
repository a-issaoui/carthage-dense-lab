# G640 T0: self-repetition inside one reply, replayed on every recorded reply, 2026-11-20 (CPU only)

`python3 -I suffix_repeat.py RAW_TURNS.jsonl ...` (edit the `r>=2` test for the 3- and 4-copy views). Rows: the three
combined rows, the two stage 7 rows, t1_free, t2_free and its reruns, t1_noselfcheck, the breaker and stack rows;
no held-out row. Measure: the longest stretch at the end of any prefix of a reply that is k copies of one block.
All [measured].

| Replies | Count | At least 2 copies | At least 3 copies | At least 4 copies |
|---|---|---|---|---|
| Ended by the model | about 2,900 | up to 2,404 chars (a whole call written twice) | up to 711 chars (a call written three times, ringbuffer, stage 7 r2) | at most 18 chars (a run of one character, template) |
| Ended by the 4,096-token cap | 10 | all | all | all: 7,613 to 15,453 chars; 8 to 49 copies of a 269 to 1,384 char block, or one character 7,613 times |

Reading: every reply that hit the cap is a self-repeat, and no reply the model ended by itself has four copies
longer than 18 characters. A rule "the reply ends with at least 4 copies of a block and they cover at least C
characters" separates the two sets for any C from 19 to 1,076 (4 x 269, the smallest capped case at its fourth copy).
Not shown: what the model does after the stop; that is the T1.
